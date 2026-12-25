"""CPU-only checks of the observations and AR regressions used by Keypoint-MoSeq."""

import json
import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.linalg import helmert

from . import kpmoseq as km

logger = logging.getLogger(__name__)
AR_LAGS = 3  # Keypoint-MoSeq's default for new fits.


def _runs(mask):
    """Half-open runs of true values, including runs at either boundary."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _pose_matrix(pose, anterior, posterior):
    """Interpolate within one segment and align as in KPMS, before adding noise."""
    xyz = pose.astype(float)
    index = np.arange(len(xyz))
    for point in xyz.transpose(1, 0, 2):
        valid = np.isfinite(point).all(axis=1)
        if not valid.all():
            for axis in point.T:
                axis[~valid] = np.interp(index[~valid], index[valid], axis[valid])
    direction = xyz[:, anterior, :2].mean(1) - xyz[:, posterior, :2].mean(1)
    angle = np.arctan2(direction[:, 1], direction[:, 0])
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    x, y = xyz[..., 0], xyz[..., 1]
    xyz[..., 0], xyz[..., 1] = c * x + s * y, c * y - s * x
    # Orthonormal contrasts remove the three redundant translation dimensions.
    return (helmert(xyz.shape[1]) @ xyz).reshape(len(xyz), -1)


def _ar_conditions(checkpoint, iteration):
    """Accumulate the lagged normal matrices in float64, excluding padding."""
    with h5py.File(checkpoint, "r") as h:
        if "model_snapshots" not in h or "data/mask" not in h or not len(h["model_snapshots"]):
            raise ValueError("Expected a Keypoint-MoSeq checkpoint with model snapshots and a data mask.")
        snapshots = h["model_snapshots"]
        if iteration is None:
            iteration = max(map(int, snapshots))
        if str(iteration) not in snapshots:
            raise ValueError(f"No checkpoint snapshot at iteration {iteration}.")
        group = snapshots[str(iteration)]
        x, z, mask = group["states/x"], group["states/z"], h["data/mask"]
        ar = group["hypparams/ar_hypparams"]
        lags, n_states = int(ar["nlags"][()]), int(ar["num_states"][()])
        prior = np.linalg.inv(ar["K_0"][:].astype(float))
        grams = np.zeros((n_states, *prior.shape))
        counts = np.zeros(n_states, int)
        if mask.shape != x.shape[:2] or z.shape != (len(x), x.shape[1] - lags):
            raise ValueError("Checkpoint trajectories, state assignments and mask have incompatible shapes.")
        for i in range(len(x)):
            trajectory = x[i].astype(float)
            included = mask[i] > 0
            valid = included[lags:]
            labels = z[i][valid]
            if np.any((labels < 0) | (labels >= n_states)) or not np.isfinite(trajectory[included]).all():
                raise ValueError(f"Invalid checkpoint states at iteration {iteration}, batch row {i}.")
            # Same chronological lag order and intercept as jax-moseq. Never join batch rows.
            design = np.column_stack([trajectory[j:j + len(valid)] for j in range(lags)] + [np.ones(len(valid))])
            design = design[valid]
            for state in np.unique(labels):
                block = design[labels == state]
                grams[state] += block.T @ block
                counts[state] += len(block)
        info = dict(path=str(Path(checkpoint).resolve()), iteration=iteration, latent_dim=x.shape[-1],
                    dtype=str(x.dtype), lags=lags)
    cond = np.linalg.cond(grams + prior)
    return info, pd.DataFrame(dict(state=np.arange(n_states), frames=counts, rank=np.linalg.matrix_rank(grams),
                                   predictors=len(prior), regularized_condition=cond,
                                   condition_times_float32_eps=cond * np.finfo(np.float32).eps))


def _settings(segments, times, fps, stride, minimum, gap, gap_factor, max_loss):
    """Count coverage for stricter timestamp cuts, restarting stride after each split."""
    rate = round(fps / stride, 8)
    minima = {minimum}
    minima.update(max(minimum, int(np.ceil(t * rate))) for t in (.5, 1, 2))
    rows = []
    candidates = {(gap, gap_factor), (0, min(gap_factor, 1.5))}
    candidates.update((k, gap_factor) for k in (1, 2) if k < gap)
    for limit, factor in sorted(candidates):
        lengths = []
        for key, (pose, ids, positions) in segments.items():
            if (limit, factor) == (gap, gap_factor):
                cuts = []
            elif limit == 0:
                cuts = np.flatnonzero(np.diff(times[ids]) > factor / fps) + 1
            else:
                cuts = np.flatnonzero(np.diff(positions) > limit + 1) + 1
            edges = np.r_[0, cuts, len(ids)].astype(int)
            for a, b in zip(edges[:-1], edges[1:]):
                clip = pose[positions[a]:positions[b - 1] + 1:stride]
                if len(clip) >= minimum and np.isfinite(clip).all(2).any(0).all():
                    holes = positions[b - 1] - positions[a] + 1 - (b - a)
                    lengths.append((key, len(clip), b - a, holes))
        for cutoff in sorted(minima):
            kept = [row for row in lengths if row[1] >= cutoff]
            # Dropping one short segment must not cancel a split in an unrelated recording.
            splits = len(kept) - len({key for key, *_ in kept})
            bridged = sum(holes for _, _, _, holes in kept)
            rows.append(dict(min_segment_frames=cutoff, interpolate_gap_frames=limit, gap_factor=factor,
                             segments=len(kept), short_segments=sum(n < .5 * rate for _, n, _, _ in kept),
                             source_rows=sum(count for _, _, count, _ in kept),
                             bridged_source_frames=bridged, extra_splits=splits,
                             gap_cost_source_frames=bridged + splits * AR_LAGS * stride,
                             model_frames=sum(n for _, n, _, _ in kept),
                             lagged_frames=sum(max(0, n - AR_LAGS) for _, n, _, _ in kept)))
    table = pd.DataFrame(rows)
    table["current"] = ((table.min_segment_frames == minimum) & (table.interpolate_gap_frames == gap)
                        & (table.gap_factor == gap_factor))
    base = table.loc[table.current].iloc[0]
    # Limit both lost observations and lost AR windows from increased fragmentation.
    eligible = table[(table.source_rows >= base.source_rows * (1 - max_loss)) &
                     (table.lagged_frames >= base.lagged_frames * (1 - max_loss))]
    best = eligible.sort_values(["short_segments", "gap_cost_source_frames", "source_rows", "lagged_frames",
                                 "current", "min_segment_frames", "interpolate_gap_frames"],
                                ascending=[True, True, False, False, False, True, False]).index[0]
    table["recommended"] = (table.index == best) & (base.source_rows > 0)
    return table


def diagnose_stability(
    source, *, runs_dir=None, fps=None, stride=km.DEFAULT_STRIDE, min_segment_frames=km.MIN_SEGMENT_FRAMES,
    interpolate_gap_frames=km.DEFAULT_INTERPOLATE_GAP_FRAMES, gap_factor=km.GAP_FACTOR,
    latent_dim=6, anterior=km.ANTERIOR, posterior=km.POSTERIOR,
    checkpoint=None, iteration=None, max_loss_fraction=.01, **recording_options,
):
    """Audit full Parquets and return a fresh report directory without running JAX.

    Pass the scan's recording options, stride and heading landmarks. The loss
    budget compares retained source rows and estimated AR windows with those
    settings. An optional checkpoint is analyzed independently, using the last
    saved iteration unless one is requested.
    """
    if not 0 <= max_loss_fraction < 1:
        raise ValueError("Maximum loss fraction must be in [0, 1).")
    if stride < 1 or latent_dim < 1 or min_segment_frames < 5:
        raise ValueError("Use positive stride and latent dimension, and at least five segment frames.")
    if interpolate_gap_frames < 0 or not np.isfinite(gap_factor) or gap_factor < 1:
        raise ValueError("Use nonnegative interpolation frames and a finite gap factor of at least one.")
    if iteration is not None and checkpoint is None:
        raise ValueError("--iteration requires --checkpoint.")
    sources = km._parquet_paths(source)
    # Keep even unusable stretches for reporting. Reapply the fit's screen below.
    keys, segments, _, parts, normalization, _, _, fps = km._prepare_recordings(
        sources, fps=fps, stride=1, min_segment_frames=1, require_all_landmarks=False,
        interpolate_gap_frames=interpolate_gap_frames, gap_factor=gap_factor, **recording_options,
    )
    front = [parts.index(p) for p in anterior if p in parts]
    rear = [parts.index(p) for p in posterior if p in parts]
    if not front or not rear or len(front) != len(anterior) or len(rear) != len(posterior) or len(parts) < 2:
        raise ValueError("Supply --anterior and --posterior landmarks present in the modeled bodyparts.")
    times = keys.iloc[:, 1].to_numpy(float)
    rate = round(fps / stride, 8)
    settings = _settings(segments, times, fps, stride, min_segment_frames,
                         interpolate_gap_frames, gap_factor, max_loss_fraction)
    records, landmarks, events = [], [], []
    count = 0
    mean = np.zeros(3 * (len(parts) - 1))
    cross = np.zeros((len(mean), len(mean)))
    for key, (full, ids, positions) in segments.items():
        pose = full[::stride]
        n = len(pose)
        missing = ~np.isfinite(pose).all(2)
        observed = np.zeros(len(full), bool)
        observed[positions] = True
        observed = observed[::stride]
        clock = np.interp(np.arange(n) * stride, positions, times[ids])
        identity = dict(session=str(keys.iloc[ids[0], 0]), segment=key)
        reason = "kept"
        if n < min_segment_frames:
            reason = "short"
        elif missing.all(0).any():
            reason = "absent_landmark"
        lost = missing.sum(1)
        records.append(dict(**identity, start=clock[0], end=clock[-1], frames=n, seconds=n / rate,
                            status=reason, missing_landmarks=int(lost.sum()), multiple_missing=int((lost >= 2).sum()),
                            all_missing=int((lost == len(parts)).sum()), inserted_frames=int((~observed).sum()),
                            bridged_source_frames=len(full) - len(ids)))

        def report_runs(mask, kind, minimum=1, landmark=""):
            spans = _runs(mask)
            for a, b in spans[spans[:, 1] - spans[:, 0] >= minimum]:
                events.append(dict(**identity, kind=kind, landmark=landmark, start=clock[a], end=clock[b - 1],
                                   frames=b - a, seconds=(b - a) / rate))
            return int((spans[:, 1] - spans[:, 0]).max(initial=0))

        for name, absent in zip(parts, missing.T):
            longest = report_runs(absent, "missing", .5 * rate, name)
            landmarks.append(dict(**identity, landmark=name, missing_frames=int(absent.sum()),
                                  missing_fraction=absent.mean(), longest_run=longest, longest_seconds=longest / rate))
        report_runs(lost == len(parts), "all_missing", .5 * rate)
        report_runs(lost * 2 >= len(parts), "half_or_more_missing", .5 * rate)
        # Compare mutually observed points only. Use source coordinate units before scaling.
        steps = np.linalg.norm(np.diff(pose, axis=0), axis=2) / recording_options.get("coordinate_scale", 1.)
        peak = np.max(steps, axis=1, initial=0, where=np.isfinite(steps))
        still = (np.isfinite(steps).sum(1) * 2 >= len(parts)) & (peak <= .05)
        report_runs(np.r_[False, still], "near_stationary", rate)
        for name, distance in zip(parts, steps.T):
            report_runs(np.r_[False, distance > 20], "jump", landmark=name)
        if reason == "kept":
            # Pool centered products without stacking the full dataset or losing
            # small variances to cancellation on almost constant trajectories.
            matrix = _pose_matrix(pose, front, rear)
            center = matrix.mean(0)
            matrix -= center
            delta = center - mean
            cross += matrix.T @ matrix + np.outer(delta, delta) * (count * n / (count + n))
            mean += delta * (n / (count + n))
            count += n

    segments_df = pd.DataFrame(records)
    points = pd.DataFrame(landmarks)
    windows = pd.DataFrame(events, columns=["session", "segment", "kind", "landmark", "start", "end", "frames", "seconds"])
    eigenvalues = np.maximum(np.linalg.eigvalsh(cross)[::-1], 0) / max(1, count - 1)
    recording_options.update(bodyparts=parts, anterior=anterior, posterior=posterior)
    recording_options.setdefault("confidence_threshold", km.CONFIDENCE_THRESHOLD)
    return _save_diagnostics(sources, runs_dir, segments_df, points, windows, settings, eigenvalues,
                             latent_dim, fps, stride, max_loss_fraction, checkpoint, iteration,
                             normalization, recording_options)


def _save_diagnostics(sources, runs_dir, segments, points, windows, settings, eigenvalues,
                      latent_dim, fps, stride, max_loss, checkpoint, iteration, normalization, options):
    current = settings.loc[settings.current].iloc[0]
    selected = settings.loc[settings.recommended]
    n = int(segments.frames.sum())
    remarks = []
    flags = []
    if selected.empty:
        remarks.append("No segment currently qualifies. Inspect the exclusion reasons before tightening filters.")
    else:
        best = selected.iloc[0]
        flags = [f"--min-segment-frames {best.min_segment_frames}",
                 f"--interpolate-gap-frames {best.interpolate_gap_frames}"]
        if best.interpolate_gap_frames == 0:
            flags.append(f"--gap-factor {best.gap_factor:g}")
        remarks.append(f"Try {' '.join(flags)} with stride {stride}. This retains {best.source_rows:,} of "
                       f"{current.source_rows:,} currently included source rows and {best.lagged_frames:,} of "
                       f"{current.lagged_frames:,} estimated AR windows.")
        remarks.append(f"Retained segments change from {current.segments:,} to {best.segments:,} "
                       f"with {best.extra_splits:,} additional splits. "
                       f"Segments under 0.5 s change from {current.short_segments} to {best.short_segments}. "
                       f"Bridged source frames change from {current.bridged_source_frames} to "
                       f"{best.bridged_source_frames}.")
    # Conditioning of the requested subspace matters for whitening. Alignment
    # itself imposes a constraint, so the full spectrum can be singular by design.
    spectrum = eigenvalues[:latent_dim]
    ratio = None
    if len(spectrum) == latent_dim and spectrum[-1] > 0:
        ratio = float(spectrum[0] / spectrum[-1])
    eps = np.finfo(np.float32).eps
    supported = int((eigenvalues > eigenvalues[0] * eps / .01).sum())
    if current.model_frames and supported < latent_dim:
        if supported:
            remarks.append(f"Compare --latent-dim {supported}. Only {supported} pose components pass the "
                           "float32 conditioning screen before added noise.")
        else:
            remarks.append("No resolved pose variation. Inspect tracking and missing values before fitting.")
    if current.model_frames < len(eigenvalues) + 3:
        remarks.append("Too few retained frames for Keypoint-MoSeq PCA. Include more data.")
    if (windows.kind == "missing").any():
        worst = points.loc[points.longest_run.idxmax()]
        remarks.append(f"Review {worst.session}, {worst.landmark} ({worst.longest_seconds:.3g} s missing). "
                       "Timestamp gap settings cannot prevent interpolation of missing landmarks in existing rows.")
    if (windows.kind == "jump").any():
        remarks.append("Review large jumps for swaps, occlusions or tracking failures before excluding frames.")
    if (windows.kind == "near_stationary").any():
        remarks.append("Check stationary periods against video. Genuine freezing or rest may be informative.")
    ar_info = None
    if checkpoint is not None:
        ar_info, states = _ar_conditions(checkpoint, iteration)
        active = states[states.frames > 0]
        risky = active[active.condition_times_float32_eps >= .01]
        ar_info["flagged_states"] = risky.state.tolist()
        if len(active):
            worst = active.loc[active.regularized_condition.idxmax()]
            remarks.append(f"Snapshot {ar_info['iteration']} has {len(risky)} flagged states among "
                           f"{len(active)} occupied states. Highest AR condition number "
                           f"{worst.regularized_condition:.3g} in state {int(worst.state)}.")
        if len(risky):
            remarks.append("Test --double-precision throughout fitting "
                           "because the SLDS also redraws AR parameters.")
        if ar_info["latent_dim"] != latent_dim:
            remarks.append("The checkpoint latent dimension differs from the requested PCA dimension.")

    fractions = {str(t): float((segments.seconds < t).mean()) for t in (.5, 1, 2)}
    missing = (points.groupby("landmark").missing_frames.sum() / n).sort_values(ascending=False)
    summary = dict(source_fps=fps, stride=stride, model_fps=fps / stride, segments=len(segments),
                   segment_counts=segments.status.value_counts().to_dict(), fractions_shorter_than_seconds=fractions,
                   sampled_frames=n, training_frames=int(current.model_frames),
                   multiple_missing_frames=int(segments.multiple_missing.sum()),
                   all_missing_frames=int(segments.all_missing.sum()), inserted_frames=int(segments.inserted_frames.sum()),
                   missing_fraction_by_landmark=missing.to_dict(),
                   review_counts=windows.kind.value_counts().to_dict(), latent_dim=latent_dim,
                   pca_covariance_condition=ratio, pca_eigenvalues=eigenvalues.tolist(),
                   checkpoint=ar_info, max_loss_fraction=max_loss, suggested_flags=" ".join(flags),
                   recommendations=remarks)
    out = km._create_run_directory(sources[0].parent, runs_dir, suffix="_stability")
    km._save_preprocessing(out, normalization, fps=fps, stride=stride, sources=sources,
                           min_segment_frames=int(current.min_segment_frames),
                           interpolate_gap_frames=int(current.interpolate_gap_frames),
                           gap_factor=float(current.gap_factor), **options)
    for name, table in (("segments", segments), ("landmarks", points), ("review", windows), ("settings", settings)):
        table.to_csv(out / f"{name}.csv", index=False)
    if ar_info is not None:
        states.to_csv(out / "ar_states.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    lines = [
        "Keypoint-MoSeq stability diagnostics", "",
        f"{len(segments):,} segments at {fps / stride:g} Hz, {n:,} sampled frames, {current.model_frames:,} retained.",
        f"Excluded {(segments.status == 'short').sum():,} short segments and "
        f"{(segments.status == 'absent_landmark').sum():,} others missing an entire landmark.",
        "Segment fractions below " + ", ".join(f"{t} s = {f:.1%}" for t, f in fractions.items()) + ".",
        "Highest missing fractions across all segments are " +
        ", ".join(f"{name} {fraction:.1%}" for name, fraction in missing.head(3).items()) + ".",
        f"{summary['multiple_missing_frames']:,} frames lack multiple landmarks. "
        f"{summary['all_missing_frames']:,} lack all landmarks, including {summary['inserted_frames']:,} inserted frames.",
        f"Aligned pose covariance condition at D={latent_dim} = {ratio:.4g}." if ratio is not None
        else f"Aligned pose covariance is singular or unavailable at D={latent_dim}.",
        "", "Settings to test", "", *remarks, "", "How to interpret the checks", "",
        f"Allow at most {max_loss:.1%} loss of source rows and estimated three-lag AR windows. "
        "Prefer fewer sub-0.5 s segments, then minimize bridged source frames plus "
        f"{AR_LAGS * stride} source frames per additional split. Each split restarts the AR history.",
        "Review times are source timestamps in seconds. Missing runs of at least 0.5 s are flagged. "
        "Near-stationary means at least 1 s with half the landmarks visible and no observed step above "
        "0.05 input units. A jump exceeds 20 input units per sampled step. These thresholds assume mm.",
        "PCA uses retained, interpolated, heading-aligned poses without added noise. A condition number "
        "times float32 epsilon of at least 0.01 flags potential precision loss. Verify with a scan.",
    ]
    if ar_info is not None:
        lines.append("Checkpoint results describe the supplied snapshot independently of the Parquet selection. "
                     "AR conditions include the saved prior and exclude padding.")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    for message in remarks:
        logger.info("%s", message)
    return out


if __name__ == "__main__":
    from .cli import diagnostics_cli

    diagnostics_cli()
