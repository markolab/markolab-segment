"""Fit a shared 3D Keypoint-MoSeq model and label the original frames."""

from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import import_module
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import warnings

import numpy as np
import pandas as pd
from pyarrow.parquet import read_schema

logger = logging.getLogger(__name__)


SESSION_KEY = "session_uuid"
TIMESTAMP_KEY = "timestamp"
START_TIME_KEY = "start_time"
SUBJECT_KEY = "subject"
TREATMENT_KEY = "session"
VEHICLE_LABEL = "veh"
SYLLABLE_KEY = "syllable"
SYLLABLE_MOVIE_GRID = (2, 3)
SYLLABLE_MOVIE_COVERAGE = 0.9
COORDINATE_TEMPLATE = "{part}_{axis}_mm"
CONFIDENCE_TEMPLATE = "{part}_confidence"
CONFIDENCE_THRESHOLD = 0.5
ERROR_SLOPE = -0.5
ERROR_INTERCEPT = 0.25
ANTERIOR = ("left_shoulder", "right_shoulder")
POSTERIOR = ("left_hip", "right_hip")
TORSO_PARTS = (
    "back_bottom", "back_middle_lower", "back_middle_upper", "back_top",
    *POSTERIOR, *ANTERIOR,
)
BODY_PARTS = (*TORSO_PARTS, "left_ear", "right_ear")
TAIL_PARTS = ("tail_base", "tail_middle", "tail_tip")
DEFAULT_SKELETON = (
    ("back_bottom", "back_middle_lower"),
    ("back_middle_lower", "back_middle_upper"),
    ("back_middle_upper", "back_top"),
    ("back_bottom", "left_hip"),
    ("back_bottom", "right_hip"),
    ("left_hip", "left_shoulder"),
    ("right_hip", "right_shoulder"),
    ("back_top", "left_shoulder"),
    ("back_top", "right_shoulder"),
    ("back_top", "left_ear"),
    ("back_top", "right_ear"),
    ("left_ear", "right_ear"),
    ("left_ear", "snout"),
    ("right_ear", "snout"),
    ("back_bottom", "tail_base"),
    ("tail_base", "tail_middle"),
    ("tail_middle", "tail_tip"),
)
MIN_SEGMENT_FRAMES = 10
NAN_WARNING_THRESHOLD = 0.10
GAP_FACTOR = 2.5
AR_KAPPA_FACTOR = 10.0
APPLY_BATCH_SIZE = 4
SCAN_KAPPAS = (1e2, 1e3, 1e4, 1e5, 1e6)
SCAN_AR_ITERS = 8
SCAN_FIT_ITERS = 30
SCAN_TRAIN_SECONDS = 15.0
TARGET_DURATION = 0.4


@contextmanager
def jax_precision(single_precision):
    if not single_precision:
        yield
        return

    # Keypoint-MoSeq enables float64 on import.
    import_module("keypoint_moseq")
    from jax import config

    previous = config.read("jax_enable_x64")
    config.update("jax_enable_x64", False)
    try:
        logger.info("Using single precision for JAX computations")
        yield
    finally:
        config.update("jax_enable_x64", previous)


def _create_run_directory(anchor, runs_dir):
    root = Path(runs_dir) if runs_dir is not None else anchor.parent / "_kpms"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    project = root / f"{timestamp}-{uuid4()}"
    project.mkdir(parents=True)
    logger.info("Saving Keypoint-MoSeq run artifacts to %s", project)
    return project


def _sample_segment(times, coordinates, stride, frame_numbers, confidences=None):
    if frame_numbers is None:
        scores = confidences[::stride].copy() if confidences is not None else None
        return times[::stride], coordinates[::stride].copy(), None, scores

    frame_numbers = frame_numbers - frame_numbers[0]
    sampled_frames = np.arange(0, frame_numbers[-1] + 1, stride)
    sampled_times = np.interp(sampled_frames, frame_numbers, times)
    observed = frame_numbers % stride == 0
    label_indices = frame_numbers // stride
    # Keep gaps on the model time grid. format_data imputes NaNs with low confidence.
    pose = np.full((len(sampled_frames), *coordinates.shape[1:]), np.nan, dtype=coordinates.dtype)
    pose[label_indices[observed]] = coordinates[observed]
    scores = None
    if confidences is not None:
        scores = np.zeros((len(sampled_frames), confidences.shape[1]), dtype=confidences.dtype)
        scores[label_indices[observed]] = confidences[observed]
    return sampled_times, pose, label_indices, scores


def _recording_values(recordings, key):
    values = recordings[key]
    first = values.first()
    if first.isna().any() or values.nunique(dropna=False).ne(1).any():
        raise ValueError(f"Each recording needs one nonmissing {key!r} value for size normalization.")
    return first.astype(str).to_dict()


def _vehicle_size_factors(frames, recordings, subjects, treatments, vehicle_label,
                          width_columns, timestamp_key, skip_start_seconds):
    widths_by_mouse = defaultdict(list)
    width_indices = frames.columns.get_indexer(width_columns)
    vehicle_label_key = vehicle_label.strip().casefold()
    for session, indices in recordings.indices.items():
        if session not in subjects or treatments[session].strip().casefold() != vehicle_label_key:
            continue
        if skip_start_seconds:
            times = frames[timestamp_key].iloc[indices].to_numpy(dtype=float)
            indices = indices[times >= times.min() + skip_start_seconds]
        coordinates = frames.iloc[indices, width_indices].to_numpy(dtype=float).reshape(-1, 2, 2, 3)
        widths = np.linalg.norm(coordinates[:, :, 0] - coordinates[:, :, 1], axis=-1)
        widths_by_mouse[subjects[session]].append(widths)

    body_sizes = {}
    missing = []
    for mouse in sorted(set(subjects.values())):
        samples = widths_by_mouse.get(mouse)
        if samples:
            widths = np.concatenate(samples)
            valid = np.isfinite(widths) & (widths > 0)
            if valid.any(axis=0).all():
                body_sizes[mouse] = float(np.mean(np.nanmedian(np.where(valid, widths, np.nan), axis=0)))
                continue
        missing.append(mouse)
    if missing:
        raise ValueError(f"Size normalization needs valid shoulder and hip widths in "
                         f"{vehicle_label!r} recordings for: {', '.join(missing)}. "
                         "Use --exclude-subject to leave a mouse unlabeled.")
    reference = float(np.median(list(body_sizes.values())))
    return {mouse: reference / size for mouse, size in body_sizes.items()}


def _prepare_recordings(
    source, *, bodyparts=BODY_PARTS, include_tail=False, session_key=SESSION_KEY,
    timestamp_key=TIMESTAMP_KEY, start_time_key=START_TIME_KEY,
    coordinate_template=COORDINATE_TEMPLATE, since=None, fps=100, stride=3,
    train_seconds=None, gap_factor=GAP_FACTOR, min_segment_frames=MIN_SEGMENT_FRAMES,
    interpolate_gap_frames=0, skip_start_seconds=None,
    size_normalize=False, subject_key=SUBJECT_KEY, treatment_key=TREATMENT_KEY,
    vehicle_label=VEHICLE_LABEL, size_factors=None, exclude_subjects=(),
    confidence_template=CONFIDENCE_TEMPLATE, confidence_threshold=CONFIDENCE_THRESHOLD,
):
    if not np.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
        raise ValueError("Confidence threshold must be finite and between 0 and 1.")
    if train_seconds == 0:
        train_seconds = None
    if skip_start_seconds is not None and (not np.isfinite(skip_start_seconds) or skip_start_seconds < 0):
        raise ValueError("Warm-up trim must be a finite, nonnegative number of seconds.")
    if len(bodyparts) != len(set(bodyparts)):
        raise ValueError("Bodypart names must be unique.")
    if exclude_subjects and not size_normalize:
        raise ValueError("--exclude-subject requires --size-normalize.")
    parts = list(dict.fromkeys((*bodyparts, *(TAIL_PARTS if include_tail else ()))))
    frame_keys = [session_key, timestamp_key]
    try:
        columns = [coordinate_template.format(part=part, axis=axis)
                   for part in parts for axis in "xyz"]
        if size_normalize and size_factors is None:
            width_columns = [coordinate_template.format(part=part, axis=axis)
                             for part in (*ANTERIOR, *POSTERIOR) for axis in "xyz"]
    except (AttributeError, IndexError, KeyError, ValueError) as exc:
        raise ValueError("Coordinate template must use the {part} and {axis} fields.") from exc
    read_columns = [*frame_keys, *columns]
    if size_normalize:
        read_columns.append(subject_key)
        if size_factors is None:
            read_columns.append(treatment_key)
            read_columns.extend(name for name in width_columns if name not in columns)
    # Include size-calibration landmarks even when they are not model inputs.
    confidence_parts = list(dict.fromkeys((*parts, *ANTERIOR, *POSTERIOR))) if (
        size_normalize and size_factors is None
    ) else parts
    confidence_columns = []
    if confidence_template is not None:
        try:
            if "{part}" not in confidence_template:
                raise ValueError
            confidence_columns = [confidence_template.format(part=part) for part in confidence_parts]
        except (AttributeError, IndexError, KeyError, ValueError) as exc:
            raise ValueError("Confidence template must use the {part} field.") from exc
        read_columns.extend(confidence_columns)
    required = read_columns.copy()
    if since is not None:
        required.append(start_time_key)
    if len(required) != len(set(required)):
        raise ValueError("Frame keys, coordinate columns, and metadata columns must be distinct.")
    missing = sorted(set(required) - set(read_schema(source).names))
    if missing:
        hint = " Set --confidence-template to match the merged score columns." if (
            set(missing) & set(confidence_columns)
        ) else ""
        raise ValueError(f"Missing Parquet columns: {', '.join(missing)}.{hint}")

    filters = [(start_time_key, ">=", since)] if since is not None else None
    logger.debug("Reading %d Parquet columns with filter %s", len(read_columns), filters)
    frames = pd.read_parquet(source, engine="pyarrow", columns=read_columns,
                             filters=filters).reset_index(drop=True)
    if frames.empty:
        raise ValueError("No rows match the recording selection.")
    if not pd.api.types.is_numeric_dtype(frames[timestamp_key]):
        raise ValueError(f"{timestamp_key!r} must contain timestamps in seconds.")
    times = frames[timestamp_key].to_numpy(dtype=float, na_value=np.nan)
    if frames[session_key].isna().any() or not np.isfinite(times).all():
        raise ValueError(f"Each row needs a {session_key!r} value and a finite {timestamp_key!r}.")
    if frames.duplicated(frame_keys).any():
        raise ValueError(f"{session_key!r} and {timestamp_key!r} must uniquely identify each frame.")

    if confidence_columns:
        masked = 0
        for part, column in zip(confidence_parts, confidence_columns):
            scores = frames[column].to_numpy(dtype=float, na_value=np.nan)
            finite = np.isfinite(scores)
            # Tracker scores can exceed one; kp-moseq accepts nonnegative confidences.
            if (scores[finite] < 0).any():
                raise ValueError(f"Confidence column {column!r} must contain nonnegative scores.")
            rejected = ~finite | (scores < confidence_threshold)
            xyz_columns = [coordinate_template.format(part=part, axis=axis) for axis in "xyz"]
            frames.loc[rejected, xyz_columns] = np.nan
            count = int(rejected.sum())
            masked += count
            logger.debug("Confidence mask: %s, %s/%s observations (%.1f%%)",
                         part, f"{count:,}", f"{len(frames):,}", 100 * rejected.mean())
        total = len(frames) * len(confidence_parts)
        logger.info("Masked %s/%s landmark observations (%.1f%%) below confidence %.3g or nonfinite",
                    f"{masked:,}", f"{total:,}", 100 * masked / total, confidence_threshold)

    segments = {}
    training = {}
    confidences = {}
    recordings = frames.groupby(session_key, sort=False)
    logger.info("Loaded %s rows across %s recordings", f"{len(frames):,}", f"{recordings.ngroups:,}")
    size_normalization = None
    excluded_sessions = set()
    if size_normalize:
        subjects = _recording_values(recordings, subject_key)
        for session, mouse in list(subjects.items()):
            if mouse in exclude_subjects:
                excluded_sessions.add(session)
                del subjects[session]
        if not subjects:
            raise ValueError("No mice remain after --exclude-subject.")
        if excluded_sessions:
            logger.info("Excluding %d recordings for --exclude-subject %s",
                        len(excluded_sessions), ", ".join(exclude_subjects))
        if size_factors is None:
            treatments = _recording_values(recordings, treatment_key)
            size_factors = _vehicle_size_factors(
                frames, recordings, subjects, treatments, vehicle_label,
                width_columns, timestamp_key, skip_start_seconds,
            )
        missing = sorted(set(subjects.values()) - size_factors.keys())
        if missing:
            raise ValueError(f"The checkpoint has no size factors for: {', '.join(missing)}")
        size_normalization = {
            "subject_key": subject_key, "treatment_key": treatment_key,
            "vehicle_label": vehicle_label, "size_factors": size_factors,
            "exclude_subjects": list(exclude_subjects),
        }
        logger.info("Using per-mouse size factors for %d mice", len(set(subjects.values())))
    skipped_short = skipped_missing = 0
    skipped_warmup = 0
    bridged_gaps = 0
    for recording, (session, group) in enumerate(recordings):
        if session in excluded_sessions:
            continue
        logger.debug("recording_%d = %s (%s rows)", recording, session, f"{len(group):,}")
        group = group.sort_values(timestamp_key)
        times = group[timestamp_key].to_numpy(dtype=float)
        if skip_start_seconds:
            first = times.searchsorted(times[0] + skip_start_seconds)
            skipped_warmup += first
            if first == len(times):
                continue
            group = group.iloc[first:]
            times = times[first:]
        rows = group.index.to_numpy()
        xyz = group[columns].to_numpy(dtype=np.float32, copy=True).reshape(-1, len(parts), 3)
        xyz[~np.isfinite(xyz)] = np.nan
        scores = None
        if confidence_columns:
            scores = group[confidence_columns[:len(parts)]].to_numpy(dtype=np.float32, copy=True)
            scores[~np.isfinite(xyz).all(axis=-1)] = 0
        if size_normalize:
            # Keep the frame centroid while scaling the landmark offsets.
            center = np.nansum(xyz, axis=1, keepdims=True)
            count = np.isfinite(xyz).sum(axis=1, keepdims=True)
            np.divide(center, count, out=center, where=count > 0)
            xyz -= center
            xyz *= size_factors[subjects[session]]
            xyz += center
        intervals = np.diff(times)
        frame_numbers = None
        if interpolate_gap_frames:
            steps = np.maximum(1, np.rint(intervals * fps))
            split = steps > interpolate_gap_frames + 1
            steps = np.where(split, 1, steps).astype(np.intp)
            frame_numbers = np.r_[0, np.cumsum(steps)]
            bridged_gaps += np.count_nonzero(steps > 1)
        else:
            split = intervals > gap_factor / fps
        bounds = np.r_[0, np.flatnonzero(split) + 1, len(times)]
        span = times[-1] - times[0]
        use_clips = train_seconds is not None and span > 2 * train_seconds
        if use_clips:
            clip_centers = times[0] + span * np.array([0.25, 0.75])
            half_clip = train_seconds / 2

        for index, (start, stop) in enumerate(zip(bounds[:-1], bounds[1:])):
            segment = slice(start, stop)
            segment_frames = frame_numbers[segment] if frame_numbers is not None else None
            sampled_times, pose, label_indices, sampled_scores = _sample_segment(
                times[segment], xyz[segment], stride, segment_frames,
                scores[segment] if scores is not None else None,
            )
            if len(pose) < min_segment_frames:
                skipped_short += 1
                continue
            if not np.isfinite(pose).all(axis=2).any(axis=0).all():
                skipped_missing += 1
                continue
            key = f"recording_{recording}_segment_{index}"
            segments[key] = (pose, rows[segment], label_indices)
            if sampled_scores is not None:
                confidences[key] = sampled_scores
            if use_clips:
                for half, center in enumerate(clip_centers):
                    selected = np.abs(sampled_times - center) < half_clip
                    clip = pose[selected]
                    if len(clip) >= min_segment_frames:
                        training[f"{key}_clip_{half}"] = clip
                        if sampled_scores is not None:
                            confidences[f"{key}_clip_{half}"] = sampled_scores[selected]
            elif train_seconds is not None:
                # Keep short recordings intact when they fit within the clip budget.
                training[key] = pose

    if train_seconds is None:
        # format_data replaces dictionary entries when it imputes missing points.
        training = {key: pose for key, (pose, _, _) in segments.items()}
    if not training:
        raise ValueError("No usable training data. Check warm-up trim, frame rate, stride, and keypoint coverage.")
    logger.info(
        "Prepared %d segments at %.3g Hz and %s training frames across %d sequences",
        len(segments), fps / stride, f"{sum(map(len, training.values())):,}", len(training),
    )
    logger.debug("Skipped %d short segments and %d segments missing a landmark",
                 skipped_short, skipped_missing)
    if skip_start_seconds:
        logger.info("Skipped %s rows in the first %.3g seconds of recordings",
                    f"{skipped_warmup:,}", skip_start_seconds)
    if interpolate_gap_frames:
        logger.info("Bridged %s gaps of up to %d missing source frames",
                    f"{bridged_gaps:,}", interpolate_gap_frames)
    return frames[frame_keys].copy(), segments, training, parts, size_normalization, confidences


def _save_pca_scree(pca, project):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    variance = 100 * np.asarray(pca.explained_variance_ratio_)
    cumulative = np.cumsum(variance)
    components = np.arange(1, len(variance) + 1)
    fig, (scree, total) = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    try:
        scree.bar(components, variance)
        scree.set(xlabel="PC number", ylabel="Variance explained (%)", title="Variance per PC")
        scree.xaxis.set_major_locator(MaxNLocator(integer=True))
        total.plot(components, cumulative, marker=".")
        total.set(xlabel="Number of PCs", ylabel="Variance explained (%)",
                  title="Cumulative variance", ylim=(0, 103))
        cutoffs = []
        for target in (80, 90, 95):
            total.axhline(target, color="0.75", linestyle=":", linewidth=0.8)
            index = np.searchsorted(cumulative, target - 1e-10)
            if index < len(components):
                total.scatter(components[index], cumulative[index], zorder=3)
                cutoffs.append(f"{target}%: {components[index]} PCs")
            else:
                cutoffs.append(f"{target}%: not reached")
        total.text(0.97, 0.06, "\n".join(cutoffs), transform=total.transAxes,
                   ha="right", va="bottom", bbox={"facecolor": "white", "edgecolor": "0.85"})
        fig.tight_layout()
        fig.savefig(project / "pca_scree.pdf")
    finally:
        plt.close(fig)
    logger.info("Cumulative PCA variance: %s", ", ".join(cutoffs))


def _warn_missing_keypoints(training, parts, threshold):
    if not 0 <= threshold <= 1:
        raise ValueError("NaN warning threshold must be between 0 and 1.")
    for key, pose in training.items():
        missing = (~np.isfinite(pose).all(axis=-1)).mean(axis=0)
        flagged = [f"{part} ({fraction:.1%})" for part, fraction in zip(parts, missing)
                   if fraction > threshold]
        if flagged:
            logger.warning("Training clip %s has missing keypoints above %.1f%%: %s",
                           key, 100 * threshold, ", ".join(flagged))


def _prepare_model(kpms, project, training, parts, anterior, posterior, fps, latent_dim,
                   skeleton_edges=(), *, nan_warning_threshold=NAN_WARNING_THRESHOLD,
                   confidences=None, confidence_template=CONFIDENCE_TEMPLATE,
                   confidence_threshold=CONFIDENCE_THRESHOLD,
                   error_slope=ERROR_SLOPE, error_intercept=ERROR_INTERCEPT):
    if not np.isfinite([error_slope, error_intercept]).all():
        raise ValueError("Error regression slope and intercept must be finite.")
    if not anterior or not posterior:
        raise ValueError("Specify at least one anterior and one posterior keypoint.")
    part_names = set(parts)
    missing = sorted((set(anterior) | set(posterior)) - part_names)
    if missing:
        raise ValueError(f"Heading keypoints missing from the bodyparts: {', '.join(missing)}")
    missing = sorted({part for edge in skeleton_edges for part in edge} - part_names)
    if missing:
        raise ValueError(f"Skeleton keypoints missing from the bodyparts: {', '.join(missing)}")
    skeleton = [list(edge) for edge in skeleton_edges]
    if not skeleton:
        skeleton = [list(edge) for edge in DEFAULT_SKELETON if part_names.issuperset(edge)]
    if not skeleton:
        # Older Keypoint-MoSeq versions cannot load an empty skeleton.
        skeleton = [[anterior[0], posterior[0]]]
    logger.debug("Landmarks: %s; heading anchors: %s / %s", parts, anterior, posterior)
    # The run directory already exists when Keypoint-MoSeq initializes it.
    kpms.setup_project(
        project, overwrite=True, bodyparts=parts, use_bodyparts=parts, fps=fps,
        anterior_bodyparts=list(anterior), posterior_bodyparts=list(posterior),
        skeleton=skeleton, latent_dim=latent_dim,
        confidence_template=confidence_template, confidence_threshold=confidence_threshold,
        conf_threshold=confidence_threshold,
        error_estimator={"slope": error_slope, "intercept": error_intercept},
    )
    config = kpms.load_config(project)
    logger.info("Confidence-to-error regression: slope %.6g, intercept %.6g",
                error_slope, error_intercept)
    _warn_missing_keypoints(training, parts, nan_warning_threshold)
    scores = {key: confidences[key] for key in training} if confidences else None
    data, metadata = kpms.format_data(training, confidences=scores, **config)
    filter_size = max(1, round(fps))
    sigmasq_loc = float(kpms.estimate_sigmasq_loc(
        data["Y"], data["mask"], filter_size=filter_size,
    ))
    if not np.isfinite(sigmasq_loc) or sigmasq_loc <= 0:
        raise ValueError("Centroid movement variance could not be estimated as a finite positive value. "
                         "Check the training coordinates and recording coverage.")
    kpms.update_config(project, sigmasq_loc=sigmasq_loc)
    config = kpms.load_config(project)
    logger.info("Estimated sigmasq_loc %.6g using a %d-frame centroid filter at %.3g Hz",
                sigmasq_loc, filter_size, fps)
    logger.info("Fitting pose PCA")
    pca = kpms.fit_pca(**data, **config)
    kpms.save_pca(pca, project)
    _save_pca_scree(pca, project)
    kpms.plot_pcs(
        pca, project_dir=project, use_bodyparts=parts, skeleton=config["skeleton"],
        plot_n_pcs=min(max(10, latent_dim), pca.components_.shape[0]), ncols=3, interactive=False,
    )
    return config, data, metadata, pca


def check_pca(
    source, *, fps=100, stride=3, anterior=ANTERIOR, posterior=POSTERIOR,
    latent_dim=6, runs_dir=None, train_seconds=SCAN_TRAIN_SECONDS, skeleton_edges=(),
    nan_warning_threshold=NAN_WARNING_THRESHOLD,
    error_slope=ERROR_SLOPE, error_intercept=ERROR_INTERCEPT,
    **recording_options,
):
    """Save PCA diagnostics for the selected training data."""
    source = Path(source)
    frame_keys, segments, training, parts, _, confidences = _prepare_recordings(
        source, fps=fps, stride=stride, train_seconds=train_seconds, **recording_options,
    )
    del frame_keys, segments
    import keypoint_moseq as kpms

    project = _create_run_directory(source, runs_dir)
    _prepare_model(kpms, project, training, parts, anterior, posterior, fps / stride,
                   latent_dim, skeleton_edges, nan_warning_threshold=nan_warning_threshold,
                   confidences=confidences,
                   confidence_template=recording_options.get("confidence_template", CONFIDENCE_TEMPLATE),
                   confidence_threshold=recording_options.get("confidence_threshold", CONFIDENCE_THRESHOLD),
                   error_slope=error_slope, error_intercept=error_intercept)
    return project


@contextmanager
def _report_sampler_nans(stage, kappa):
    warning_prefix = "Early termination of fitting: NaNs encountered"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=rf"\s*{warning_prefix}\b", category=UserWarning)
        try:
            yield
        except UserWarning as exc:
            if not str(exc).lstrip().startswith(warning_prefix):
                raise
            logger.warning("%s at kappa %.6g: %s", stage, kappa, str(exc).strip())
            raise ValueError(f"{stage} stopped because the sampler encountered NaNs (kappa {kappa:.6g}).") from exc


def _fit_model(
    kpms, project, config, data, metadata, pca, *, kappa, ar_kappa_factor,
    ar_iters, fit_iters, parallel, verbose, ar_only=False, model_name=None, save_every=-1,
):
    ar_kappa = kappa if ar_only else kappa * ar_kappa_factor
    if not all(np.isfinite(value) and value > 0 for value in (kappa, ar_kappa)):
        raise ValueError("AR and full-model kappa must be finite and positive.")
    model = kpms.init_model(data, metadata=metadata, pca=pca, **config)
    model = kpms.update_hypparams(model, kappa=ar_kappa)
    options = {
        **config,
        "parallel_message_passing": parallel,
        "save_every_n_iters": save_every,
        "generate_progress_plots": False,
        "verbose": verbose,
    }
    logger.info("Starting AR fit through iteration %d (kappa %.6g)", ar_iters, ar_kappa)
    with _report_sampler_nans("AR fit", ar_kappa):
        _, name = kpms.fit_model(
            model, data, metadata, project, model_name=model_name, ar_only=True,
            num_iters=ar_iters, **options,
        )
    model, _, _, iteration = kpms.load_checkpoint(project, name)
    if iteration != ar_iters:
        raise ValueError(f"AR fit stopped at iteration {iteration} of {ar_iters}.")
    if ar_only:
        return model

    model = kpms.update_hypparams(model, kappa=kappa)
    last_iter = ar_iters + fit_iters
    logger.info("Starting full-model fit through iteration %d (kappa %.6g)", last_iter, kappa)
    with _report_sampler_nans("Full-model fit", kappa):
        kpms.fit_model(
            model, data, metadata, project, model_name=name, start_iter=ar_iters,
            num_iters=last_iter, **options,
        )
    model, _, _, iteration = kpms.load_checkpoint(project, name)
    if iteration != last_iter:
        raise ValueError(f"Full fit stopped at iteration {iteration} of {last_iter}.")
    logger.info("Full-model checkpoint verified at iteration %d", iteration)
    return model


def _save_fit_metrics(kpms, project, model, data, iteration, fps, metrics):
    from jax_moseq.utils import get_durations

    states = np.asarray(model["states"]["z"])
    mask = np.asarray(data["mask"], dtype=bool)
    durations = get_durations(states, mask)
    metrics.update(
        final_iteration=iteration,
        syllables_used=int(np.unique(states[mask[:, -states.shape[1]:]]).size),
        median_syllable_duration_seconds=float(np.median(durations) / fps),
    )
    (project / "fit_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    kpms.plot_progress(
        model, data, project / "model" / "checkpoint.h5", iteration,
        project_dir=project, model_name="model", fps=fps,
    )


def _label_frames(
    kpms, model, segments, config, n_frames, stride, apply_iters, parallel, verbose,
    *, apply_batch_size=APPLY_BATCH_SIZE, syllable_movies=False, ar_only=False, confidences=None,
):
    from jax_moseq.utils import get_durations

    labels = pd.array(np.full(n_frames, -1, dtype=np.int32), dtype="Int32")
    durations = []
    movie_coordinates, movie_results = {}, {}
    options = {**config, "parallel_message_passing": parallel, "verbose": verbose}
    if ar_only:
        apply_iters = 1
    # Group similar lengths to limit padding within a batch.
    keys = sorted(segments, key=lambda key: len(segments[key][0]))
    logger.info("Applying model to %d segments in batches of up to %d (%d iterations each)",
                len(keys), apply_batch_size, apply_iters)
    for start in range(0, len(keys), apply_batch_size):
        batch = keys[start:start + apply_batch_size]
        coordinates = {key: segments[key][0] for key in batch}
        scores = {key: confidences[key] for key in batch} if confidences else None
        data, metadata = kpms.format_data(coordinates, confidences=scores, **config)
        logger.info("Labeling segments %d–%d of %d (model input shape %s)",
                    start + 1, start + len(batch), len(keys), data["Y"].shape)
        results = kpms.apply_model(
            model, data, metadata, num_iters=apply_iters, save_results=False,
            ar_only=ar_only, **options,
        )
        for key in batch:
            pose, rows, label_indices = segments[key]
            syllables = np.asarray(results[key]["syllable"])
            if syllables.shape != (len(pose),) or (syllables < 0).any():
                raise ValueError(f"Unexpected syllable labels for {key}.")
            # Count bouts within each segment so gaps and recording boundaries split bouts.
            durations.append(get_durations(syllables))
            if label_indices is None:
                labels[rows] = np.repeat(syllables, stride)[:len(rows)]
            else:
                labels[rows] = syllables[label_indices]
            if syllable_movies:
                movie_coordinates[key] = coordinates[key]
                movie_results[key] = {
                    field: np.asarray(results[key][field]) for field in ("syllable", "centroid", "heading")
                }
    labels[labels == -1] = pd.NA
    return labels, np.concatenate(durations), movie_coordinates, movie_results


def _reindex_syllables(labels, movie_results, num_states, order=None):
    valid = ~labels.isna()
    counts = np.bincount(labels[valid].to_numpy(dtype=int), minlength=num_states)
    if not counts.any():
        raise ValueError("No labeled frames are available for syllable ranking.")
    if order is None:
        # Equal counts retain the original model ID order.
        order = np.argsort(-counts, kind="stable")
    order = np.asarray(order)
    if not np.issubdtype(order.dtype, np.integer) or not np.array_equal(np.sort(order), np.arange(num_states)):
        raise ValueError("Saved syllable order must be a permutation of the model state IDs.")
    mapping = np.empty(num_states, dtype=np.int32)
    mapping[order] = np.arange(num_states)
    ranked = labels.copy()
    ranked[valid] = mapping[labels[valid].to_numpy(dtype=int)]
    for result in movie_results.values():
        result["syllable"] = mapping[result["syllable"]]
    frequencies = pd.DataFrame({
        "syllable": np.arange(num_states), "model_syllable": order, "frames": counts[order],
    })
    frequencies["frame_fraction"] = frequencies["frames"] / counts.sum()
    frequencies["cumulative_frame_fraction"] = frequencies["frames"].cumsum() / counts.sum()
    return ranked, frequencies, order


def _save_syllable_quality(project, labels, durations, fps):
    import matplotlib.pyplot as plt

    duration_seconds, counts = np.unique(durations / fps, return_counts=True)
    cumulative_percent = 100 * counts.cumsum() / counts.sum()
    frame_counts = labels.value_counts(dropna=True).sort_index()
    occupancy = 100 * frame_counts / frame_counts.sum()
    median = np.median(durations) / fps
    fig, (duration_ax, occupancy_ax) = plt.subplots(1, 2, figsize=(10, 3.5))
    try:
        duration_ax.step(
            np.r_[0.9 * duration_seconds[0], duration_seconds, 1.1 * duration_seconds[-1]],
            np.r_[0, cumulative_percent, 100], where="post",
        )
        duration_ax.axvline(median, color="0.4", linestyle="--", label=f"Median {median:.2f} s")
        duration_ax.set(xlabel="Bout duration (s)", ylabel="Cumulative bouts (%)", xscale="log",
                        ylim=(0, 105), title="Bout duration")
        duration_ax.legend()
        occupancy_ax.bar(occupancy.index.to_numpy(dtype=int), occupancy.to_numpy(dtype=float))
        occupancy_ax.set(xlabel="Syllable ID", ylabel="Labeled frames (%)", title="Occupancy")
        fig.suptitle("Syllables after labeling all recordings")
        fig.tight_layout()
        fig.savefig(project / "syllable_quality.png", dpi=160)
    finally:
        plt.close(fig)
    logger.info("Wrote syllable quality plots to %s", project / "syllable_quality.png")


def _save_syllable_movies(kpms, project, coordinates, results, config, fps, grid=SYLLABLE_MOVIE_GRID,
                          *, included_syllables=None, output_dir=None):
    rows, cols = grid
    before, after = round(0.25 * fps), max(1, round(0.75 * fps))
    instances = kpms.get_syllable_instances(
        {key: result["syllable"] for key, result in results.items()},
        before_onset_frames=before, after_onset_frames=after,
        min_instance_duration_frames=max(1, round(0.1 * fps)),
        min_instances=rows * cols,
    )
    if included_syllables is not None:
        instances = {syllable: candidates for syllable, candidates in sorted(instances.items())
                     if syllable in included_syllables}
    if not instances:
        logger.warning("No syllables have enough instances for grid movies.")
        return

    bodyparts = config["use_bodyparts"]
    torso = [index for index, part in enumerate(bodyparts) if part in TORSO_PARTS]
    edges = kpms.get_edges(bodyparts, config["skeleton"])
    rng = np.random.default_rng(0)
    movies = {}
    for syllable, candidates in instances.items():
        bouts, poses, centers = [], {}, {}
        for tile, index in enumerate(rng.choice(len(candidates), rows * cols, replace=False)):
            key, start, end = candidates[index]
            clip = slice(start - before, start + after)
            result = results[key]
            poses[tile], centers[tile] = _align_movie_bout(
                coordinates[key][clip], result["centroid"][clip], torso,
                before, result["heading"][start],
            )
            bouts.append((tile, before, before + end - start))
        movies[syllable] = (bouts, poses, centers)

    # Use a shared scale for both views and all syllables.
    extents = [np.nanmax(np.abs(pose)) for _, poses, _ in movies.values() for pose in poses.values()]
    window_size = max(16, int(np.ceil(np.percentile(extents, 95) * 2.2 / 16)) * 16)
    headings = {tile: np.zeros(before + after) for tile in range(rows * cols)}
    movie_root = project / "syllable_movies" if output_dir is None else output_dir
    for view, axes in (("top", [0, 1]), ("side", [0, 2])):
        view_dir = movie_root / view
        view_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Rendering %s-view syllable movies to %s", view, view_dir)
        for syllable, (bouts, poses, centers) in movies.items():
            frames = kpms.grid_movie(
                bouts, rows, cols, video_paths=None, video_frame_indexes=None,
                coordinates={tile: pose[..., axes] for tile, pose in poses.items()},
                centroids={tile: center[..., axes] for tile, center in centers.items()},
                headings=headings, window_size=window_size, scaled_window_size=192,
                before_onset_frames=before, after_onset_frames=after,
                edges=edges, overlay_keypoints=True,
            )
            kpms.write_video_clip(frames, str(view_dir / f"syllable{syllable}.mp4"), fps=fps)


def _align_movie_bout(pose, model_center, torso, onset, heading):
    center = model_center
    if torso:
        torso_center = pose[:, torso].mean(axis=1)
        center = np.where(np.isfinite(torso_center).all(axis=1, keepdims=True), torso_center, center)
    cosine, sine = np.cos(heading), np.sin(heading)
    # Apply the same onset rotation and screen-space height flip to skeleton and marker.
    transform = np.array([[cosine, sine, 0], [-sine, cosine, 0], [0, 0, -1]])
    origin = center[onset]
    return (pose - origin) @ transform.T, (center - origin) @ transform.T


def fit_syllables(
    source, *, output=None, syllable_key=SYLLABLE_KEY, session_key=SESSION_KEY,
    timestamp_key=TIMESTAMP_KEY, fps=100, stride=3, anterior=ANTERIOR, posterior=POSTERIOR,
    latent_dim=6, kappa=None, ar_kappa_factor=AR_KAPPA_FACTOR, ar_iters=50,
    fit_iters=500, apply_iters=100, serial=False, verbose=False, runs_dir=None, skeleton_edges=(),
    apply_batch_size=APPLY_BATCH_SIZE, apply_checkpoint=None, apply_serial=None,
    syllable_movies=False, syllable_movie_grid=SYLLABLE_MOVIE_GRID,
    syllable_movie_coverage=SYLLABLE_MOVIE_COVERAGE,
    nan_warning_threshold=NAN_WARNING_THRESHOLD, ar_only=False,
    error_slope=ERROR_SLOPE, error_intercept=ERROR_INTERCEPT, **recording_options,
):
    """Fit syllables and write them with the chosen frame keys to a Parquet file."""
    source = Path(source)
    output = Path(output) if output is not None else None
    if output is None and apply_checkpoint is not None:
        output = Path(apply_checkpoint) / "syllables.parquet"
    if output is not None and output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if syllable_key in (session_key, timestamp_key):
        raise ValueError("The syllable column must be distinct from the session and timestamp columns.")
    if apply_batch_size < 1:
        raise ValueError("Application batch size must be at least 1.")
    if not 0 < syllable_movie_coverage <= 1:
        raise ValueError("Syllable movie coverage must be greater than zero and at most one.")
    import keypoint_moseq as kpms

    parallel = False if serial else None
    apply_parallel = parallel if apply_serial is None else not apply_serial
    model_fps = fps / stride
    if apply_checkpoint is not None:
        if runs_dir is not None:
            raise ValueError("Checkpoint application writes diagnostics to the existing run directory.")
        project = Path(apply_checkpoint)
        metrics = json.loads((project / "fit_metrics.json").read_text())
        if Path(metrics["source"]).resolve() != source.resolve():
            raise ValueError("SOURCE must match the source of the completed fit.")
        config = kpms.load_config(project)
        # Reuse the fit's masking and noise settings, including legacy unfiltered fits.
        recording_options.update(
            confidence_template=config.get("confidence_template"),
            confidence_threshold=config.get("confidence_threshold", CONFIDENCE_THRESHOLD),
        )
        logger.info("Using checkpoint confidence mask and error regression from config.yml")
        if not np.isclose(model_fps, metrics["model_fps"]):
            raise ValueError("Set --fps and --stride to match the checkpoint's model frame rate.")
        if ar_only and not metrics.get("ar_only", False):
            raise ValueError("--ar-only requires an AR-only checkpoint.")
        ar_only = metrics.get("ar_only", False)
        normalization = metrics.get("size_normalization")
        if normalization is not None:
            recording_options.update(normalization, size_normalize=True)
            if recording_options.get("since") is None and metrics.get("since") is not None:
                recording_options["since"] = datetime.fromisoformat(metrics["since"])
        elif recording_options.get("size_normalize"):
            raise ValueError("--size-normalize requires a size-normalized checkpoint.")
        recording_options.update(bodyparts=config["bodyparts"], include_tail=False, train_seconds=None)
        for option in ("interpolate_gap_frames", "skip_start_seconds"):
            if recording_options.get(option) is None:
                recording_options[option] = metrics.get(option, 0)

    sidecar, segments, training, parts, normalization, confidences = _prepare_recordings(
        source, session_key=session_key, timestamp_key=timestamp_key,
        fps=fps, stride=stride, **recording_options,
    )
    if apply_checkpoint is None:
        training_frames = sum(map(len, training.values()))
        if kappa is None:
            kappa = training_frames
            logger.debug("Defaulted kappa to %d sampled training frames", kappa)
        project = _create_run_directory(output if output is not None else source, runs_dir)
        if output is None:
            output = project / "syllables.parquet"
        config, data, metadata, pca = _prepare_model(
            kpms, project, training, parts, anterior, posterior, model_fps, latent_dim, skeleton_edges,
            nan_warning_threshold=nan_warning_threshold,
            confidences=confidences,
            confidence_template=recording_options.get("confidence_template", CONFIDENCE_TEMPLATE),
            confidence_threshold=recording_options.get("confidence_threshold", CONFIDENCE_THRESHOLD),
            error_slope=error_slope, error_intercept=error_intercept,
        )
        del training
        model = _fit_model(
            kpms, project, config, data, metadata, pca, kappa=kappa,
            ar_kappa_factor=ar_kappa_factor, ar_iters=ar_iters, fit_iters=fit_iters,
            parallel=parallel, verbose=verbose, ar_only=ar_only, model_name="model",
        )
        full_iters = 0 if ar_only else fit_iters
        since = recording_options.get("since")
        _save_fit_metrics(kpms, project, model, data, ar_iters + full_iters, model_fps, {
            "source": str(source.resolve()),
            "syllables_output": str(output.resolve()),
            "training_frames": training_frames,
            "model_fps": model_fps,
            "sigmasq_loc": float(config["cen_hypparams"]["sigmasq_loc"]),
            "confidence_template": config["confidence_template"],
            "confidence_threshold": config["confidence_threshold"],
            "error_estimator": config["error_estimator"],
            "interpolate_gap_frames": recording_options.get("interpolate_gap_frames") or 0,
            "skip_start_seconds": recording_options.get("skip_start_seconds") or 0,
            "latent_dim": latent_dim,
            "ar_kappa": kappa if ar_only else kappa * ar_kappa_factor,
            "kappa": kappa,
            "ar_iterations": ar_iters,
            "full_model_iterations": full_iters,
            "ar_only": ar_only,
            "size_normalization": normalization,
            "since": pd.Timestamp(since).isoformat() if since is not None else None,
        })
        del data, metadata, pca
    else:
        del training
        model, _, _, iteration = kpms.load_checkpoint(project, "model")
        if iteration != metrics["final_iteration"]:
            raise ValueError("The checkpoint does not match the completed fit iteration.")
        logger.info("Applying checkpoint at iteration %d from %s", iteration, project)
    labels, durations, movie_coordinates, movie_results = _label_frames(
        kpms, model, segments, config, len(sidecar), stride, apply_iters, apply_parallel, verbose,
        apply_batch_size=apply_batch_size, syllable_movies=syllable_movies, ar_only=ar_only,
        confidences=confidences,
    )
    order = metrics.get("syllable_order") if apply_checkpoint is not None else None
    labels, frequencies, order = _reindex_syllables(
        labels, movie_results, model["params"]["pi"].shape[0], order=order,
    )
    cumulative_frames = frequencies["frames"].cumsum().to_numpy()
    kept = np.searchsorted(cumulative_frames, syllable_movie_coverage * cumulative_frames[-1]) + 1
    frequencies["within_movie_coverage"] = frequencies["syllable"] < kept
    frequency_path = project / f"{output.stem}_frequencies.csv"
    frequencies.to_csv(frequency_path, index=False)
    logger.info("Using frequency-ranked syllable IDs; first %d cover %.1f%% of labeled frames",
                kept, 100 * frequencies["cumulative_frame_fraction"].iloc[kept - 1])
    logger.info("Saved model IDs, frame counts, and cumulative coverage to %s", frequency_path)
    if apply_checkpoint is None:
        metrics_path = project / "fit_metrics.json"
        metrics = json.loads(metrics_path.read_text())
        metrics["syllable_order"] = order.tolist()
        metrics["syllable_movie_coverage"] = syllable_movie_coverage
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    sidecar[syllable_key] = labels
    _save_syllable_quality(project, labels, durations, model_fps)
    with TemporaryDirectory(prefix=".kpms-output-", dir=output.parent) as staging:
        temporary_output = Path(staging) / output.name
        sidecar.to_parquet(temporary_output, index=False)
        output.hardlink_to(temporary_output)
    labeled = int(sidecar[syllable_key].count())
    logger.info("Wrote %s (%s labeled, %s unlabeled rows)",
                output, f"{labeled:,}", f"{len(sidecar) - labeled:,}")
    if syllable_movies:
        movie_dir = project / f"{output.stem}_movies" if apply_checkpoint is not None else None
        _save_syllable_movies(
            kpms, project, movie_coordinates, movie_results, config, model_fps, syllable_movie_grid,
            included_syllables=set(frequencies.loc[frequencies["within_movie_coverage"], "syllable"]),
            output_dir=movie_dir,
        )

    return output


def scan_kappa(
    source, *, output=None, kappas=SCAN_KAPPAS, target_duration=TARGET_DURATION,
    fps=100, stride=3, anterior=ANTERIOR, posterior=POSTERIOR, latent_dim=6,
    ar_kappa_factor=AR_KAPPA_FACTOR, ar_iters=SCAN_AR_ITERS, fit_iters=SCAN_FIT_ITERS,
    serial=False, verbose=False, runs_dir=None, train_seconds=SCAN_TRAIN_SECONDS, skeleton_edges=(),
    nan_warning_threshold=NAN_WARNING_THRESHOLD, ar_only=False,
    error_slope=ERROR_SLOPE, error_intercept=ERROR_INTERCEPT, **recording_options,
):
    """Compare syllable durations and return the timestamped run directory."""
    source = Path(source)
    if output is not None and runs_dir is not None:
        raise ValueError("Specify either the runs directory or its output alias.")
    if output is not None:
        runs_dir = output
    kappas = sorted(set(map(float, kappas)))
    if len(kappas) < 2 or not all(np.isfinite(k) and k > 0 for k in kappas):
        raise ValueError("Provide at least two distinct, finite, positive kappa values.")

    frame_keys, segments, training, parts, _, confidences = _prepare_recordings(
        source, fps=fps, stride=stride, train_seconds=train_seconds, **recording_options
    )
    del frame_keys, segments
    training_frames = sum(map(len, training.values()))
    import keypoint_moseq as kpms

    model_fps = fps / stride
    parallel = False if serial else None
    prefix = "kappa"
    project = _create_run_directory(source, runs_dir)
    config, data, metadata, pca = _prepare_model(
        kpms, project, training, parts, anterior, posterior, model_fps, latent_dim, skeleton_edges,
        nan_warning_threshold=nan_warning_threshold,
        confidences=confidences,
        confidence_template=recording_options.get("confidence_template", CONFIDENCE_TEMPLATE),
        confidence_threshold=recording_options.get("confidence_threshold", CONFIDENCE_THRESHOLD),
        error_slope=error_slope, error_intercept=error_intercept,
    )
    del training
    for index, kappa in enumerate(kappas, 1):
        logger.info("Scan candidate %d/%d: kappa %.6g", index, len(kappas), kappa)
        _fit_model(
            kpms, project, config, data, metadata, pca, kappa=kappa,
            ar_kappa_factor=ar_kappa_factor, ar_iters=ar_iters, fit_iters=fit_iters,
            parallel=parallel, verbose=verbose, ar_only=ar_only,
            model_name=f"{prefix}-{kappa}", save_every=5,
        )
    figure, median_frames = kpms.plot_kappa_scan(kappas, project, prefix)
    durations = np.asarray(median_frames) / model_fps
    summary = pd.DataFrame({
        "kappa": kappas,
        "ar_only": ar_only,
        "ar_kappa": np.asarray(kappas) * (1 if ar_only else ar_kappa_factor),
        "training_frames": training_frames,
        "sigmasq_loc": float(config["cen_hypparams"]["sigmasq_loc"]),
        "confidence_template": config["confidence_template"],
        "confidence_threshold": config["confidence_threshold"],
        "error_slope": config["error_estimator"]["slope"],
        "error_intercept": config["error_estimator"]["intercept"],
        "median_duration_frames": median_frames,
        "median_duration_seconds": durations,
        "target_duration_seconds": target_duration,
        "distance_to_target_seconds": np.abs(durations - target_duration),
    })
    figure.savefig(project / "durations.png", dpi=160)
    summary.sort_values("distance_to_target_seconds").to_csv(project / "summary.csv", index=False)
    for kappa, duration in zip(kappas, durations):
        logger.info("Kappa %.6g: median syllable duration %.3f s", kappa, duration)
    logger.info("Wrote scan summary and duration plot to %s", project)

    return project
