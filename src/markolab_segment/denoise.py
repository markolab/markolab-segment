"""Heading-aligned pose PCA and selective repair of brief upward cable artifacts."""

import logging
import warnings

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .kpmoseq import ANTERIOR, CONFIDENCE_THRESHOLD, POSTERIOR, TORSO_PARTS

logger = logging.getLogger(__name__)

# Reference neighbors and cable-free 99th percentiles (mm) of relative height
# and its excursion above a local median. Calibrated on alternating 30 s blocks.
_OUTLIERS = {
    "back_bottom": (("back_middle_lower", "left_hip", "right_hip"), 2.39549805, 4.69929474),
    "back_middle_lower": (("back_bottom", "back_middle_upper", "back_top"), 6.78284912, 5.76230347),
    "back_middle_upper": (("back_top", "back_middle_lower", "back_bottom"), 16.42114136, 4.95741760),
    "back_top": (("back_middle_upper", "left_shoulder", "right_shoulder"), 10.03749786, 3.18822052),
    "left_hip": (("back_bottom", "back_middle_lower", "right_hip"), 13.31582581, 5.54021301),
    "right_hip": (("back_bottom", "back_middle_lower", "left_hip"), 15.22302002, 6.02243652),
    "left_shoulder": (("back_top", "back_middle_upper", "right_shoulder"), 6.80394043, 3.68014771),
    "right_shoulder": (("back_top", "back_middle_upper", "left_shoulder"), 6.54828522, 4.07414978),
    "left_ear": (("back_top", "left_shoulder", "right_ear"), 11.31190598, 4.98718994),
    "right_ear": (("back_top", "right_shoulder", "left_ear"), 12.37974060, 5.34856171),
}


def _outlier_mask(xyz, reliable, times, mapping, blocks, *, cutoffs=None):
    mask = np.zeros(reliable.shape, dtype=bool)
    for part, (neighbors, height_cut, excursion_cut) in _OUTLIERS.items():
        refs = [mapping[name] for name in neighbors if name in mapping]
        if part not in mapping or len(refs) < 2:
            continue
        if cutoffs is not None:
            height_cut, excursion_cut = cutoffs[part]
        index = mapping[part]
        valid = reliable[:, index] & (reliable[:, refs].sum(axis=1) >= 2)
        heights = np.full(len(times), np.nan)
        ref_z = np.where(reliable[:, refs], xyz[:, refs, 2], np.nan)
        heights[valid] = xyz[valid, index, 2] - np.nanmedian(ref_z[valid], axis=1)
        for block in blocks:
            local = heights[block]
            baseline = pd.Series(local).rolling(61, center=True, min_periods=30).median().to_numpy()
            above = (local > height_cut) & (local - baseline > excursion_cut)
            for start, stop in _runs(above):
                if start == 0 or stop == len(block) or not np.isfinite(local[[start - 1, stop]]).all():
                    continue
                if times[block[stop]] - times[block[start - 1]] <= .30:
                    # Include the four-frame ramps on either side within this continuous block.
                    span = block[max(0, start - 4):stop + 4]
                    mask[span, index] = reliable[span, index]
    return mask


def _runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def _short_fills(xyz, measured, times, blocks):
    """Interpolate bounded runs using two measured endpoints on the same clock."""
    pose = np.where(measured[:, :, None], xyz, np.nan)
    filled = np.zeros_like(measured)
    for block in blocks:
        for part in range(xyz.shape[1]):
            for start, stop in _runs(~measured[block, part]):
                if start == 0 or stop == len(block) or stop - start > 5:
                    continue
                left, right = block[[start - 1, stop]]
                rows = block[start:stop]
                weight = ((times[rows] - times[left]) / (times[right] - times[left]))[:, None]
                pose[rows, part] = xyz[left, part] + weight * (xyz[right, part] - xyz[left, part])
                filled[rows, part] = True
    return pose, filled


def _hampel_outliers(xyz, reliable, blocks):
    """Flag coordinate spikes using the measured neighbors in a 13-sample window."""
    outliers = np.zeros_like(reliable)
    for block in blocks:
        for part in range(xyz.shape[1]):
            trace = np.where(reliable[block, part, None], xyz[block, part], np.nan)
            padded = np.pad(trace, ((6, 6), (0, 0)), mode="reflect")
            windows = np.lib.stride_tricks.sliding_window_view(padded, 13, axis=0)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
                median = np.nanmedian(windows, axis=2)
                mad = np.nanmedian(np.abs(windows - median[:, :, None]), axis=2)
            outliers[block, part] = (np.abs(trace - median) > 3 * 1.4826 * mad).any(axis=1)
    return outliers


def _rotate(pose, yaw):
    result = pose.copy()
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    x, y = pose[:, :, 0], pose[:, :, 1]
    result[:, :, 0], result[:, :, 1] = c * x - s * y, s * x + c * y
    return result


def _body_frame(pose, measured, mapping):
    # Prefer bilateral shoulders and hips. A session with a persistently missing
    # shoulder can establish a body frame from the spine or from one side.
    for names in ((*ANTERIOR, *POSTERIOR), ("back_top", "back_bottom"), *zip(ANTERIOR, POSTERIOR)):
        if not all(p in mapping for p in names):
            continue
        anchors = [mapping[p] for p in names]
        torso = pose[:, anchors]
        center = torso.mean(axis=1)
        front, rear = np.split(torso[:, :, :2], 2, axis=1)
        direction = front.mean(axis=1) - rear.mean(axis=1)
        yaw = np.arctan2(direction[:, 1], direction[:, 0])
        yaw[np.linalg.norm(direction, axis=1) < 5] = np.nan
        trusted = measured[:, anchors].all(axis=1) & np.isfinite(yaw)
        if trusted.sum() >= 3:
            break
    if trusted.all() or trusted.sum() < 3:
        return center, yaw, trusted

    # A cable may obscure both shoulders. Register the remaining torso landmarks
    # to their typical positions in frames with a measured shoulder-to-hip heading.
    parts = [mapping[p] for p in TORSO_PARTS if p in mapping and measured[trusted, mapping[p]].any()]
    reference = _rotate(pose[trusted][:, parts] - center[trusted, None], -yaw[trusted])
    reference = np.nanmedian(np.where(measured[trusted][:, parts, None], reference, np.nan), axis=0)
    rows = np.flatnonzero(~trusted & (measured[:, parts].sum(axis=1) >= 2))
    visible = measured[rows][:, parts, None]
    count = visible.sum(axis=1)
    reference_center = np.sum(reference * visible, axis=1) / count
    points = pose[rows][:, parts]
    point_center = np.where(visible, points, 0).sum(axis=1) / count
    ref_xy = (reference - reference_center[:, None])[:, :, :2]
    xy = np.where(visible, points - point_center[:, None], 0)[:, :, :2]
    dot = np.sum(ref_xy * xy, axis=(1, 2))
    cross = np.sum(ref_xy[:, :, 0] * xy[:, :, 1] - ref_xy[:, :, 1] * xy[:, :, 0], axis=1)
    # Require a projected spread corresponding to a pair at least 5 mm apart.
    spread = np.sqrt(np.sum(ref_xy**2 * visible, axis=(1, 2)) / count[:, 0])
    good = (spread >= 2.5) & (np.hypot(dot, cross) >= 2.5 * spread * count[:, 0])
    use = rows[good]
    yaw[use] = np.arctan2(cross[good], dot[good])
    center[use] = point_center[good] - _rotate(reference_center[good, None], yaw[use])[:, 0]
    trusted[use] = True
    return center, yaw, trusted


def _masked_pca(aligned, measured, train, n_pcs):
    """Fit loadings on observed entries and project each frame on its visible axes."""
    observed = measured & train[:, None]
    counts = observed.sum(axis=0)
    mean = np.where(observed[:, :, None], aligned, 0).sum(axis=0) / counts.clip(min=1)[:, None]
    flat = np.where(measured[:, :, None], aligned - mean, 0).reshape(len(aligned), -1)
    training = flat[train]
    # Zero residuals only initialize the basis. Subsequent least-squares fits
    # use the original observation masks for both frame scores and loadings.
    eigenvalues, vectors = np.linalg.eigh(training.T @ training)
    rank = min(n_pcs, np.count_nonzero(eigenvalues > max(1e-10, eigenvalues[-1] * 1e-10)))
    logger.debug("Fitting masked PCA with %d PCs on %d heading-aligned frames", rank, len(training))
    basis = vectors.T[::-1][:rank]  # eigh returns eigenvalues in increasing order.
    patterns, inverse = np.unique(measured & (counts > 0), axis=0, return_inverse=True)
    groups = [(np.flatnonzero(inverse == i), np.repeat(parts, 3))
              for i, parts in enumerate(patterns) if parts.any()]

    def project():
        scores = np.full((len(flat), rank), np.nan)
        for rows, axes in groups:
            visible = basis[:, axes]
            # Loadings have unit norm. Suppress directions with less than 5%
            # of their amplitude visible to avoid amplifying observation noise.
            u, strength, vt = np.linalg.svd(visible, full_matrices=False)
            keep = strength > .05
            projection = (vt[keep].T / strength[keep]) @ u[:, keep].T
            scores[rows] = flat[np.ix_(rows, axes)] @ projection
        return scores

    scores = project()
    if rank and not observed[train][:, counts > 0].all():
        prev_error = np.inf
        for iteration in range(1, 21):
            design = np.column_stack((np.ones(len(scores)), scores))
            loadings = np.zeros_like(basis)
            error = 0.
            for part in np.flatnonzero(counts):
                rows = observed[:, part]
                axes = slice(3 * part, 3 * part + 3)
                values = aligned[rows, part]
                coeff = np.linalg.lstsq(design[rows], values, rcond=1e-6)[0]
                mean[part], loadings[:, axes] = coeff[0], coeff[1:]
                flat[measured[:, part], axes] = aligned[measured[:, part], part] - mean[part]
                error += np.sum((values - design[rows] @ coeff) ** 2)
            basis = np.linalg.svd(loadings, full_matrices=False)[2]
            scores = project()
            logger.debug("Masked PCA iteration %d, squared residual %.6g", iteration, error)
            if abs(prev_error - error) <= 1e-4 * max(1., error):
                break
            prev_error = error
    mean[counts == 0] = np.nan
    return scores, basis, mean


def _pca_pose(pose, measured, mapping, blocks, n_pcs):
    center, yaw, trusted = _body_frame(pose, measured, mapping)
    prediction = np.full(pose.shape, np.nan)
    if trusted.sum() < 3:
        logger.debug("Skipping PCA reconstruction: fewer than three frames have a reliable heading")
        return prediction
    learned = measured[trusted].any(axis=0)
    valid = np.isfinite(yaw) & measured[:, learned].any(axis=1)
    aligned = _rotate(pose - center[:, None], -yaw)
    scores, basis, mean = _masked_pca(aligned, measured & valid[:, None], trusted, n_pcs)
    # Smooth only within continuous runs where a frame score can be estimated.
    for block in blocks:
        for start, stop in _runs(valid[block]):
            rows = block[start:stop]
            window = min(9, (len(rows) - 1) // 2 * 2 + 1)
            if window >= 3:
                if scores.shape[1]:
                    scores[rows] = savgol_filter(scores[rows], window, 2, axis=0)
                center[rows] = savgol_filter(center[rows], window, 2, axis=0)
    local = (scores[valid] @ basis).reshape(valid.sum(), pose.shape[1], 3) + mean
    prediction[valid] = _rotate(local, yaw[valid]) + center[valid, None]
    return prediction


def _observations(xyz, scores, times, mapping):
    missing = [p for p in (*ANTERIOR, *POSTERIOR) if p not in mapping]
    if missing:
        raise ValueError(f"Heading-aligned denoising requires landmarks {', '.join(missing)}.")
    reliable = np.isfinite(scores) & (scores >= CONFIDENCE_THRESHOLD) & np.isfinite(xyz).all(axis=2)
    steps = np.diff(times)
    gaps = np.flatnonzero(steps > 1.5 * np.median(steps)) + 1 if len(steps) else []
    blocks = np.split(np.arange(len(times)), gaps)
    return reliable, blocks


def _reconstruct(xyz, reliable, times, mapping, blocks, flagged, *, n_pcs, detect_outliers):
    measured = reliable & ~flagged
    pose, filled = _short_fills(xyz, measured, times, blocks)
    logger.debug("Interpolated %d landmark observations across short gaps", filled.sum())
    if detect_outliers and not flagged.any():
        logger.debug("Skipping PCA reconstruction: no body landmark outliers detected")
        return pose, filled
    model_pose = pose
    if detect_outliers:
        # Keep unflagged camera observations in the export. Isolated spikes
        # outside the repair windows still need to be excluded from the model.
        measured = measured & ~_hampel_outliers(xyz, measured, blocks)
        model_pose, _ = _short_fills(xyz, measured, times, blocks)
    prediction = _pca_pose(model_pose.astype(np.float64), measured, mapping, blocks, n_pcs)
    # PCA can repair a detected cable excursion from the other landmarks.
    # Actual dropouts keep their bounded linear fill or remain missing.
    use = (flagged if detect_outliers else reliable) & np.isfinite(prediction).all(axis=2)
    pose[use] = prediction[use]
    return pose, filled | use


def reconstruct_pose(xyz, scores, times, mapping, *, n_pcs, detect_outliers):
    """Return reconstructed world coordinates and a mask of linear fills and PCA repairs."""
    reliable, blocks = _observations(xyz, scores, times, mapping)
    if detect_outliers:
        flagged = _outlier_mask(xyz, reliable, times, mapping, blocks)
    else:
        flagged = _hampel_outliers(xyz, reliable, blocks)
    return _reconstruct(xyz, reliable, times, mapping, blocks, flagged,
                        n_pcs=n_pcs, detect_outliers=detect_outliers)


def denoise_pose(xyz, scores, times, mapping, *, n_pcs, detect_outliers):
    """Fit all available landmarks in body coordinates and return world coordinates."""
    pose, _ = reconstruct_pose(xyz, scores, times, mapping, n_pcs=n_pcs, detect_outliers=detect_outliers)
    return pose
