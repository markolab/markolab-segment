"""Selective XY reconstruction and local height repair for overhead cable artifacts."""

import logging

import numpy as np
import pandas as pd

from .denoise import _observations, _outlier_mask, _reconstruct, _runs
from .kpmoseq import BODY_PARTS

logger = logging.getLogger(__name__)

# Cable-free 95th percentiles (mm) for the same two features as the 99th-percentile detector.
_HEIGHT_CUTOFFS = {
    "back_bottom": (0.05955200, 2.51901093),
    "back_middle_lower": (4.37792969, 1.82696228),
    "back_middle_upper": (15.72418365, 1.53418579),
    "back_top": (8.35154877, 1.74691925),
    "left_hip": (9.86404114, 3.23841095),
    "right_hip": (10.09996033, 3.00042114),
    "left_shoulder": (1.14083862, 1.95944672),
    "right_shoulder": (2.22885971, 2.01296844),
    "left_ear": (6.51285858, 2.53446350),
    "right_ear": (4.43669739, 2.72612991),
}


def _bracketed_runs(flags, trusted, times, blocks, max_seconds):
    for block in blocks:
        usable = block[trusted[block]]
        for start, stop in _runs(flags[block]):
            rows = block[start:stop]
            a, b = usable.searchsorted(rows[[0, -1]])
            if a == 0 or b == len(usable):
                continue
            left, right = usable[a - 1], usable[b]
            span = times[right] - times[left]
            if span <= max_seconds:
                yield rows, left, right, (times[rows] - times[left]) / span


def _transport_height(xyz, trusted, body, part, endpoint, frame):
    """Move an endpoint's target with up to five visible neighbors by a rigid transform."""
    refs = body[trusted[endpoint, body] & trusted[frame, body]]
    if len(refs) < 3:
        return np.nan
    distance = np.linalg.norm(xyz[endpoint, refs] - xyz[endpoint, part], axis=1)
    refs = refs[np.argsort(distance)[:5]]
    src, dst = xyz[endpoint, refs], xyz[frame, refs]
    a, b = src.mean(axis=0), dst.mean(axis=0)
    u, strength, vt = np.linalg.svd((src - a).T @ (dst - b))
    if strength[1] < 1:  # Collinear or coincident reference points.
        return np.nan
    u[:, -1] *= np.linalg.det(u @ vt)  # Exclude reflections.
    return (xyz[endpoint, part] - a) @ (u @ vt)[:, 2] + b[2]


def _repair_body_height(xyz, pose, reliable, flagged, times, blocks, mapping, repaired_z):
    trusted = reliable & ~flagged
    body = np.array([mapping[p] for p in BODY_PARTS if p in mapping], dtype=int)
    for part in body:
        for rows, left, right, weight in _bracketed_runs(flagged[:, part], trusted[:, part], times, blocks, .60):
            height = (1 - weight) * xyz[left, part, 2] + weight * xyz[right, part, 2]
            for i, frame in enumerate(rows):
                start = _transport_height(xyz, trusted, body, part, left, frame)
                end = _transport_height(xyz, trusted, body, part, right, frame)
                if np.isfinite(start) and np.isfinite(end):
                    height[i] = (1 - weight[i]) * start + weight[i] * end
            height = height.astype(pose.dtype, copy=False)
            use = np.isfinite(pose[rows, part, 2]) & (height < xyz[rows, part, 2])
            pose[rows[use], part, 2] = height[use]
            repaired_z[rows[use], part] = True


def _snout_height(xyz, trusted, times, blocks, mapping):
    """Estimate isolated snout height spikes relative to both ears and reject mixed XYZ jumps."""
    height = np.full(len(times), np.nan)
    rejected = np.zeros(len(times), dtype=bool)
    if not {"snout", "left_ear", "right_ear"}.issubset(mapping) or len(times) < 3:
        return height, rejected
    snout = mapping["snout"]
    ears = [mapping["left_ear"], mapping["right_ear"]]
    head = xyz[:, ears].mean(axis=1)
    good = trusted[:, snout] & trusted[:, ears].all(axis=1)
    offset = np.where(good[:, None], xyz[:, snout] - head, np.nan)
    # Compare with measurements about 40–150 ms before and after. Both flanks
    # need support, so sustained or coordinated head lifts can pass through.
    period = np.median(np.diff(times))
    inner = max(1, round(.04 / period))
    outer = max(inner, round(.15 / period))
    width = outer - inner + 1
    flagged = np.zeros(len(times), dtype=bool)
    xy_jump = np.zeros(len(times), dtype=bool)
    for block in blocks:
        if len(block) <= 2 * outer or width < 3:
            continue
        z = pd.Series(offset[block, 2])
        before = z.rolling(width, min_periods=3).median().shift(inner)
        after = z[::-1].rolling(width, min_periods=3).median()[::-1].shift(-inner)
        baseline = np.maximum(before.to_numpy(), after.to_numpy())
        rows = block[outer:-outer]
        # 15.2063 mm is the cable-free 95th percentile above the ear midpoint.
        flagged[rows] = (offset[rows, 2] > 15.2063) & (offset[rows, 2] - baseline[outer:-outer] > 5)
        # The clean 99.9th percentile was 5.7 mm per frame at 100 Hz.
        # Allow 15 mm before treating an accompanying XY jump as an identity error.
        step = np.linalg.norm(np.diff(offset[block, :2], axis=0), axis=1)
        abrupt = step > np.maximum(15., 1500 * np.diff(times[block]))
        xy_jump[block] = np.r_[False, abrupt] | np.r_[abrupt, False]
    rejected = flagged & xy_jump
    for rows, left, right, weight in _bracketed_runs(flagged, good & ~flagged, times, blocks, .30):
        expected = offset[left] + weight[:, None] * (offset[right] - offset[left])
        # A simultaneous lateral excursion makes the identity of the tracked point doubtful.
        rejected[rows] |= np.linalg.norm(offset[rows, :2] - expected[:, :2], axis=1) > 15
        use = ~rejected[rows] & (expected[:, 2] < offset[rows, 2])
        height[rows[use]] = head[rows[use], 2] + expected[use, 2]
    return height, rejected


def repair_cable_pose(xyz, scores, times, mapping, *, n_pcs=10):
    """Return pose, any-reconstruction mask, local-Z repair mask, and snout rejection mask."""
    reliable, blocks = _observations(xyz, scores, times, mapping)
    logger.debug("Detecting cable excursions in %d continuous clock segments", len(blocks))
    conservative = _outlier_mask(xyz, reliable, times, mapping, blocks)
    height_flags = conservative | _outlier_mask(xyz, reliable, times, mapping, blocks, cutoffs=_HEIGHT_CUTOFFS)
    logger.debug("Checking snout motion relative to both ears")
    height, rejected = _snout_height(xyz, reliable & ~height_flags, times, blocks, mapping)
    snout = mapping.get("snout")
    fixed = np.isfinite(height)
    if snout is not None:
        # Exclude these camera measurements from the PCA estimate and from gap-fill endpoints.
        reliable[fixed | rejected, snout] = False
    pose, reconstructed = _reconstruct(xyz, reliable, times, mapping, blocks, conservative,
                                       n_pcs=n_pcs, detect_outliers=True)
    repaired_z = np.zeros_like(reconstructed)
    logger.debug("Estimating local height repairs for %d flagged landmark observations", height_flags.sum())
    _repair_body_height(xyz, pose, reliable, height_flags, times, blocks, mapping, repaired_z)
    if snout is not None:
        pose[fixed, snout, :2] = xyz[fixed, snout, :2]
        pose[fixed, snout, 2] = height[fixed]
        repaired_z[fixed, snout] = True
        pose[rejected, snout] = np.nan
        reconstructed[rejected, snout] = False
    return pose, reconstructed | repaired_z, repaired_z, rejected
