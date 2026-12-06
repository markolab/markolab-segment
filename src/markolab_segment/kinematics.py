"""Frame-level kinematics from one recording in millimetres and seconds."""

import numpy as np
import pandas as pd

from .kpmoseq import ANTERIOR, BODY_PARTS, CONFIDENCE_THRESHOLD, POSTERIOR, TAIL_PARTS, TORSO_PARTS


def _runs(valid):
    edges = np.diff(np.r_[False, valid, False].astype(int))
    return (slice(a, b) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _unwrap(angle):
    angle = angle.copy()
    for run in _runs(np.isfinite(angle)):
        angle[run] = np.unwrap(angle[run])
    return angle


def _rate(value, t):
    """A centered derivative needs valid observations on both sides."""
    rate = np.full(len(t), np.nan)
    for run in _runs(np.isfinite(value)):
        if run.stop - run.start >= 3:
            rate[run.start + 1:run.stop - 1] = np.gradient(value[run], t[run])[1:-1]
    return rate


def _turning_bias(omega, t):
    """Integrate each observation over its midpoint-to-midpoint support in a centered second."""
    edges = np.r_[t[0], (t[1:] + t[:-1]) / 2, t[-1]]
    left, right = np.maximum(t[0], t - .5), np.minimum(t[-1], t + .5)

    def seconds(mask):
        cumulative = np.r_[0., np.cumsum(mask * np.diff(edges))]
        return np.interp(right, edges, cumulative) - np.interp(left, edges, cumulative)

    valid = seconds(np.isfinite(omega))
    denominator = np.where(valid > 0, valid, np.nan)
    left_bias, right_bias = seconds(omega > 1) / denominator, seconds(omega < -1) / denominator
    return dict(sample_duration_s=np.diff(edges), left_bias=left_bias, right_bias=right_bias,
                turning_bias=left_bias - right_bias,
                turning_valid_s=valid, turning_valid_fraction=valid / np.where(right > left, right - left, np.nan))


def _path_turning(xy, t, half_window):
    # Fit a local quadratic over about 100 ms using the actual timestamps. Its
    # slope is the velocity at the central frame even for asymmetrically spaced samples.
    width = 2 * half_window + 1
    speed = np.full(len(t), np.nan)
    heading = np.full(len(t), np.nan)
    smooth_xy = np.full((len(t), 2), np.nan)
    for run in _runs(np.isfinite(xy).all(axis=1)):
        if run.stop - run.start < width:
            continue
        rows = slice(run.start + half_window, run.stop - half_window)
        times = np.lib.stride_tricks.sliding_window_view(t[run], width)
        points = np.lib.stride_tricks.sliding_window_view(xy[run], width, axis=0)
        span = (times[:, -1] - times[:, 0])[:, None]
        offsets = (times - times[:, half_window, None]) / span
        design = np.stack((np.ones_like(offsets), offsets, offsets**2), axis=2)
        transpose = design.transpose(0, 2, 1)
        coeff = np.linalg.solve(transpose @ design, transpose @ points.transpose(0, 2, 1))
        smooth_xy[rows] = coeff[:, 0]
        velocity = coeff[:, 1] / span
        speed[rows] = np.linalg.norm(velocity, axis=1)
        heading[rows] = np.arctan2(velocity[:, 1], velocity[:, 0])
    heading[speed < 30.] = np.nan  # mm/s
    heading = _unwrap(heading)
    omega = _rate(heading, t)
    dpsi = np.diff(heading, prepend=np.nan)
    ds = np.linalg.norm(np.diff(smooth_xy, axis=0, prepend=np.full((1, 2), np.nan)), axis=1)
    return dict(turning_metrics_psi=heading, turning_metrics_omega_path=omega,
                turning_metrics_curvature=omega / np.where(speed >= 30., speed, np.nan),
                turning_metrics_dpsi=dpsi, turning_metrics_ds=np.where(np.isfinite(dpsi), ds, np.nan),
                **_turning_bias(omega, t))


def _centroid_metrics(columns, label, center, t):
    for axis, values in zip("xyz", center.T):
        columns[f"centroid_{label}_{axis}_mm"] = values
    dt = np.diff(t, prepend=np.nan)
    velocity = np.diff(center, axis=0, prepend=np.full((1, 3), np.nan)) / dt[:, None]
    speed_xy = np.linalg.norm(velocity[:, :2], axis=1)
    direction = np.where(speed_xy > 0, np.arctan2(velocity[:, 1], velocity[:, 0]), np.nan)
    # Successive displacement directions are measured at the interval midpoints.
    theta_rate = np.diff(_unwrap(direction), prepend=np.nan) / np.diff(t - dt / 2, prepend=np.nan)
    columns[f"velocity_{label}_theta_rads_s"] = theta_rate
    columns[f"velocity_{label}_theta_abs_rads_s"] = np.abs(theta_rate)
    columns[f"velocity_{label}_2d_mm_s"] = speed_xy
    columns[f"velocity_{label}_3d_mm_s"] = np.linalg.norm(velocity, axis=1)
    columns[f"velocity_{label}_z_mm_s"] = np.abs(velocity[:, 2])


def _block_kinematics(pose, t, mapping, half_window):
    missing = np.full((len(t), 3), np.nan)

    def point(name):
        return pose[:, mapping[name]] if name in mapping else missing

    shoulders = (point(ANTERIOR[0]) + point(ANTERIOR[1])) / 2
    hips = (point(POSTERIOR[0]) + point(POSTERIOR[1])) / 2
    axis = shoulders - hips
    horizontal = np.linalg.norm(axis[:, :2], axis=1)
    yaw = _unwrap(np.where(horizontal >= 5., np.arctan2(axis[:, 1], axis[:, 0]), np.nan))
    height = axis[:, 2]
    width = (np.linalg.norm(point(ANTERIOR[0]) - point(ANTERIOR[1]), axis=1)
             + np.linalg.norm(point(POSTERIOR[0]) - point(POSTERIOR[1]), axis=1)) / 2
    columns = dict(body_width_mm=width, rearing_height_mm=height, rearing_velocity_mm_s=_rate(height, t),
                   azimuth_rads=yaw, elevation_rads=np.arctan2(height, horizontal),
                   body_yaw_rate_rad_s=_rate(yaw, t), snout_height_mm=point("snout")[:, 2])

    # Fixed landmark membership prevents a low-confidence dropout from moving a centroid.
    groups = {"trunk": TORSO_PARTS[1:], "all": BODY_PARTS, "back": TORSO_PARTS[:4],
              "head": ("left_ear", "right_ear"), "tail": TAIL_PARTS}
    centers = {}
    cos, sin = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    for name, parts in groups.items():
        points = np.stack([point(part) for part in parts], axis=1)
        center = centers[name] = np.median(points, axis=1)
        _centroid_metrics(columns, name, center, t)
        relative = points - centers["trunk"][:, None, :]
        x, y = relative[:, :, 0], relative[:, :, 1]
        relative[:, :, 0], relative[:, :, 1] = cos * x + sin * y, -sin * x + cos * y
        _centroid_metrics(columns, name + "_egocentric", np.median(relative, axis=1), t)
    columns["body_length_centerline_mm"] = (np.linalg.norm(centers["head"] - centers["back"], axis=1)
                                           + np.linalg.norm(centers["back"] - centers["tail"], axis=1))
    columns.update(_path_turning(centers["trunk"][:, :2], t, half_window))
    return pd.DataFrame(columns)


def estimate_kinematics(xyz, scores, timestamps, mapping, *, confidence_threshold=CONFIDENCE_THRESHOLD):
    """Calculate each measure only where its contributing landmarks pass the supplied confidence cutoff.

    Input coordinates are world XYZ in mm with Z above the floor. Rearing height is
    signed shoulder height above hips, and positive rearing velocity means rising.
    Path turning uses the seven-landmark trunk centroid at speeds of at least 30 mm/s.
    Body yaw uses the hip-to-shoulder axis when its horizontal projection is at least 5 mm.
    Positive turns follow increasing angle in arena XY. Turning bias is left minus
    right time (cutoffs +1 and -1 rad/s) divided by valid time in a centered second.
    Sample duration and valid-time coverage exclude clock gaps over 1.5 median frame periods.
    Missing anatomical landmarks yield NaN for measures that need them.
    """
    t = np.asarray(timestamps, dtype=float)
    steps = np.diff(t)
    if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or (steps <= 0).any():
        raise ValueError("Kinematics require finite, strictly increasing timestamps in seconds.")
    if not np.isfinite(confidence_threshold) or confidence_threshold < 0:
        raise ValueError("Kinematic confidence threshold must be finite and nonnegative.")
    xyz, scores = np.asarray(xyz), np.asarray(scores)
    if scores.shape != (len(t), len(mapping)) or xyz.shape != (*scores.shape, 3):
        raise ValueError("Expected matching timestamps, landmark mapping, XYZ coordinates and camera scores.")
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError("Landmark indices must cover each input landmark exactly once.")
    good = np.isfinite(scores) & (scores >= confidence_threshold) & np.isfinite(xyz).all(axis=2)
    pose = np.where(good[:, :, None], xyz, np.nan)
    period = np.median(steps) if len(steps) else .01
    half_window = max(1, round(.05 / period))
    bounds = np.r_[0, np.flatnonzero(steps > 1.5 * period) + 1, len(t)]
    return pd.concat([_block_kinematics(pose[a:b], t[a:b], mapping, half_window)
                      for a, b in zip(bounds[:-1], bounds[1:])], ignore_index=True)
