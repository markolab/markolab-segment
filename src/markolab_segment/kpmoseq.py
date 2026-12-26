"""Fit a shared 3D Keypoint-MoSeq model and label the original frames."""

from collections import defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import logging
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow.parquet import ParquetFile, ParquetWriter, read_schema

logger = logging.getLogger(__name__)


class NoUsableTrainingData(ValueError):
    """No training sequence survived preprocessing."""


class SamplerNaNError(ValueError):
    """A model fit terminated because the sampler produced NaNs."""

    def __init__(self, message, *, stage=None):
        super().__init__(message)
        self.stage = stage


SESSION_KEY = "session_uuid"
TIMESTAMP_KEY = "timestamp"
START_TIME_KEY = "start_time"
SUBJECT_KEY = "subject"
TREATMENT_KEY = "session"
VEHICLE_LABEL = "veh"
SYLLABLE_KEY = "syllable"
CONSENSUS_KEY = "consensus_syllable"
SYLLABLE_MOVIE_GRID = (2, 3)
COORDINATE_TEMPLATE = "{part}_{axis}_mm"
CONFIDENCE_TEMPLATE = "{part}_confidence"
CONFIDENCE_THRESHOLD = 0.5
RECONSTRUCTION_CONFIDENCE_FACTOR = 0.8
ERROR_SLOPE = -0.5
ERROR_INTERCEPT = 0.25
ADDED_NOISE_LEVEL = 0.001
AR_NOISE_LEVEL = 0.3
DEFAULT_KAPPA = 500_000.0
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
DEFAULT_STRIDE = 3
DEFAULT_NUM_MODELS = 5
DEFAULT_INTERPOLATE_GAP_FRAMES = 5
DEFAULT_SKIP_START_SECONDS = 1
MIN_SEGMENT_FRAMES = 25
NAN_WARNING_THRESHOLD = 0.10
GAP_FACTOR = 2.5
AR_KAPPA_FACTOR = 10.0
APPLY_BATCH_SIZE = 64
SCAN_KAPPAS = tuple(np.geomspace(1_000, 1_000_000, num=10))
SCAN_AR_ITERS = 50
SCAN_FIT_ITERS = 100
SCAN_TRAIN_SECONDS = 0.0
TARGET_DURATION = 0.45


@contextmanager
def jax_precision(single_precision):
    if single_precision is None:  # Leave the current precision unchanged.
        yield
        return

    from jax import config

    previous = config.read("jax_enable_x64")
    config.update("jax_enable_x64", not single_precision)
    try:
        logger.info("Using JAX %s", "float32" if single_precision else "float64")
        yield
    finally:
        config.update("jax_enable_x64", previous)


def _create_run_directory(default_root, runs_dir, suffix=""):
    root = Path(runs_dir) if runs_dir is not None else default_root
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    project = root / f"{timestamp}-{uuid4()}{suffix}"
    project.mkdir(parents=True)
    logger.info("Saving Keypoint-MoSeq run artifacts to %s", project)
    return project


def _parquet_paths(source):
    """Accept a single input path or an ordered collection of paths."""
    paths = [Path(source)] if isinstance(source, (str, PathLike)) else list(map(Path, source))
    if not paths:
        raise ValueError("Provide at least one input Parquet file.")
    return paths


def _save_preprocessing(project, normalization, *, fps, stride, sources=(), session_key=SESSION_KEY,
                        timestamp_key=TIMESTAMP_KEY, **options):
    """Keep the recording recipe alongside the model, including fixed VEH scales."""
    recipe = {
        "coordinate_template": COORDINATE_TEMPLATE, "coordinate_scale": 1.0, "start_time_key": START_TIME_KEY,
        "gap_factor": GAP_FACTOR, "min_segment_frames": MIN_SEGMENT_FRAMES,
        "since": None, "skip_start_seconds": DEFAULT_SKIP_START_SECONDS,
        "interpolate_gap_frames": DEFAULT_INTERPOLATE_GAP_FRAMES,
        "size_normalize": normalization is not None,
        **options, "fps": fps, "stride": stride,
        "session_key": session_key, "timestamp_key": timestamp_key,
    }
    if stride > 1:
        recipe["anti_alias"] = True
    if sources:
        recipe["sources"] = [str(path.resolve()) for path in sources]
    if normalization is not None:
        recipe.update(normalization, size_normalize=True)
        pd.Series(normalization["size_factors"], name="scale_factor").rename_axis("subject").to_csv(
            project / "size_factors.csv",
        )
    if recipe.get("since") is not None:
        recipe["since"] = pd.Timestamp(recipe["since"]).isoformat()
    (project / "preprocessing.json").write_text(json.dumps(recipe, indent=2) + "\n")
    versions = {}
    for package in ("markolab-segment", "keypoint-moseq", "jax-moseq", "jax", "jaxlib", "numpy", "pandas", "pyarrow"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    (project / "versions.json").write_text(json.dumps(versions, indent=2) + "\n")


def _filter_segment(coordinates, segment_frames, sos):
    """Low-pass each landmark without crossing rejected observations or missing ticks."""
    from scipy.signal import sosfiltfilt

    filtered = coordinates.copy()
    consecutive = np.diff(segment_frames) == 1
    for track in filtered.transpose(1, 0, 2):
        valid = np.isfinite(track).all(axis=1)
        connected = consecutive & valid[:-1] & valid[1:]
        bounds = np.r_[0, np.flatnonzero(~connected) + 1, len(track)]
        for i in np.flatnonzero(np.diff(bounds) > 30):
            span = track[bounds[i]:bounds[i + 1]]
            span[:] = sosfiltfilt(sos, span.astype(np.float64, copy=False), axis=0, padtype="odd", padlen=30)
    return filtered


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
        raise ValueError(f"Each recording needs one nonmissing {key!r} value.")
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


def _infer_source_fps(recording_times, excluded_sessions, skip_start_seconds):
    """Estimate a shared clock from within-recording intervals in seconds."""
    rates = {}
    for session, timestamps in recording_times:
        if session in excluded_sessions:
            continue
        times = np.sort(timestamps.to_numpy(dtype=float))
        if skip_start_seconds and len(times):
            times = times[times.searchsorted(times[0] + skip_start_seconds):]
        if len(times) >= 2:
            rates[session] = 1 / np.median(np.diff(times))
    if not rates or not all(np.isfinite(rate) and rate > 0 for rate in rates.values()):
        raise ValueError("Cannot infer a finite FPS from the selected timestamps. "
                         "Check the timestamp units and provide at least two frames per recording after trimming.")
    slow, fast = min(rates, key=rates.get), max(rates, key=rates.get)
    if not np.isclose(rates[fast], rates[slow], rtol=.05, atol=0):
        raise ValueError(f"Recordings have inconsistent frame rates ({slow}: {rates[slow]:.4g} Hz, "
                         f"{fast}: {rates[fast]:.4g} Hz). Process different acquisition rates separately, "
                         "or supply --fps if the recordings share a known rate.")
    return float(np.median(list(rates.values())))


def _prepare_recordings(
    source, *, bodyparts=BODY_PARTS, include_tail=False, session_key=SESSION_KEY,
    timestamp_key=TIMESTAMP_KEY, start_time_key=START_TIME_KEY,
    coordinate_template=COORDINATE_TEMPLATE, coordinate_scale=1.0, since=None, fps=100, stride=DEFAULT_STRIDE,
    train_seconds=None, gap_factor=GAP_FACTOR, min_segment_frames=MIN_SEGMENT_FRAMES,
    interpolate_gap_frames=DEFAULT_INTERPOLATE_GAP_FRAMES, skip_start_seconds=DEFAULT_SKIP_START_SECONDS,
    size_normalize=False, subject_key=SUBJECT_KEY, treatment_key=TREATMENT_KEY,
    vehicle_label=VEHICLE_LABEL, size_factors=None, exclude_subjects=(),
    confidence_template=CONFIDENCE_TEMPLATE, confidence_threshold=CONFIDENCE_THRESHOLD,
    movie_include_tail=False, max_frames=0,
    selected_sessions=None, require_all_landmarks=True, clip_frame_counts=None, anti_alias=True,
):
    if fps is not None and (not np.isfinite(fps) or fps <= 0):
        raise ValueError("Provide a finite positive source frame rate.")
    if not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("Provide a positive integer stride.")
    if not isinstance(max_frames, (int, np.integer)) or max_frames < 0:
        raise ValueError("Frame limit must be a nonnegative integer.")
    if not np.isfinite(coordinate_scale) or coordinate_scale <= 0:
        raise ValueError("Coordinate scale must be finite and positive.")
    logger.info("Coordinate scale: %.6g model units per input unit", coordinate_scale)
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
    display_parts = list(dict.fromkeys((*parts, *TAIL_PARTS))) if movie_include_tail else parts
    if movie_include_tail:
        logger.debug("Movie landmarks: %s; model landmarks: %s", display_parts, parts)
    frame_keys = [session_key, timestamp_key]
    try:
        columns = [coordinate_template.format(part=part, axis=axis)
                   for part in display_parts for axis in "xyz"]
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
    confidence_parts = list(dict.fromkeys((*display_parts, *ANTERIOR, *POSTERIOR))) if (
        size_normalize and size_factors is None
    ) else display_parts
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
    filters = [(start_time_key, ">=", since)] if since is not None else []
    if selected_sessions is not None:
        filters.append((session_key, "in", list(selected_sessions)))
    logger.debug("Reading %d Parquet columns with filter %s", len(read_columns), filters)
    batches = []
    if max_frames:
        import pyarrow.dataset as ds
        from pyarrow.parquet import filters_to_expression

        logger.info("Limiting scan to the first %d matching input frames across files", max_frames)
        remaining_rows = max_frames
        selection = filters_to_expression(filters) if filters else None
    for path in _parquet_paths(source):
        logger.info("Reading recordings from %s", path)
        missing = sorted(set(required) - set(read_schema(path).names))
        if missing:
            hint = " Set --confidence-template to match the merged score columns." if (
                set(missing) & set(confidence_columns)
            ) else ""
            raise ValueError(f"{path}: Missing Parquet columns: {', '.join(missing)}.{hint}")
        if max_frames:
            table = ds.dataset(path, format="parquet").head(
                remaining_rows, columns=read_columns, filter=selection, batch_size=min(remaining_rows, 65_536),
                batch_readahead=0, fragment_scan_options=ds.ParquetFragmentScanOptions(pre_buffer=False),
            )
            batches.append(table.to_pandas())
        else:
            batches.append(pd.read_parquet(path, engine="pyarrow", columns=read_columns, filters=filters or None))
        logger.debug("Selected %d rows from %s", len(batches[-1]), path)
        if max_frames:
            remaining_rows -= len(batches[-1])
            if not remaining_rows:
                break
    frames = batches[0].reset_index(drop=True) if len(batches) == 1 else pd.concat(batches, ignore_index=True)
    del batches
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
    display_coordinates = {}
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
        if any(not np.isfinite(size_factors[mouse]) or size_factors[mouse] <= 0
               for mouse in subjects.values()):
            raise ValueError("Size factors must be finite and positive for every included mouse.")
        size_normalization = {
            "subject_key": subject_key, "treatment_key": treatment_key,
            "vehicle_label": vehicle_label, "size_factors": size_factors,
            "exclude_subjects": list(exclude_subjects),
        }
        logger.info("Using per-mouse size factors for %d mice (range %.4g–%.4g)",
                    len(set(subjects.values())), min(size_factors.values()), max(size_factors.values()))
    if fps is None:
        fps = _infer_source_fps(recordings[timestamp_key], excluded_sessions, skip_start_seconds)
        logger.info("Inferred source rate %.6g Hz from %s", fps, timestamp_key)
    sos = None
    if stride > 1 and anti_alias:
        from scipy.signal import butter

        # The new Nyquist frequency as a fraction of the native Nyquist.
        sos = butter(4, 1.0 / stride, btype="lowpass", output="sos")
    skipped_short = skipped_missing = 0
    skipped_warmup = 0
    bridged_gaps = 0
    remaining_frames = max_frames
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
        xyz = group[columns].to_numpy(dtype=np.float32, copy=True).reshape(-1, len(display_parts), 3)
        xyz[~np.isfinite(xyz).all(axis=-1)] = np.nan
        scores = None
        if confidence_columns:
            scores = group[confidence_columns[:len(parts)]].to_numpy(dtype=np.float32, copy=True)
            scores[~np.isfinite(xyz[:, :len(parts)]).all(axis=-1)] = 0
        if size_normalize:
            # Keep the frame centroid while scaling the landmark offsets.
            # Display-only landmarks must not change the normalization origin.
            center = np.nansum(xyz[:, :len(parts)], axis=1, keepdims=True)
            count = np.isfinite(xyz[:, :len(parts)]).sum(axis=1, keepdims=True)
            np.divide(center, count, out=center, where=count > 0)
            xyz -= center
            xyz *= size_factors[subjects[session]]
            xyz += center
        if coordinate_scale != 1:
            xyz *= coordinate_scale
        intervals = np.diff(times)
        if len(intervals) and not np.isclose(np.median(intervals) * fps, 1, rtol=.05):
            logger.warning("Recording %s has median frame interval %.6g s, inconsistent with --fps %.6g; "
                           "check the source frame rate before interpreting durations.",
                           session, np.median(intervals), fps)
        steps = np.maximum(1, np.rint(intervals * fps))
        if interpolate_gap_frames:
            split = steps > interpolate_gap_frames + 1
        else:
            split = intervals > gap_factor / fps
        # Even gaps tolerated by gap_factor must retain their missing time steps.
        steps = np.where(split, 1, steps).astype(np.intp)
        frame_numbers = np.r_[0, np.cumsum(steps)]
        bridged_gaps += np.count_nonzero(steps > 1)
        bounds = np.r_[0, np.flatnonzero(split) + 1, len(times)]
        span = times[-1] - times[0]
        clip_centers = times[0] + span * np.array([0.25, 0.75])

        for index, (start, stop) in enumerate(zip(bounds[:-1], bounds[1:])):
            if max_frames:
                # Interpolated gaps can add model frames beyond the Parquet row count.
                if remaining_frames < min_segment_frames:
                    break
                stop = min(stop, frame_numbers.searchsorted(frame_numbers[start] + remaining_frames * stride))
            segment = slice(start, stop)
            segment_frames = frame_numbers[segment]
            coordinates = xyz[segment]
            if sos is not None:
                coordinates = _filter_segment(coordinates, segment_frames, sos)
            sampled_times, display_pose, label_indices, sampled_scores = _sample_segment(
                times[segment], coordinates, stride, segment_frames,
                scores[segment] if scores is not None else None,
            )
            pose = display_pose[:, :len(parts)]
            if len(pose) < min_segment_frames:
                skipped_short += 1
                continue
            if require_all_landmarks and not np.isfinite(pose).all(axis=2).any(axis=0).all():
                skipped_missing += 1
                continue
            key = f"recording_{recording}_segment_{index}"
            if max_frames:
                remaining_frames -= len(pose)
            segments[key] = (pose, rows[segment], label_indices)
            if movie_include_tail:
                display_coordinates[key] = display_pose
            if sampled_scores is not None:
                confidences[key] = sampled_scores
            # The estimator counts several clip lengths on the same sampled segment.
            for seconds in (clip_frame_counts if clip_frame_counts is not None else (train_seconds,)):
                if not seconds or span <= 2 * seconds:
                    if clip_frame_counts is not None:
                        clip_frame_counts[seconds] += len(pose)
                    elif train_seconds is not None:
                        training[key] = pose
                    continue
                for half, center in enumerate(clip_centers):
                    selected = np.abs(sampled_times - center) < seconds / 2
                    clip = pose[selected]
                    if len(clip) >= min_segment_frames:
                        if require_all_landmarks and not np.isfinite(clip).all(axis=2).any(axis=0).all():
                            skipped_missing += 1
                            continue
                        if clip_frame_counts is not None:
                            clip_frame_counts[seconds] += len(clip)
                        else:
                            training[f"{key}_clip_{half}"] = clip
                            if sampled_scores is not None:
                                confidences[f"{key}_clip_{half}"] = sampled_scores[selected]

    if train_seconds is None:
        # format_data replaces dictionary entries when it imputes missing points.
        training = {key: pose for key, (pose, _, _) in segments.items()}
    if not training:
        raise NoUsableTrainingData("No usable training data. Check warm-up trim, frame rate, stride, and keypoint coverage.")
    logger.info(
        "Prepared %d segments at %.3g Hz and %s training frames across %d sequences",
        len(segments), fps / stride, f"{sum(map(len, training.values())):,}", len(training),
    )
    logger.debug("Skipped %d short segments and %d segments/clips missing an entire landmark",
                 skipped_short, skipped_missing)
    if skip_start_seconds:
        logger.info("Skipped %s rows in the first %.3g seconds of recordings",
                    f"{skipped_warmup:,}", skip_start_seconds)
    if bridged_gaps:
        logger.info("Preserved missing time steps across %s short gaps; missing observations have zero confidence",
                    f"{bridged_gaps:,}")
    return (frames[frame_keys].copy(), segments, training, parts, size_normalization,
            confidences, display_coordinates, fps)


def _read_recording_counts(source, fps, *, session_key=SESSION_KEY, timestamp_key=TIMESTAMP_KEY,
                           since=None, start_time_key=START_TIME_KEY, exclude_subjects=(),
                           subject_key=SUBJECT_KEY, size_normalize=False, **_):
    """Count rows per recording. Sample timestamps only to estimate the acquisition rate."""
    if exclude_subjects and not size_normalize:
        raise ValueError("--exclude-subject requires --size-normalize.")
    counts, samples = defaultdict(int), {}
    selected_rows = 0
    columns = [session_key, timestamp_key]
    if since is not None:
        columns.append(start_time_key)
    if exclude_subjects:
        columns.append(subject_key)

    def accumulate(key, count, times):
        counts[key] += count
        if fps is None and len(times):
            # Keep a bounded sample even when a recording spans several files.
            sample = np.concatenate((samples.get(key, ()), times))
            samples[key] = np.sort(sample)[:256]

    for path in _parquet_paths(source):
        with ParquetFile(path) as parquet:
            names = parquet.schema.names
            missing = set(columns) - set(names)
            if missing:
                raise ValueError(f"{path}: missing columns {sorted(missing)}")
            for index in range(parquet.num_row_groups):
                group = parquet.metadata.row_group(index)
                if not group.num_rows:
                    continue
                stats = group.column(names.index(session_key)).statistics
                if (len(columns) == 2 and stats and stats.has_min_max and stats.null_count == 0
                        and stats.min == stats.max):
                    # The merge CLI writes one recording per row group.
                    key = stats.min
                    times = ()
                    clock = group.column(names.index(timestamp_key)).statistics
                    previous = samples.get(key, ())
                    if fps is None and (len(previous) < 256 or not clock or not clock.has_min_max
                                        or clock.min < previous[-1]):
                        batch = next(parquet.iter_batches(batch_size=256, row_groups=[index],
                                                          columns=[timestamp_key], use_threads=False))
                        times = batch.column(0).to_numpy(zero_copy_only=False)
                    if not len(times) or (np.all(np.diff(times) > 0) and
                                          (not clock or not clock.has_min_max or times[0] == clock.min)):
                        accumulate(key, group.num_rows, times)
                        selected_rows += group.num_rows
                        continue
                # Mixed recordings, missing statistics or selection filters need a narrow scan.
                for batch in parquet.iter_batches(batch_size=4096, row_groups=[index],
                                                  columns=columns, use_threads=False):
                    rows = batch.to_pandas(use_threads=False)
                    if since is not None:
                        rows = rows.loc[rows[start_time_key] >= since]
                    selected_rows += len(rows)
                    if exclude_subjects:
                        rows = rows.loc[~rows[subject_key].astype(str).isin(exclude_subjects)]
                    for key, times in rows.groupby(session_key, sort=False, observed=True)[timestamp_key]:
                        accumulate(key, len(times), times.to_numpy())
    if not counts:
        raise ValueError("No rows match the recording selection.")
    if fps is None:
        fps = _infer_source_fps(((key, pd.Series(times)) for key, times in samples.items()), (), 0)
    return selected_rows, counts.values(), fps


def _coverage_windows(counts, fps, skip_start_seconds):
    """Find a common clip length per recording half for each pooled coverage target."""
    trimmed = np.maximum(0, np.asarray(list(counts)) - round((skip_start_seconds or 0) * fps))
    half_durations = np.sort(trimmed[trimmed > 0] / (2 * fps))
    if not len(half_durations):
        raise NoUsableTrainingData("No recording time remains after the estimated warm-up trim.")
    windows = []
    for percent in (25, 50, 75):
        budget = half_durations.sum() * percent / 100
        for index, duration in enumerate(half_durations):
            seconds = budget / (len(half_durations) - index)
            if seconds <= duration:
                windows.append((f"{percent}%", float(f"{seconds:.8g}")))
                break
            budget -= duration  # This short recording contributes its entire duration.
    return [*windows, ("100%", 0)]


def _estimate_frame_counts(counts, fps, stride, windows, *, skip_start_seconds=DEFAULT_SKIP_START_SECONDS,
                           min_segment_frames=MIN_SEGMENT_FRAMES, **_):
    fit_counts = dict.fromkeys(windows, 0)
    segment_lengths = []
    for count in counts:
        remaining = max(0, count - round((skip_start_seconds or 0) * fps))
        full_length = (remaining + stride - 1) // stride
        if full_length < min_segment_frames:
            continue
        segment_lengths.append(full_length)
        for seconds in fit_counts:
            if seconds and remaining - 1 > 2 * seconds * fps:
                per_clip = round(seconds * fps / stride)
                if per_clip >= min_segment_frames:
                    fit_counts[seconds] += 2 * per_clip
            else:
                fit_counts[seconds] += full_length
    return fit_counts, segment_lengths


def _exact_frame_counts(source, fps, stride, windows, options):
    fit_counts = dict.fromkeys(windows, 0)
    frame_keys, segments, _, _, _, _, _, fps = _prepare_recordings(
        source, fps=fps, stride=stride, clip_frame_counts=fit_counts, **options,
    )
    return len(frame_keys), fit_counts, [len(pose) for pose, _, _ in segments.values()], fps


def _reference_bytes_per_frame(reference):
    frames, gib = reference
    if frames <= 0 or not np.isfinite(gib) or gib <= 0:
        raise ValueError("Reference frames and peak GiB must be finite and positive.")
    return gib * 2**30 / frames


def estimate_fit_size(source, *, fps=None, stride=tuple(range(1, 6)), latent_dim=tuple(range(4, 11)),
                      train_seconds=None, reference_peak=None, reference_apply_peak=None, reference_latent_dim=6,
                      apply_batch_size=APPLY_BATCH_SIZE, exact=False, **recording_options):
    """Compare SLDS workloads across strides and latent dimensions."""
    if fps is not None and (not np.isfinite(fps) or fps <= 0):
        raise ValueError("Provide a finite positive source frame rate.")
    if apply_batch_size < 1 or reference_latent_dim < 1:
        raise ValueError("Application batch size and reference latent dimension must be positive.")
    strides = sorted({stride} if isinstance(stride, int) else set(stride))
    dims = sorted({latent_dim} if isinstance(latent_dim, int) else set(latent_dim))
    if not strides or not dims or min(*strides, *dims) < 1:
        raise ValueError("Provide positive strides and latent dimensions.")

    # Upstream FAQ: 0.5 decimal GB fixed plus 500 bytes/frame at D=4 with 100 states.
    fit_fixed, fit_rate, fit_dim = 0.5e9, 500., 4
    if reference_peak is not None:
        fit_fixed, fit_rate, fit_dim = 0., _reference_bytes_per_frame(reference_peak), reference_latent_dim
    apply_rate = _reference_bytes_per_frame(reference_apply_peak) if reference_apply_peak is not None else None
    source = _parquet_paths(source)
    source_rows = None
    if not exact or train_seconds is None:
        source_rows, counts, preview_fps = _read_recording_counts(source, fps, **recording_options)
    if train_seconds is None:
        skip_start = recording_options.get("skip_start_seconds", DEFAULT_SKIP_START_SECONDS)
        windows = _coverage_windows(counts, preview_fps, skip_start)
    else:
        if not np.isfinite(train_seconds) or train_seconds < 0:
            raise ValueError("Training seconds must be finite and nonnegative.")
        windows = [("100%" if train_seconds == 0 else "custom", train_seconds)]
    seconds_values = [seconds for _, seconds in windows]

    report = ["Projected peak VRAM (GiB) by latent dimension",
              "Stride  Model Hz   Stage           Peak set" + "".join(f"{'D' + str(d):>9}" for d in dims) +
              "   Total frames   Target   --train-seconds"]
    for step in strides:
        if exact:
            try:
                source_rows, fit_counts, lengths, fps = _exact_frame_counts(
                    source, fps, step, seconds_values, recording_options,
                )
            except NoUsableTrainingData:
                report.append(f"{step:>6}  No usable training frames at this stride.")
                continue
        else:
            fps = preview_fps
            fit_counts, lengths = _estimate_frame_counts(counts, fps, step, seconds_values, **recording_options)
        lengths.sort()
        largest_batch = max((sum(lengths[i:i + apply_batch_size]) for i in range(0, len(lengths), apply_batch_size)),
                            default=0)
        rows = [("Fit", fit_counts[sec], fit_counts[sec], fit_fixed, fit_rate, fit_dim, target, f"{sec:.8g}")
                for target, sec in windows]
        rows.append(("Apply batch", largest_batch, sum(lengths), 0., apply_rate, reference_latent_dim, "--", "--"))
        for stage, frames, total, fixed, rate, base_dim, target, seconds_text in rows:
            values = [f"{(fixed + rate * frames * d / base_dim) / 2**30:.3f}" if rate is not None and frames else "--"
                      for d in dims]
            report.append(f"{step:>6}  {fps / step:>8.3f}   {stage:<12} {frames:>10,}" +
                          "".join(f"{v:>9}" for v in values) +
                          f"   {total:>12,}   {target:>6}   {seconds_text:>15}")

    if source_rows is not None:
        report.insert(0, f"{source_rows:,} selected source rows.")
    if train_seconds is None:
        report.append("Targets are shares of pooled recording time after warm-up. Seconds apply to each half "
                      "of each recording; 0 uses all usable frames.")
    report.append(f"Peak set counts frames used together: all fit frames or the largest unpadded labeling batch "
                  f"(--apply-batch-size {apply_batch_size}).")
    report.append("Frame counts use full preprocessing." if exact else
                  "Frame counts are estimated before gap and keypoint checks.")
    report.append(f"Fit reference: {reference_peak[1]:g} GiB at {reference_peak[0]:,} frames, D={fit_dim}."
                  if reference_peak else "Fit reference: upstream 4-D, 100-state benchmark.")
    report.append(f"Apply reference: {reference_apply_peak[1]:g} GiB at {reference_apply_peak[0]:,} batch frames, "
                  f"D={reference_latent_dim}." if reference_apply_peak else
                  "Supply --reference-apply-peak BATCH_FRAMES GIB for inference GiB.")
    report.append("Planning assumption: the per-frame cost scales linearly with latent dimension. "
                  "Measured peaks are scaled proportionally to frames. Padding, precision and sampler affect peaks.")
    return "\n".join(report)


def _log_gpu_peak(data, frames, stage, reference_flag=None, *, report_path=None, latent_dim=None,
                  parallel=None, double_precision_ar=False):
    """Report JAX's process-wide high-water mark on backends that expose it."""
    for device in getattr(data.get("Y"), "devices", lambda: ())():
        if device.platform == "gpu":
            try:
                peak = (device.memory_stats() or {}).get("peak_bytes_in_use")
            except (NotImplementedError, RuntimeError) as exc:
                logger.warning("GPU memory statistics unavailable on %s: %s", device, exc)
                continue
            if peak:
                peak_gib = peak / 2**30
                logger.info("Process peak JAX allocation on %s through %s: %.3f GiB", device, stage, peak_gib)
                if reference_flag:
                    dimension = f" --reference-latent-dim {latent_dim}" if latent_dim is not None else ""
                    logger.info("For a comparable run use %s %d %.3f%s", reference_flag, frames, peak_gib, dimension)
                if report_path is not None:
                    # Keypoint-MoSeq defaults to parallel message passing on GPU.
                    row = dict(stage=stage, training_frames=frames, latent_dim=latent_dim,
                               jax_precision=data["Y"].dtype.name,
                               ar_precision="float64" if double_precision_ar else data["Y"].dtype.name,
                               parallel_message_passing=parallel is not False,
                               device=str(device), process_peak_gib=f"{peak_gib:.3f}")
                    with report_path.open("a", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=row.keys())
                        if stream.tell() == 0:
                            writer.writeheader()
                        writer.writerow(row)


def _save_pca_scree(pca, project):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    variance = 100 * np.asarray(pca.explained_variance_ratio_, dtype=float)
    cumulative = 100 * np.cumsum(pca.explained_variance_ratio_, dtype=float)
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
            index = np.searchsorted(cumulative, target)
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


def _noise_schedule(added=None, pca=None, ar=None, slds=None):
    """An explicit legacy level sets all stages unless individually overridden."""
    base = ADDED_NOISE_LEVEL if added is None else added
    ar_default = AR_NOISE_LEVEL if added is None else added
    levels = {
        "pca_noise_level": base if pca is None else pca,
        "ar_noise_level": ar_default if ar is None else ar,
        "slds_noise_level": base if slds is None else slds,
    }
    if any(not np.isfinite(v) or v < 0 for v in (base, *levels.values())):
        raise ValueError("Added noise levels must be finite and nonnegative.")
    return {key: float(value) for key, value in levels.items()}


def _require_latent_dim(latent_dim):
    if isinstance(latent_dim, bool) or not isinstance(latent_dim, (int, np.integer)) or latent_dim < 1:
        raise ValueError("Choose a positive integer --latent-dim after inspecting the PCA scree plot.")


def _format_training(kpms, training, confidences, config):
    # KPMS may replace entries during interpolation. Always start from the same raw tracks.
    scores = {key: confidences[key] for key in training} if confidences else None
    return kpms.format_data(dict(training), confidences=scores, **config)


def _prepare_fit(kpms, project, training, *args, confidences, noise, **options):
    """Share one PCA, one SLDS dataset and one initial pose array across seeds/kappas."""
    pca_level, initial, full = noise["pca_noise_level"], noise["ar_noise_level"], noise["slds_noise_level"]
    logger.info("Uniform noise half-widths in scaled units: PCA %g, AR init %g, SLDS/apply %g",
                pca_level, initial, full)
    config, data, metadata, pca = _prepare_model(
        kpms, project, training, *args, confidences=confidences, added_noise_level=pca_level, **options,
    )
    if full != pca_level:
        kpms.update_config(project, added_noise_level=full)
        config = kpms.load_config(project)
    if config["added_noise_level"] != full:
        raise ValueError("Saved observation noise does not match the requested SLDS noise.")

    def formatted(level):
        other, windows = _format_training(kpms, training, confidences, dict(config, added_noise_level=level))
        if (any(not np.array_equal(a, b) for a, b in zip(metadata, windows, strict=True))
                or any(not np.array_equal(data[k], other[k]) for k in ("mask", "conf"))
                or data["Y"].shape != other["Y"].shape or data["Y"].dtype != other["Y"].dtype):
            raise ValueError("Noise stages must share windows, masks, confidences and coordinate layout.")
        return other

    # Keep only the alternative Y on the host between fits. Never jitter already jittered data.
    ar_y = None
    if initial != full:
        init_data = data if initial == pca_level else formatted(initial)
        ar_y = np.asarray(init_data["Y"])
        del init_data
    observations = data if full == pca_level else formatted(full)
    (project / "noise_schedule.json").write_text(json.dumps(noise, indent=2, allow_nan=False) + "\n")
    return config, observations, metadata, pca, ar_y


def _prepare_model(kpms, project, training, parts, anterior, posterior, fps, latent_dim,
                   skeleton_edges=(), *, nan_warning_threshold=NAN_WARNING_THRESHOLD,
                   confidences=None, confidence_template=CONFIDENCE_TEMPLATE,
                   confidence_threshold=CONFIDENCE_THRESHOLD,
                   error_slope=ERROR_SLOPE, error_intercept=ERROR_INTERCEPT,
                   added_noise_level=ADDED_NOISE_LEVEL):
    if not np.isfinite([error_slope, error_intercept]).all():
        raise ValueError("Error regression slope and intercept must be finite.")
    if not np.isfinite(added_noise_level) or added_noise_level < 0:
        raise ValueError("Added noise level must be finite and nonnegative.")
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
        skeleton=skeleton, nlags=3,
        confidence_template=confidence_template, confidence_threshold=confidence_threshold,
        conf_threshold=confidence_threshold,
        error_estimator={"slope": error_slope, "intercept": error_intercept},
        added_noise_level=added_noise_level,
        **({"latent_dim": latent_dim} if latent_dim is not None else {}),
    )
    config = kpms.load_config(project)
    logger.info("Confidence-to-error regression: slope %.6g, intercept %.6g",
                error_slope, error_intercept)
    logger.info("Coordinate noise half-width: %.6g coordinate units", config["added_noise_level"])
    _warn_missing_keypoints(training, parts, nan_warning_threshold)
    data, metadata = _format_training(kpms, training, confidences, config)
    filter_size = max(1, round(fps))
    sigmasq_loc = float(kpms.estimate_sigmasq_loc(
        data["Y"], data["mask"], filter_size=filter_size,
    ))
    if not np.isfinite(sigmasq_loc) or sigmasq_loc <= 0:
        raise ValueError("Centroid movement variance could not be estimated as a finite positive value. "
                         "Check the training coordinates and recording coverage.")
    # KPMS windows can overlap. Use every unpadded entry in the actual PCA matrix.
    pca_frames = int(np.count_nonzero(data["mask"]))
    kpms.update_config(project, sigmasq_loc=sigmasq_loc, PCA_fitting_num_frames=pca_frames)
    config = kpms.load_config(project)
    logger.info("Estimated sigmasq_loc %.6g using a %d-frame centroid filter at %.3g Hz",
                sigmasq_loc, filter_size, fps)
    logger.info("Fitting pose PCA with %d unpadded entries", pca_frames)
    pca = kpms.fit_pca(**data, **config)
    if latent_dim is not None and latent_dim > pca.components_.shape[0]:
        raise ValueError(f"Requested {latent_dim} latent dimensions, but PCA has only "
                         f"{pca.components_.shape[0]} components.")
    kpms.save_pca(pca, project)
    _save_pca_scree(pca, project)
    kpms.plot_pcs(
        pca, project_dir=project, use_bodyparts=parts, skeleton=config["skeleton"],
        plot_n_pcs=min(max(10, latent_dim or 0), pca.components_.shape[0]), ncols=3, interactive=False,
    )
    return config, data, metadata, pca


def check_pca(
    source, *, fps=None, stride=DEFAULT_STRIDE, anterior=ANTERIOR, posterior=POSTERIOR,
    latent_dim=None, runs_dir=None, train_seconds=0, skeleton_edges=(),
    nan_warning_threshold=NAN_WARNING_THRESHOLD,
    error_slope=ERROR_SLOPE, error_intercept=ERROR_INTERCEPT,
    added_noise_level=None, pca_noise_level=None,
    **recording_options,
):
    """Save PCA diagnostics for the selected recordings across one or more Parquet files."""
    sources = _parquet_paths(source)
    noise = _noise_schedule(added_noise_level, pca_noise_level)
    frame_keys, segments, training, parts, normalization, confidences, _, fps = _prepare_recordings(
        sources, fps=fps, stride=stride, train_seconds=train_seconds, **recording_options,
    )
    del frame_keys, segments
    import keypoint_moseq as kpms

    project = _create_run_directory(sources[0].parent, runs_dir, suffix="_pca")
    _save_preprocessing(project, normalization, fps=fps, stride=stride, sources=sources,
                        train_seconds=train_seconds, **recording_options)
    _prepare_model(kpms, project, training, parts, anterior, posterior, fps / stride,
                   latent_dim, skeleton_edges, nan_warning_threshold=nan_warning_threshold,
                   confidences=confidences,
                   confidence_template=recording_options.get("confidence_template", CONFIDENCE_TEMPLATE),
                   confidence_threshold=recording_options.get("confidence_threshold", CONFIDENCE_THRESHOLD),
                   error_slope=error_slope, error_intercept=error_intercept,
                   added_noise_level=noise["pca_noise_level"])
    logger.info("Choose --latent-dim for scans and new fits using %s", project / "pca_scree.pdf")
    return project


def estimate_noise_prior(
    coordinates, confidences, timestamps, *, bodyparts=None, fps=100,
    confidence_threshold=CONFIDENCE_THRESHOLD, confidence_bin_width=0.05,
    min_bin_samples=200, max_bin_samples=20_000, timing_tolerance=0.1,
    conf_pseudocount=1e-3, seed=0,
):
    """Estimate kp-moseq's error slope/intercept from original-rate trajectories.

    Inputs are recording-keyed dictionaries of (T,K,D) coordinates, (T,K)
    confidences, and (T,) timestamps. Use observed coordinates, before imputation
    or injected noise. Smoothing and true acceleration can bias this jitter proxy;
    it does not measure static registration error.

    Under locally linear motion and independent Gaussian errors, normalized
    residuals from interpolation between adjacent frames estimate per-axis noise.
    For equal intervals this is equivalent to second differences divided by sqrt(6).
    Estimate scale using MAD within landmark/confidence bins. A shared slope is fitted
    after removing landmark intercepts; the returned intercept averages those
    landmark intercepts, giving each landmark equal weight. The regression is
    unconstrained and is not automatically applied to a model.

    Returns an estimates dictionary and a DataFrame of per-bin diagnostics.
    """
    if not coordinates or set(coordinates) != set(confidences) or set(coordinates) != set(timestamps):
        raise ValueError("Coordinates, confidences, and timestamps need the same nonempty recording keys.")
    values = [fps, confidence_threshold, confidence_bin_width, timing_tolerance, conf_pseudocount]
    if (not np.isfinite(values).all() or fps <= 0 or confidence_threshold < 0
            or confidence_bin_width <= 0 or not 0 < timing_tolerance < 1 or conf_pseudocount < 0):
        raise ValueError("Provide finite positive frame rate and bin width, nonnegative confidence cutoff "
                         "and pseudocount, and timing tolerance between 0 and 1.")
    if min_bin_samples < 3 or max_bin_samples < min_bin_samples:
        raise ValueError("Require at least three samples per bin and a sample cap at least that large.")
    shape = np.asarray(next(iter(coordinates.values()))).shape
    if len(shape) != 3 or shape[-1] not in (2, 3):
        raise ValueError("Coordinate arrays must have shape (frames, landmarks, 2 or 3).")
    bodyparts = list(bodyparts) if bodyparts is not None else [f"keypoint_{i}" for i in range(shape[1])]
    if len(bodyparts) != shape[1] or len(set(bodyparts)) != len(bodyparts):
        raise ValueError("Bodypart names must be unique and match the coordinate arrays.")

    rng = np.random.default_rng(seed)
    samples, counts = {}, defaultdict(int)
    for key in coordinates:
        xyz = np.asarray(coordinates[key], dtype=float)
        scores = np.asarray(confidences[key], dtype=float)
        times = np.asarray(timestamps[key], dtype=float)
        if (xyz.ndim != 3 or xyz.shape[1:] != shape[1:]
                or scores.shape != xyz.shape[:2] or times.shape != (len(xyz),)):
            raise ValueError(f"Coordinate, confidence, and timestamp shapes disagree for {key}.")
        dt = np.diff(times)
        if not np.isfinite(times).all() or (dt <= 0).any():
            raise ValueError(f"Timestamps must be finite and strictly increasing for {key}.")
        if (scores[np.isfinite(scores)] < 0).any():
            raise ValueError(f"Confidences must be nonnegative for {key}.")
        if len(xyz) < 3:
            continue
        regular = np.abs(dt * fps - 1) <= timing_tolerance
        valid = np.isfinite(xyz).all(axis=-1) & np.isfinite(scores) & (scores >= confidence_threshold)
        bins = np.floor(np.where(np.isfinite(scores), scores, 0) / confidence_bin_width).astype(int)
        usable = (valid[:-2] & valid[1:-1] & valid[2:]
                  & (bins[:-2] == bins[1:-1]) & (bins[1:-1] == bins[2:])
                  & (regular[:-1] & regular[1:])[:, None])
        # Respect small timing irregularities, so constant velocity cancels exactly.
        previous_weight = dt[1:] / (dt[:-1] + dt[1:])
        next_weight = 1 - previous_weight
        prediction = (xyz[:-2] * previous_weight[:, None, None]
                      + xyz[2:] * next_weight[:, None, None])
        residual = (xyz[1:-1] - prediction) / np.sqrt(
            1 + previous_weight**2 + next_weight**2
        )[:, None, None]
        for part, name in enumerate(bodyparts):
            for bin_id in np.unique(bins[1:-1, part][usable[:, part]]):
                selected = usable[:, part] & (bins[1:-1, part] == bin_id)
                batch = np.column_stack([residual[selected, part], scores[1:-1, part][selected]])
                group = name, int(bin_id)
                counts[group] += len(batch)
                priorities = rng.random(len(batch))
                if group in samples:
                    previous, previous_priorities = samples[group]
                    batch = np.concatenate([previous, batch])
                    priorities = np.r_[previous_priorities, priorities]
                if len(batch) > max_bin_samples:
                    # Uniform reservoir across recordings, with bounded memory per bin.
                    keep = np.argpartition(priorities, max_bin_samples - 1)[:max_bin_samples]
                    batch, priorities = batch[keep], priorities[keep]
                samples[group] = batch, priorities

    rows = []
    for (part, bin_id), (sample, _) in sorted(samples.items()):
        errors = sample[:, :-1]
        sigma_axes = np.median(np.abs(errors - np.median(errors, axis=0)), axis=0) / 0.6744897501960817
        sigma = float(np.sqrt(np.mean(sigma_axes**2)))
        rows.append({
            "landmark": part, "confidence_low": bin_id * confidence_bin_width,
            "confidence_high": (bin_id + 1) * confidence_bin_width,
            "confidence": float(np.median(sample[:, -1])),
            "triplets": counts[part, bin_id], "sampled_triplets": len(sample),
            "sigma": sigma, **dict(zip(("sigma_x", "sigma_y", "sigma_z"), sigma_axes)),
            "used_for_fit": counts[part, bin_id] >= min_bin_samples and sigma > 0,
        })
    bins = pd.DataFrame(rows)
    if bins.empty or not bins["used_for_fit"].any():
        raise ValueError("Not enough positive jitter estimates. Check frame timing, confidence coverage, "
                         "bin width, and minimum bin samples.")
    fit = bins.loc[bins["used_for_fit"]].copy()
    fit["x"] = np.log10(fit["confidence"] + conf_pseudocount + 1e-6)
    fit["y"] = np.log10(fit["sigma"])
    groups = fit.groupby("landmark")
    dx, dy = fit["x"] - groups["x"].transform("mean"), fit["y"] - groups["y"].transform("mean")
    weights = 1 / groups["x"].transform("size")
    denominator = float(np.sum(weights * dx**2))
    if denominator <= 1e-12:
        raise ValueError("Estimating slope needs confidence variation within a landmark; "
                         "at least two populated confidence bins are required.")
    slope = float(np.sum(weights * dx * dy) / denominator)
    landmark_intercepts = (fit["y"] - slope * fit["x"]).groupby(fit["landmark"]).mean()
    intercept = float(landmark_intercepts.mean())
    total = float(np.sum(weights * dy**2))
    r_squared = 1 - float(np.sum(weights * (dy - slope * dx)**2)) / total if total > 0 else None
    estimates = {
        "slope": slope, "intercept": intercept, "within_landmark_r_squared": r_squared,
        "landmark_intercepts": landmark_intercepts.to_dict(), "sequences": len(coordinates),
        "landmarks_fitted": len(landmark_intercepts), "bins_fitted": len(fit),
        "triplets_fitted": int(fit["triplets"].sum()), "fps": fps,
        "confidence_min": float(fit["confidence"].min()), "confidence_max": float(fit["confidence"].max()),
        "confidence_threshold": confidence_threshold, "confidence_bin_width": confidence_bin_width,
        "min_bin_samples": min_bin_samples, "max_bin_samples": max_bin_samples,
        "timing_tolerance": timing_tolerance, "conf_pseudocount": conf_pseudocount, "seed": seed,
        "method": "MAD of noise-normalized, time-weighted three-frame interpolation residuals; "
                  "shared slope with landmark intercepts and equal landmark weights.",
        "assumptions": "Locally linear motion and independent Gaussian measurement errors. "
                       "Smoothing and real acceleration bias temporal jitter; static registration bias is unmeasured.",
    }
    if slope > 0:
        logger.warning("Estimated slope %.3g is positive: confidence does not predict decreasing jitter. "
                       "Inspect the diagnostics before using these parameters.", slope)
    return estimates, bins


def calibrate_noise(
    source, *, fps=100, runs_dir=None, confidence_bin_width=0.05, min_bin_samples=200,
    max_bin_samples=20_000, timing_tolerance=0.1, seed=0, **recording_options,
):
    """Save original-rate VEH jitter calibration without fitting or modifying a model."""
    source = Path(source)
    session_key = recording_options.get("session_key", SESSION_KEY)
    treatment_key = recording_options.get("treatment_key", TREATMENT_KEY)
    since = recording_options.get("since")
    filters = [(recording_options.get("start_time_key", START_TIME_KEY), ">=", since)] if since else None
    metadata = pd.read_parquet(source, columns=[session_key, treatment_key], filters=filters)
    treatments = _recording_values(metadata.groupby(session_key, sort=False), treatment_key)
    vehicle = recording_options.get("vehicle_label", VEHICLE_LABEL).strip().casefold()
    selected = [key for key, treatment in treatments.items() if treatment.strip().casefold() == vehicle]
    if not selected:
        raise ValueError("No vehicle recordings match the calibration selection.")
    logger.info("Calibrating temporal jitter on %d VEH recordings at the original %.3g Hz", len(selected), fps)
    sidecar, segments, _, parts, normalization, confidences, *_ = _prepare_recordings(
        source, fps=fps, stride=1, train_seconds=None, interpolate_gap_frames=0,
        gap_factor=1 + timing_tolerance, min_segment_frames=3, selected_sessions=selected,
        require_all_landmarks=False, **recording_options,
    )
    if not confidences:
        raise ValueError("Noise calibration requires measured confidence columns.")
    timestamp_key = recording_options.get("timestamp_key", TIMESTAMP_KEY)
    estimates, bins = estimate_noise_prior(
        {key: pose for key, (pose, _, _) in segments.items()}, confidences,
        {key: sidecar[timestamp_key].iloc[rows].to_numpy() for key, (_, rows, _) in segments.items()},
        bodyparts=parts, fps=fps,
        confidence_threshold=recording_options.get("confidence_threshold", CONFIDENCE_THRESHOLD),
        confidence_bin_width=confidence_bin_width, min_bin_samples=min_bin_samples,
        max_bin_samples=max_bin_samples, timing_tolerance=timing_tolerance, seed=seed,
    )
    estimates.update(source=str(source.resolve()), size_normalization=normalization, vehicle_label=vehicle,
                     recordings_selected=len(selected),
                     since=pd.Timestamp(since).isoformat() if since is not None else None,
                     coordinate_template=recording_options.get("coordinate_template", COORDINATE_TEMPLATE),
                     coordinate_scale=recording_options.get("coordinate_scale", 1.0),
                     confidence_template=recording_options.get("confidence_template", CONFIDENCE_TEMPLATE),
                     skip_start_seconds=recording_options.get("skip_start_seconds", DEFAULT_SKIP_START_SECONDS) or 0)
    project = _create_run_directory(source.parent / "_kpms", runs_dir)
    bins.to_csv(project / "jitter_by_confidence.csv", index=False)
    (project / "noise_calibration.json").write_text(json.dumps(estimates, indent=2) + "\n")
    _plot_noise_calibration(bins, estimates, project)
    logger.info("Estimated --error-slope %.6g --error-intercept %.6g (within-landmark R² %s)",
                estimates["slope"], estimates["intercept"], estimates["within_landmark_r_squared"])
    return project


def _plot_noise_calibration(bins, estimates, project):
    import matplotlib.pyplot as plt

    names = list(bins["landmark"].unique())
    fig, axes = plt.subplots(int(np.ceil(len(names) / 3)), 3, figsize=(12, 3 * np.ceil(len(names) / 3)),
                             squeeze=False, sharex=True, sharey=True)
    try:
        for name, ax in zip(names, axes.flat):
            rows = bins[bins["landmark"] == name]
            used = rows["used_for_fit"]
            ax.scatter(rows.loc[used, "confidence"], rows.loc[used, "sigma"], s=16, label="Jitter estimate")
            ax.scatter(rows.loc[~used, "confidence"], rows.loc[~used, "sigma"], s=16, color="0.7")
            x = np.linspace(estimates["confidence_min"], estimates["confidence_max"], 100)
            log_x = np.log10(x + estimates["conf_pseudocount"] + 1e-6)
            ax.plot(x, 10**(estimates["slope"] * log_x + estimates["intercept"]), label="Shared prior")
            if name in estimates["landmark_intercepts"]:
                ax.plot(x, 10**(estimates["slope"] * log_x + estimates["landmark_intercepts"][name]),
                        linestyle="--", color="0.5", label="Landmark intercept")
            ax.set(title=name, xlabel="Confidence", ylabel="Per-axis jitter (coordinate units)", yscale="log")
        for ax in axes.flat[len(names):]:
            ax.set_visible(False)
        axes.flat[0].legend(fontsize=8)
        fig.suptitle("Temporal jitter proxy: original frame rate, VEH, no imputation or injected noise\n"
                     f"Shared slope {estimates['slope']:.3g}, intercept {estimates['intercept']:.3g}")
        fig.tight_layout(rect=(0, 0, 1, .96))
        fig.savefig(project / "noise_calibration.pdf")
        fig.savefig(project / "noise_calibration.png", dpi=150)
    finally:
        plt.close(fig)


@contextmanager
def _report_sampler_nans(stage, kappa=None):
    warning_prefix = "Early termination of fitting: NaNs encountered"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=rf"\s*{warning_prefix}\b", category=UserWarning)
        try:
            yield
        except UserWarning as exc:
            if not str(exc).lstrip().startswith(warning_prefix):
                raise
            description = stage if kappa is None else f"{stage} (kappa {kappa:.6g})"
            logger.warning("%s: %s", description, str(exc).strip())
            raise SamplerNaNError(f"{description} stopped because the sampler encountered NaNs.", stage=stage) from exc


def _scan_counts(project, kappa, stage, stage_kappa, iteration, model, data):
    from .diversity import _occupancy

    states = np.asarray(model["states"]["z"])
    # z starts after the AR history, and each batch row can have trailing padding.
    valid = np.asarray(data["mask"])[:, -states.shape[1]:] > 0
    stats = _occupancy(np.bincount(states[valid]))
    counts = dict(syllables_used=stats["occupied"], common_syllables=stats["common"],
                  effective_syllables=stats["effective"], top5_fraction=stats["top5_fraction"])
    log = logger.warning if stats["top5_fraction"] >= .9 else logger.info
    log("Candidate %.6g, %s kappa %.6g at iteration %d: %d syllables used, %d common (>=0.5%%), "
        "%.2f effective, top five cover %.2f%% of frames",
        kappa, stage, stage_kappa, iteration, stats["occupied"], stats["common"], stats["effective"],
        100 * stats["top5_fraction"])
    # Keep completed stages even if the next fit fails or the job times out.
    row = dict(kappa=kappa, stage=stage, stage_kappa=stage_kappa, iteration=iteration,
               frames=stats["frames"], **counts)
    with (project / "syllable_counts.csv").open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    return counts


def _fit_model(
    kpms, project, config, data, metadata, pca, *, kappa, ar_kappa_factor,
    ar_iters, fit_iters, parallel, verbose, ar_only=False, model_name=None, save_every=-1,
    seed=0, double_precision_ar=False, scan_stats=None, ar_y=None, ar_noise_level=None,
):
    ar_kappa = kappa if ar_only else kappa * ar_kappa_factor
    if not all(np.isfinite(value) and value > 0 for value in (kappa, ar_kappa)):
        raise ValueError("AR and full-model kappa must be finite and positive.")
    options = {
        "parallel_message_passing": parallel,
        "save_every_n_iters": save_every,
        "generate_progress_plots": False,
        "verbose": verbose,
    }
    with jax_precision(single_precision=False if double_precision_ar else None):
        # load_config builds the heading index arrays in the current JAX precision.
        ar_config = kpms.load_config(project) if double_precision_ar else config
        # Only init_model sees the AR perturbation. The AR likelihood uses the
        # initialized latent states and mask. Store the SLDS observations in both checkpoints.
        initial, init_config = data, ar_config
        if ar_y is not None:
            import jax

            initial = dict(data, Y=jax.device_put(ar_y))
            init_config = dict(ar_config, added_noise_level=ar_noise_level)
        model = kpms.init_model(initial, metadata=metadata, pca=pca, seed=seed, **init_config)
        del initial
        model = kpms.update_hypparams(model, kappa=ar_kappa)
        logger.info("Starting AR fit through iteration %d (kappa %.6g)", ar_iters, ar_kappa)
        with _report_sampler_nans("AR fit", ar_kappa):
            model, name = kpms.fit_model(
                model, data, metadata, project, model_name=model_name, ar_only=True,
                num_iters=ar_iters, **(ar_config | options),
            )
        del model
    # Keypoint-MoSeq loads the checkpoint in the restored session precision.
    model, _, _, iteration = kpms.load_checkpoint(project, name)
    if iteration != ar_iters:
        raise ValueError(f"AR fit stopped at iteration {iteration} of {ar_iters}.")
    if scan_stats is not None:
        counts = _scan_counts(project, kappa, "AR", ar_kappa, iteration, model, data)
        scan_stats.update({f"ar_{key}": value for key, value in counts.items()})
        if ar_only:
            scan_stats.update(counts)
    if ar_only:
        return model

    model = kpms.update_hypparams(model, kappa=kappa)
    last_iter = ar_iters + fit_iters
    logger.info("Starting full-model fit through iteration %d (kappa %.6g)", last_iter, kappa)
    with _report_sampler_nans("Full-model fit", kappa):
        kpms.fit_model(
            model, data, metadata, project, model_name=name, start_iter=ar_iters,
            num_iters=last_iter, **(config | options),
        )
    model, _, _, iteration = kpms.load_checkpoint(project, name)
    if iteration != last_iter:
        raise ValueError(f"Full fit stopped at iteration {iteration} of {last_iter}.")
    logger.info("Full-model checkpoint verified at iteration %d", iteration)
    if scan_stats is not None:
        scan_stats.update(_scan_counts(project, kappa, "SLDS", kappa, iteration, model, data))
    return model


def _fit_models(kpms, project, config, data, metadata, pca, *, training_frames,
                num_models=DEFAULT_NUM_MODELS, seed=0, **options):
    """Fit seeds on identical data/PCA, then select one completed model by EML."""
    if num_models < 1 or not 0 <= seed <= seed + num_models - 1 < 2**32:
        raise ValueError("Provide a positive model count and seeds between 0 and 2**32 - 1.")
    report = dict(report_path=project / "gpu_memory.csv", latent_dim=config["ar_hypparams"]["latent_dim"],
                  parallel=options.get("parallel"), double_precision_ar=options.get("double_precision_ar", False))
    if num_models == 1:
        model = _fit_model(kpms, project, config, data, metadata, pca,
                           model_name="model", seed=seed, **options)
        _log_gpu_peak(data, training_frames, "fitting", "--reference-peak", **report)
        return model, "model", seed

    records = []
    summary_path = project / "ensemble_models.csv"
    for current_seed in range(seed, seed + num_models):
        name = f"model-{current_seed}"
        row = {"model_name": name, "seed": current_seed, "status": "complete", "error": ""}
        logger.info("Fitting ensemble model %d/%d: %s (seed %d)",
                    len(records) + 1, num_models, name, current_seed)
        try:
            fitted = _fit_model(kpms, project, config, data, metadata, pca,
                                model_name=name, seed=current_seed, **options)
            del fitted  # Keep the checkpoints, rather than every model's arrays in memory.
        except SamplerNaNError as exc:
            row.update(status="failed", error=str(exc))
            logger.warning("Excluding failed ensemble model %s from EML: %s", name, exc)
        else:
            _log_gpu_peak(data, training_frames, name, **report)
        records.append(row)
        pd.DataFrame(records).to_csv(summary_path, index=False)
    completed = [row for row in records if row["status"] == "complete"]
    if len(completed) < 2:
        raise ValueError(f"Only {len(completed)} ensemble fits completed; EML needs at least two. "
                         f"See {summary_path} for failures.")
    names = [row["model_name"] for row in completed]
    logger.info("Calculating EML scores for %d completed models", len(names))
    scores, standard_errors = kpms.expected_marginal_likelihoods(project_dir=project, model_names=names)
    scores, standard_errors = np.asarray(scores, dtype=float), np.asarray(standard_errors, dtype=float)
    if scores.shape != (len(names),) or standard_errors.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("EML did not return a finite score for each completed model.")
    if not np.isfinite(standard_errors).all() or (standard_errors < 0).any():
        logger.warning("Some EML standard errors are unavailable; selection uses the finite EML scores.")
        standard_errors = np.where(np.isfinite(standard_errors) & (standard_errors >= 0), standard_errors, np.nan)
    best = int(np.argmax(scores))
    for i, row in enumerate(completed):
        row.update(eml_score=scores[i], eml_standard_error=standard_errors[i], selected=i == best)
    summary = pd.DataFrame(records)
    summary["selected"] = summary["selected"].fillna(False).astype(bool)
    summary.sort_values("eml_score", ascending=False, na_position="last").to_csv(summary_path, index=False)
    _plot_eml_scores(summary, project)
    selected = completed[best]
    model, _, _, _ = kpms.load_checkpoint(project, selected["model_name"])
    _log_gpu_peak(data, training_frames, "model selection", "--reference-peak", **report)
    logger.info("Selected %s (seed %d), EML %.6g; labeling all frames with this model",
                selected["model_name"], selected["seed"], scores[best])
    return model, selected["model_name"], selected["seed"]


def _plot_eml_scores(summary, project):
    import matplotlib.pyplot as plt

    rows = summary[summary["status"] == "complete"]
    fig, ax = plt.subplots(figsize=(max(6, len(rows) * .6), 4))
    try:
        x = np.arange(len(rows))
        ax.scatter(x, rows["eml_score"], c=np.where(rows["selected"], "tab:blue", "0.7"), zorder=3)
        valid = rows["eml_standard_error"].notna().to_numpy()
        ax.errorbar(x[valid], rows["eml_score"].to_numpy()[valid],
                    yerr=rows["eml_standard_error"].to_numpy()[valid], fmt="none", color="black", capsize=3)
        ax.set(xticks=x, xticklabels=rows["model_name"], ylabel="EML score",
               title="EML model selection (higher is better; selected model in blue)")
        ax.tick_params(axis="x", labelrotation=45)
        fig.tight_layout()
        fig.savefig(project / "eml_scores.png", dpi=150)
        fig.savefig(project / "eml_scores.pdf")
    finally:
        plt.close(fig)


def _save_fit_metrics(kpms, project, model, data, iteration, fps, metrics, *, model_name="model"):
    from jax_moseq.utils import get_durations

    states = np.asarray(model["states"]["z"])
    mask = np.asarray(data["mask"], dtype=bool)
    state_mask = mask[:, -states.shape[1]:]
    durations = np.concatenate([get_durations(row[valid]) for row, valid in zip(states, state_mask)
                                if valid.any()])
    metrics.update(
        final_iteration=iteration,
        jax_precision=model["params"]["pi"].dtype.name,
        syllables_used=int(np.unique(states[mask[:, -states.shape[1]:]]).size),
        median_syllable_duration_seconds=float(np.median(durations) / fps),
    )
    (project / "fit_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    kpms.plot_progress(
        model, data, project / model_name / "checkpoint.h5", iteration,
        project_dir=project, model_name=model_name, fps=fps,
    )


def _label_frames(
    kpms, model, segments, config, n_frames, stride, apply_iters, parallel, verbose,
    *, apply_batch_size=APPLY_BATCH_SIZE, syllable_movies=False, ar_only=False, confidences=None,
    display_coordinates=None, checkpoint_labeling=False,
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
    largest_batch = 0
    logger.info("Applying model to %d segments in batches of up to %d (%d iterations each)",
                len(keys), apply_batch_size, apply_iters)
    for start in range(0, len(keys), apply_batch_size):
        batch = keys[start:start + apply_batch_size]
        largest_batch = max(largest_batch, sum(len(segments[key][0]) for key in batch))
        coordinates = {key: segments[key][0] for key in batch}
        scores = {key: confidences[key] for key in batch} if confidences else None
        data, metadata = kpms.format_data(coordinates, confidences=scores, **config)
        logger.info("Labeling segments %d–%d of %d (model input shape %s)",
                    start + 1, start + len(batch), len(keys), data["Y"].shape)
        with _report_sampler_nans(f"Labeling segments {start + 1}–{start + len(batch)}"):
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
                if display_coordinates:
                    display = display_coordinates[key].copy()
                    display[:, :coordinates[key].shape[1]] = coordinates[key]
                    movie_coordinates[key] = display
                else:
                    movie_coordinates[key] = coordinates[key]
                movie_results[key] = {
                    field: np.asarray(results[key][field]) for field in ("syllable", "centroid", "heading")
                }
    if keys:
        _log_gpu_peak(data, largest_batch, "hard-label inference",
                      "--reference-apply-peak" if checkpoint_labeling else None)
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


def _posterior_marginals(kpms, model, data, metadata, config, *, ar_only, burn_in,
                         num_samples, steps_per_sample, parallel, verbose):
    options = {**config, "parallel_message_passing": parallel, "verbose": verbose}
    if not ar_only:
        return kpms.estimate_syllable_marginals(
            model, data, metadata, burn_in_iters=burn_in, num_samples=num_samples,
            steps_per_sample=steps_per_sample, return_samples=False, **options,
        )

    # The upstream marginal estimator resamples SLDS trajectories even for AR fits.
    # AR-only instead has exact HMM marginals conditional on the fixed PC trajectory.
    from jax_moseq.models.arhmm import stateseq_marginals
    from jax_moseq.utils import unbatch

    initialized = kpms.init_model(
        data=data, metadata=metadata, seed=model["seed"], params=model["params"],
        hypparams=model["hypparams"], **options,
    )
    marginals = np.asarray(stateseq_marginals(
        mask=data["mask"], **initialized["states"], **initialized["params"],
    ))
    # Match kp-moseq's extraction convention, including the first AR-lag frames.
    nlags = initialized["states"]["x"].shape[1] - marginals.shape[1]
    keys, bounds = metadata
    starts = np.minimum(bounds[:, 0] + nlags, bounds[:, 1])
    marginals = unbatch(marginals, keys, np.stack([starts, bounds[:, 1]], axis=1))
    return {key: np.pad(value[nlags:], ((nlags, 0), (0, 0)), mode="edge")
            for key, value in marginals.items()}


def _consensus_syllables(probabilities):
    """Pick the smallest ranked ID at the maximum. Validated rows are finite or all missing."""
    return pd.arrays.IntegerArray(probabilities.argmax(axis=1).astype(np.int32),
                                  np.isnan(probabilities[:, 0]))


def _valid_probabilities(values):
    return (np.isfinite(values).all() and (values >= 0).all() and (values <= 1 + 1e-5).all()
            and np.allclose(values.sum(axis=1), 1, atol=1e-4))


def _restore_posterior_batch(saved, probabilities, batch, segments, labeled_mask):
    """Reuse a batch only if every modeled source row has a complete ranked distribution."""
    for key in batch:
        rows = segments[key][1]
        if labeled_mask is not None:
            rows = rows[labeled_mask[rows]]
        values = saved[rows]
        if not _valid_probabilities(values):
            return False
        probabilities[rows] = values
    return True


def _save_posterior_probabilities(
    kpms, model, segments, config, frame_keys, stride, order, output, *, model_name,
    model_fps, iteration, apply_batch_size=APPLY_BATCH_SIZE, parallel=None, verbose=False,
    ar_only=False, confidences=None, burn_in=200, num_samples=100, steps_per_sample=10,
    run_directory=None, hard_labels_path=None, labeled_mask=None, saved_probabilities=None,
):
    """Write ranked probabilities and their most likely syllable on the source frame grid."""
    output = Path(output)
    if output.suffix.lower() != ".parquet":
        raise ValueError("Probability output must end in .parquet.")
    info_path = output.with_suffix(".json")
    for path in (output, info_path):
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")
    num_states = model["params"]["pi"].shape[0]
    order = np.asarray(order)
    if not np.issubdtype(order.dtype, np.integer) or not np.array_equal(np.sort(order), np.arange(num_states)):
        raise ValueError("Posterior probabilities need the saved permutation of model syllable IDs.")
    columns = [f"syllable_{i}_probability" for i in range(num_states)]
    if set(frame_keys.columns).intersection([CONSENSUS_KEY, *columns]):
        raise ValueError("Frame key names must be distinct from the posterior output columns.")
    info = {
        "model_name": model_name, "final_iteration": int(iteration), "model_fps": model_fps,
        "run_directory": str(Path(run_directory).resolve()) if run_directory is not None else None,
        "hard_labels_path": str(Path(hard_labels_path).resolve()) if hard_labels_path is not None else None,
        "method": "exact_arhmm_marginals" if ar_only else "slds_posterior_averaging",
        "burn_in_iters": None if ar_only else burn_in,
        "num_samples": None if ar_only else num_samples,
        "steps_per_sample": None if ar_only else steps_per_sample,
        "apply_batch_size": apply_batch_size, "parallel_message_passing": parallel,
        "frame_keys": list(frame_keys.columns), "syllable_order": order.tolist(),
        "probability_columns": columns, "rows": len(frame_keys),
        "consensus_column": CONSENSUS_KEY,
        "consensus_decoding": "Framewise posterior argmax in ranked ID order. Ties use the smallest ID.",
        "modeled_rows": sum(len(rows) if labeled_mask is None else int(labeled_mask[rows].sum())
                            for _, rows, _ in segments.values()),
        "frame_mapping": "Repeat each model frame over source frames until the next model frame; "
                         "excluded/unmodeled rows have null probabilities.",
    }
    logger.info("Estimating %s for %d segments: %s", info["method"], len(segments), output)
    # A real frame supplies the Arrow type for object-backed recording IDs.
    sample = pd.concat([frame_keys.iloc[:1], pd.DataFrame(columns=columns, dtype=np.float32)], axis=1)
    sample[CONSENSUS_KEY] = pd.Series(dtype="Int32")
    schema = pa.Schema.from_pandas(sample, preserve_index=False)
    if saved_probabilities is not None:
        info.update(resumed_from=str(saved_probabilities.filename), recovered_segments=0)
    # Validate export metadata before spending time on posterior sampling.
    metadata_json = json.dumps(info, indent=2)
    keys = sorted(segments, key=lambda key: len(segments[key][0]))
    with TemporaryDirectory(prefix=".kpms-posterior-", dir=output.parent) as staging:
        staging = Path(staging)
        # Disk-backed storage keeps the full frames × syllables matrix out of RAM.
        probabilities = np.memmap(staging / "probabilities.dat", mode="w+", dtype=np.float32,
                                   shape=(len(frame_keys), num_states))
        try:
            probabilities[:] = np.nan
            for start in range(0, len(keys), apply_batch_size):
                batch = keys[start:start + apply_batch_size]
                if saved_probabilities is not None and _restore_posterior_batch(
                        saved_probabilities, probabilities, batch, segments, labeled_mask):
                    info["recovered_segments"] += len(batch)
                    logger.info("Recovered posterior segments %d–%d of %d", start + 1, start + len(batch), len(keys))
                    continue
                coordinates = {key: segments[key][0] for key in batch}
                scores = {key: confidences[key] for key in batch} if confidences else None
                data, metadata = kpms.format_data(coordinates, confidences=scores, **config)
                logger.info("Posterior segments %d–%d of %d (model input shape %s)",
                            start + 1, start + len(batch), len(keys), data["Y"].shape)
                with _report_sampler_nans(f"Posterior segments {start + 1}–{start + len(batch)}"):
                    marginals = _posterior_marginals(
                        kpms, model, data, metadata, config, ar_only=ar_only, burn_in=burn_in,
                        num_samples=num_samples, steps_per_sample=steps_per_sample,
                        parallel=parallel, verbose=verbose,
                    )
                for key in batch:
                    pose, rows, indices = segments[key]
                    values = np.asarray(marginals[key], dtype=np.float32)
                    if values.shape != (len(pose), num_states) or not _valid_probabilities(values):
                        raise ValueError(f"Invalid posterior probabilities for {key}; expected finite rows summing to one.")
                    values = values[:, order]
                    values = (np.repeat(values, stride, axis=0)[:len(rows)]
                              if indices is None else values[indices])
                    if labeled_mask is not None:
                        keep = labeled_mask[rows]
                        rows, values = rows[keep], values[keep]
                    probabilities[rows] = values
            if saved_probabilities is not None:
                metadata_json = json.dumps(info, indent=2)  # Include the final recovered segment count.
            schema = schema.with_metadata({**(schema.metadata or {}),
                                           b"markolab_segment.posterior": metadata_json.encode()})
            with ParquetWriter(staging / output.name, schema) as writer:
                for start in range(0, len(frame_keys), 100_000):
                    stop = min(start + 100_000, len(frame_keys))
                    # Detach the export chunk so pandas/Arrow cannot keep the scratch file mapped during cleanup.
                    values = np.array(probabilities[start:stop], copy=True)
                    chunk = pd.concat([
                        frame_keys.iloc[start:stop].reset_index(drop=True),
                        pd.DataFrame(values, columns=columns),
                    ], axis=1)
                    chunk[CONSENSUS_KEY] = _consensus_syllables(values)
                    writer.write_table(pa.Table.from_pandas(chunk, schema=schema, preserve_index=False))
            (staging / info_path.name).write_text(metadata_json + "\n")
            output.hardlink_to(staging / output.name)
            info_path.hardlink_to(staging / info_path.name)
        finally:
            del probabilities
    logger.info("Saved framewise probabilities to %s and settings/ID mapping to %s", output, info_path)
    return output


def _movie_geometry(pose, parts, config):
    """Torso center and anatomical heading, for rendering without rerunning inference."""
    groups = [
        [i for i, part in enumerate(parts) if part in TORSO_PARTS] or list(range(len(parts))),
        [parts.index(part) for part in config.get("anterior_bodyparts", ANTERIOR) if part in parts],
        [parts.index(part) for part in config.get("posterior_bodyparts", POSTERIOR) if part in parts],
    ]
    means = []
    for indices in groups:
        points = pose[:, indices]
        count = np.isfinite(points).sum(axis=1)
        mean = np.full((len(pose), 3), np.nan)
        np.divide(np.nansum(points, axis=1), count, out=mean, where=count > 0)
        means.append(mean)
    center, anterior, posterior = means
    direction = anterior[:, :2] - posterior[:, :2]
    heading = np.arctan2(direction[:, 1], direction[:, 0])
    heading[np.linalg.norm(direction, axis=1) < 1e-6] = np.nan
    timeline = np.arange(len(pose))
    for axis in range(3):
        valid = np.isfinite(center[:, axis])
        if not valid.any():
            raise ValueError("Movie coordinates have no finite torso center.")
        center[:, axis] = np.interp(timeline, timeline[valid], center[valid, axis])
    valid = np.isfinite(heading)
    heading = np.interp(timeline, timeline[valid], np.unwrap(heading[valid])) if valid.any() else np.zeros(len(pose))
    return center, heading


def _save_consensus_movies(
    kpms, project, segments, frame_keys, probability_path, config, fps, stride, order, *,
    model_name, iteration, output_dir, grid=SYLLABLE_MOVIE_GRID, bodyparts=None,
    display_coordinates=None, movie_coordinates=None, movie_results=None, coordinate_scale=1.0,
):
    """Render the framewise posterior calls using the fit's ranked state IDs."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Consensus movie directory already exists: {output_dir}")
    probability_file = ParquetFile(probability_path)
    metadata = probability_file.schema_arrow.metadata or {}
    if b"markolab_segment.posterior" not in metadata:
        raise ValueError("Consensus movies require probabilities saved by this CLI, including their ID mapping.")
    info = json.loads(metadata[b"markolab_segment.posterior"])
    if (info["model_name"] != model_name or info["final_iteration"] != iteration
            or info["syllable_order"] != list(order) or not np.isclose(info["model_fps"], fps)
            or info["frame_keys"] != list(frame_keys.columns)):
        raise ValueError("Saved probabilities do not match the selected checkpoint, state IDs, or frame rate.")
    columns = [f"syllable_{i}_probability" for i in range(len(order))]
    if info["probability_columns"] != columns or probability_file.metadata.num_rows != len(frame_keys):
        raise ValueError("Saved probabilities do not match the expected columns or number of source frames.")
    labels = np.full(len(frame_keys), -1, dtype=np.int32)
    confidence = np.full(len(frame_keys), np.nan, dtype=np.float32)
    offset = 0
    for batch in probability_file.iter_batches(batch_size=100_000, columns=[*frame_keys.columns, *columns]):
        frame = batch.to_pandas()
        stop = offset + len(frame)
        if not frame[list(frame_keys.columns)].equals(frame_keys.iloc[offset:stop].reset_index(drop=True)):
            raise ValueError("Saved posterior frame keys differ from SOURCE/preprocessing.")
        values = frame[columns].to_numpy(dtype=np.float32)
        valid = ~np.isnan(values).all(axis=1)
        if not _valid_probabilities(values[valid]):
            raise ValueError("Saved posterior probabilities contain invalid rows.")
        rows = offset + np.flatnonzero(valid)
        labels[offset:stop] = _consensus_syllables(values).to_numpy(dtype=np.int32, na_value=-1)
        confidence[rows] = values[valid].max(axis=1)
        offset = stop

    parts = list(config["use_bodyparts"] if "use_bodyparts" in config else config["bodyparts"])
    coordinates, results = {}, {}
    for key, (pose, rows, indices) in segments.items():
        indices = np.arange(len(rows)) // stride if indices is None else indices
        available = labels[rows] >= 0
        model_indices, first = np.unique(indices[available], return_index=True)
        sampled_rows = rows[available][first]
        sampled_labels = np.full(len(pose), -1, dtype=np.int32)
        sampled_confidence = np.full(len(pose), np.nan, dtype=np.float32)
        sampled_labels[model_indices], sampled_confidence[model_indices] = labels[sampled_rows], confidence[sampled_rows]
        # A saved source-frame file can lack an entirely dropped model time step.
        # Split there instead of inventing probabilities or joining bouts across it.
        edges = np.flatnonzero(np.diff(np.r_[False, sampled_labels >= 0, False]))
        if not len(edges):
            continue
        if movie_results and key in movie_results:
            center, heading = movie_results[key]["centroid"], movie_results[key]["heading"]
        else:
            center, heading = _movie_geometry(pose, parts, config)
        display = (movie_coordinates or {}).get(key, (display_coordinates or {}).get(key, pose))
        for start, stop in zip(edges[::2], edges[1::2]):
            name = f"{key}_consensus_{start}"
            coordinates[name] = display[start:stop]
            results[name] = {
                "syllable": sampled_labels[start:stop], "posterior_probability": sampled_confidence[start:stop],
                "centroid": center[start:stop], "heading": heading[start:stop],
                "source_segment": key, "model_offset": int(start),
            }
    if not results:
        raise ValueError("No posterior-labeled frames are available for consensus movies.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".kpms-consensus-", dir=output_dir.parent) as staging:
        staged_movies = Path(staging) / "movies"
        staged_movies.mkdir()
        if CONSENSUS_KEY not in probability_file.schema_arrow.names:
            # Expose calls from legacy probability files without rewriting the cached inference.
            calls = frame_keys.copy()
            calls[CONSENSUS_KEY] = pd.arrays.IntegerArray(labels, labels < 0)
            calls.to_parquet(staged_movies / "consensus.parquet", index=False)
        _save_syllable_movies(kpms, project, coordinates, results, config, fps, grid,
                              output_dir=staged_movies, bodyparts=bodyparts, coordinate_scale=coordinate_scale)
        (staged_movies / "consensus.json").write_text(json.dumps({
            "probabilities": str(Path(probability_path).resolve()), "model_name": model_name,
            "syllable_order": list(map(int, order)), "decoding": "framewise posterior argmax; no smoothing",
            "confidence": "mean assigned-syllable posterior probability over each sampled bout",
            "sampling": "same random bout sampling as standard movies; no confidence filtering",
            "missing_probabilities": "split sequences at model time steps without saved probabilities",
            "grid": list(grid), "fps": fps,
        }, indent=2) + "\n")
        staged_movies.rename(output_dir)
    logger.info("Saved consensus movies separately to %s", output_dir)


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
                          *, output_dir=None, bodyparts=None, coordinate_scale=1.0):
    rows, cols = grid
    before, after = round(0.25 * fps), max(1, round(0.75 * fps))
    instances = kpms.get_syllable_instances(
        {key: result["syllable"] for key, result in results.items()},
        before_onset_frames=0, after_onset_frames=0,
        min_instance_duration_frames=1, min_frequency=0, min_instances=1,
    )
    if not instances:
        logger.warning("No syllable instances are available for grid movies.")
        return

    bodyparts = config["use_bodyparts"] if bodyparts is None else bodyparts
    torso = [index for index, part in enumerate(bodyparts) if part in TORSO_PARTS]
    anterior = [bodyparts.index(part) for part in config.get("anterior_bodyparts", ANTERIOR) if part in bodyparts]
    posterior = [bodyparts.index(part) for part in config.get("posterior_bodyparts", POSTERIOR) if part in bodyparts]
    skeleton = list(config["skeleton"])
    for edge in DEFAULT_SKELETON:
        if (set(edge) & set(TAIL_PARTS) and set(edge).issubset(bodyparts)
                and list(edge) not in skeleton and tuple(edge) not in skeleton):
            skeleton.append(list(edge))
    edges = kpms.get_edges(bodyparts, skeleton)
    rng = np.random.default_rng(0)
    movies = {}
    captions, examples = {}, []
    for syllable, candidates in sorted(instances.items()):
        # Prefer complete context, but retain syllables seen only at segment boundaries.
        interior = [bout for bout in candidates
                    if bout[1] >= before and bout[1] + after <= len(coordinates[bout[0]])]
        candidates = interior or candidates
        movie_rows, movie_cols = max(
            ((r, c) for r in range(1, rows + 1) for c in range(1, cols + 1)
             if r * c <= len(candidates)),
            key=lambda shape: (shape[0] * shape[1], shape[1]),
        )
        n_examples = movie_rows * movie_cols
        logger.info("Syllable %d: rendering %d distinct examples in a %d × %d grid%s",
                    syllable, n_examples, movie_rows, movie_cols,
                    " (boundary context padded)" if not interior else "")
        bouts, poses, centers = [], {}, {}
        for tile, index in enumerate(rng.choice(len(candidates), n_examples, replace=False)):
            key, start, end = candidates[index]
            clip = np.clip(np.arange(start - before, start + after), 0, len(coordinates[key]) - 1)
            result = results[key]
            if "posterior_probability" in result:
                probability = float(np.mean(result["posterior_probability"][start:end]))
                captions.setdefault(syllable, {})[tile] = f"mean p={probability:.2f}"
                offset = result.get("model_offset", 0)
                examples.append({
                    "syllable": syllable, "tile": tile, "segment": result.get("source_segment", key),
                    "start_model_frame": start + offset, "stop_model_frame": end + offset,
                    "mean_posterior_probability": probability,
                })
            # Keep the movie crop in source units across scale experiments.
            poses[tile], centers[tile] = _align_movie_bout(
                coordinates[key][clip] / coordinate_scale, result["centroid"][clip] / coordinate_scale, torso,
                before, result["heading"][start],
                anterior=anterior, posterior=posterior,
            )
            bouts.append((tile, before, before + end - start))
        movies[syllable] = (bouts, poses, centers, movie_rows, movie_cols)

    # Use a shared scale for both views and all syllables.
    extents = [np.nanmax(np.abs(pose)) for _, poses, _, _, _ in movies.values() for pose in poses.values()]
    window_size = max(16, int(np.ceil(np.percentile(extents, 95) * 2.2 / 16)) * 16)
    headings = {tile: np.zeros(before + after) for tile in range(rows * cols)}
    movie_root = project / "syllable_movies" if output_dir is None else output_dir
    for view, axes in (("top", [0, 1]), ("side", [0, 2])):
        view_dir = movie_root / view
        view_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Rendering %s-view syllable movies to %s", view, view_dir)
        for syllable, (bouts, poses, centers, movie_rows, movie_cols) in movies.items():
            frames = kpms.grid_movie(
                bouts, movie_rows, movie_cols, video_paths=None, video_frame_indexes=None,
                coordinates={tile: pose[..., axes] for tile, pose in poses.items()},
                centroids={tile: center[..., axes] for tile, center in centers.items()},
                headings=headings, window_size=window_size, scaled_window_size=192,
                before_onset_frames=before, after_onset_frames=after,
                edges=edges, overlay_keypoints=True,
            )
            if syllable in captions:
                import cv2

                frames = np.asarray(frames, dtype=np.uint8).copy()
                height, width = frames.shape[1] // movie_rows, frames.shape[2] // movie_cols
                for tile, text in captions[syllable].items():
                    origin = (tile % movie_cols * width + 4, tile // movie_cols * height + 16)
                    for frame in frames:
                        for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                            cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, .4,
                                        color, thickness, cv2.LINE_AA)
            kpms.write_video_clip(frames, str(view_dir / f"syllable{syllable}.mp4"), fps=fps)
    if examples:
        pd.DataFrame(examples).to_csv(movie_root / "examples.csv", index=False)


def _align_movie_bout(pose, model_center, torso, onset, heading, *, anterior=(), posterior=()):
    center = model_center
    if torso:
        torso_center = pose[:, torso].mean(axis=1)
        center = np.where(np.isfinite(torso_center).all(axis=1, keepdims=True), torso_center, center)
    if anterior and posterior:
        direction = pose[onset, anterior].mean(axis=0) - pose[onset, posterior].mean(axis=0)
        if np.isfinite(direction[:2]).all() and np.linalg.norm(direction[:2]) > 1e-6:
            heading = np.arctan2(direction[1], direction[0])
    cosine, sine = np.cos(heading), np.sin(heading)
    # Apply the same onset rotation and screen-space height flip to skeleton and marker.
    transform = np.array([[cosine, sine, 0], [-sine, cosine, 0], [0, 0, -1]])
    origin = center[onset]
    return (pose - origin) @ transform.T, (center - origin) @ transform.T


def fit_syllables(
    source, *, output=None, syllable_key=SYLLABLE_KEY, session_key=SESSION_KEY,
    timestamp_key=TIMESTAMP_KEY, fps=None, stride=None, anterior=ANTERIOR, posterior=POSTERIOR,
    latent_dim=None, kappa=DEFAULT_KAPPA, ar_kappa_factor=AR_KAPPA_FACTOR, ar_iters=50,
    fit_iters=500, apply_iters=100, serial=False, verbose=False, runs_dir=None, skeleton_edges=(),
    apply_batch_size=APPLY_BATCH_SIZE, apply_checkpoint=None, apply_serial=None,
    syllable_movies=False, syllable_movie_grid=SYLLABLE_MOVIE_GRID, movie_include_tail=False,
    nan_warning_threshold=NAN_WARNING_THRESHOLD, ar_only=False, double_precision_ar=False,
    error_slope=ERROR_SLOPE, error_intercept=ERROR_INTERCEPT,
    added_noise_level=None, pca_noise_level=None, ar_noise_level=None, slds_noise_level=None,
    num_models=None, seed=0, save_every=50,
    posterior_average=True, posterior_only=False, posterior_output=None, resume_posterior_from=None,
    posterior_burn_in=200, posterior_samples=100, posterior_steps_per_sample=10,
    consensus_movies=None, consensus_movie_dir=None,
    **recording_options,
):
    """Fit syllables across the input Parquets and write one label table on their combined frame grid."""
    if stride is None:
        # Checkpoints without a preprocessing recipe historically defaulted to stride 1.
        stride = DEFAULT_STRIDE if apply_checkpoint is None else 1
    if num_models is None:
        num_models = DEFAULT_NUM_MODELS if apply_checkpoint is None else 1
    sources = _parquet_paths(source)
    source_paths = [str(path.resolve()) for path in sources]
    default_output = output is None
    reuse_posteriors = False
    saved_probabilities = None
    output = Path(output) if output is not None else None
    if output is None and apply_checkpoint is not None:
        output = Path(apply_checkpoint) / "syllables.parquet"
    if posterior_only and apply_checkpoint is None:
        raise ValueError("--posterior-only requires --apply-checkpoint.")
    if resume_posterior_from is not None:
        if apply_checkpoint is None:
            raise ValueError("--resume-posterior-from requires --apply-checkpoint.")
        resume_posterior_from = Path(resume_posterior_from).resolve(strict=True)
        if (resume_posterior_from.parent.parent != Path(apply_checkpoint).resolve()
                or not resume_posterior_from.match(".kpms-posterior-*/probabilities.dat")):
            raise ValueError("Select .kpms-posterior-*/probabilities.dat from this checkpoint's run directory.")
        posterior_average = True
    if consensus_movies is None:
        consensus_movies = posterior_average or posterior_only
    if posterior_only and (syllable_movies or (movie_include_tail and not consensus_movies)):
        raise ValueError("--posterior-only preserves existing movies; use --consensus-movies to add consensus movies.")
    if consensus_movie_dir is not None:
        if not consensus_movies:
            raise ValueError("--consensus-movie-dir requires --consensus-movies.")
        consensus_movie_dir = Path(consensus_movie_dir)
        if consensus_movie_dir.exists():
            raise FileExistsError(f"Consensus movie directory already exists: {consensus_movie_dir}")
    if consensus_movies and not posterior_only:
        syllable_movies = True
    posterior_average = posterior_average or posterior_only or consensus_movies
    if posterior_output is not None:
        if not posterior_average:
            raise ValueError("--posterior-output requires --posterior-average or --posterior-only.")
        posterior_output = Path(posterior_output)
        if posterior_output.suffix.lower() != ".parquet":
            raise ValueError("Probability output must end in .parquet.")
        if output is not None and posterior_output.resolve() == output.resolve():
            raise ValueError("Probability output must be separate from the hard-label output.")
        for path in (posterior_output, posterior_output.with_suffix(".json")):
            if path.exists() and not (posterior_only and consensus_movies):
                raise FileExistsError(f"Output already exists: {path}")
    if posterior_average and (posterior_burn_in < 0 or posterior_samples < 1 or posterior_steps_per_sample < 1):
        raise ValueError("Posterior burn-in must be nonnegative; sample count and steps per sample must be positive.")
    if output is not None and output.exists() and not posterior_only:
        raise FileExistsError(f"Output already exists: {output}")
    if apply_batch_size < 1:
        raise ValueError("Application batch size must be at least 1.")
    if movie_include_tail and not (syllable_movies or consensus_movies):
        raise ValueError("--movie-include-tail requires --syllable-movies or --consensus-movies.")
    if num_models < 1 or not 0 <= seed <= seed + num_models - 1 < 2**32:
        raise ValueError("Provide a positive model count and seeds between 0 and 2**32 - 1.")
    if apply_checkpoint is not None and num_models != 1:
        raise ValueError("--num-models applies to new fits; checkpoint labeling reuses its selected model.")
    if apply_checkpoint is None:
        _require_latent_dim(latent_dim)
    import keypoint_moseq as kpms

    parallel = False if serial else None
    apply_parallel = parallel if apply_serial is None else not apply_serial
    if apply_checkpoint is not None:
        if runs_dir is not None:
            raise ValueError("Checkpoint application writes diagnostics to the existing run directory.")
        project = Path(apply_checkpoint)
        metrics = json.loads((project / "fit_metrics.json").read_text())
        model_name = metrics.get("model_name", "model")
        if posterior_only and default_output and metrics.get("syllables_output"):
            output = Path(metrics["syllables_output"])
        if posterior_only:
            syllable_key = metrics.get("syllable_key", syllable_key)
        saved_paths = _parquet_paths(metrics["source"])
        if [str(path.resolve()) for path in saved_paths] != source_paths:
            raise ValueError("Provide the same input Parquet files in the same order as the completed fit.")
        recording_options["coordinate_scale"] = metrics.get("coordinate_scale", 1.0)
        # Older fits without a saved cutoff used a ten-frame minimum.
        recording_options.setdefault("min_segment_frames", 10)
        # Checkpoints predating anti-aliasing sampled directly, with or without a recipe.
        recording_options["anti_alias"] = False
        recipe_path = project / "preprocessing.json"
        if recipe_path.exists():
            recipe = json.loads(recipe_path.read_text())
            recipe.pop("sources", None)
            fps, stride = recipe.pop("fps"), recipe.pop("stride")
            session_key, timestamp_key = recipe.pop("session_key"), recipe.pop("timestamp_key")
            if recipe.get("since") is not None:
                recipe["since"] = datetime.fromisoformat(recipe["since"])
            recording_options.update(recipe)
            logger.info("Restored the checkpoint's preprocessing, frame rate, and frame keys from %s", recipe_path)
        else:
            if fps is None:
                fps = 100.0  # Historical source-rate default for fits without a preprocessing recipe.
            logger.warning("Legacy checkpoint has no preprocessing.json; verify frame keys, coordinate template, "
                           "frame rate, and gap settings against the original command.")
        if not np.isclose(fps / stride, metrics["model_fps"]):
            raise ValueError("Set --fps and --stride to match the checkpoint's model frame rate.")
        config = kpms.load_config(project)
        config.setdefault("added_noise_level", metrics.get("added_noise_level", ADDED_NOISE_LEVEL))
        if not np.isfinite(config["added_noise_level"]) or config["added_noise_level"] < 0:
            raise ValueError("Checkpoint added noise level must be finite and nonnegative.")
        logger.info("Using checkpoint coordinate noise half-width %.6g coordinate units",
                    config["added_noise_level"])
        # Reuse the fit's masking and noise settings, including legacy unfiltered fits.
        recording_options.update(
            confidence_template=config.get("confidence_template"),
            confidence_threshold=config.get("confidence_threshold", CONFIDENCE_THRESHOLD),
        )
        logger.info("Using checkpoint confidence mask and error regression from config.yml")
        if ar_only and not metrics.get("ar_only", False):
            raise ValueError("--ar-only requires an AR-only checkpoint.")
        ar_only = metrics.get("ar_only", False)
        normalization = metrics.get("size_normalization")
        if normalization is not None:
            recording_options.update(normalization, size_normalize=True)
        elif recording_options.get("size_normalize"):
            raise ValueError("--size-normalize requires a size-normalized checkpoint.")
        if recording_options.get("since") is None and metrics.get("since") is not None:
            recording_options["since"] = datetime.fromisoformat(metrics["since"])
        recording_options.update(bodyparts=config["bodyparts"], include_tail=False, train_seconds=None)
        for option in ("interpolate_gap_frames", "skip_start_seconds"):
            if recording_options.get(option) is None:
                recording_options[option] = metrics.get(option, 0)

    if syllable_key in (session_key, timestamp_key):
        raise ValueError("The syllable column must be distinct from the session and timestamp columns.")
    if posterior_average and CONSENSUS_KEY in (session_key, timestamp_key, syllable_key):
        raise ValueError(f"{CONSENSUS_KEY!r} is reserved for posterior consensus calls.")
    coordinate_scale = recording_options.get("coordinate_scale", 1.0)
    (sidecar, segments, training, parts, normalization,
     confidences, display_coordinates, fps) = _prepare_recordings(
        sources, session_key=session_key, timestamp_key=timestamp_key,
        fps=fps, stride=stride, movie_include_tail=movie_include_tail, **recording_options,
    )
    model_fps = fps / stride
    logger.info("Model timing: %.6g Hz source, stride %d, %.6g model frames/s", fps, stride, model_fps)
    labeled_mask = None
    if posterior_only and output.exists():
        original = pd.read_parquet(output, columns=[session_key, timestamp_key, syllable_key])
        if not original[[session_key, timestamp_key]].equals(sidecar):
            raise ValueError("Existing hard-label frame keys differ from SOURCE/preprocessing; "
                             "cannot align posterior probabilities.")
        labeled_mask = original[syllable_key].notna().to_numpy()
    if apply_checkpoint is None:
        training_frames = sum(map(len, training.values()))
        if kappa is None:
            kappa = training_frames
            logger.debug("Defaulted kappa to %d sampled training frames", kappa)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
        project = _create_run_directory(sources[0].parent, runs_dir, suffix="_model_fit")
        _save_preprocessing(project, normalization, fps=fps, stride=stride, sources=sources, session_key=session_key,
                            timestamp_key=timestamp_key, **recording_options)
        if output is None:
            output = project / "syllables.parquet"
        noise = _noise_schedule(added_noise_level, pca_noise_level, ar_noise_level, slds_noise_level)
        config, data, metadata, pca, ar_y = _prepare_fit(
            kpms, project, training, parts, anterior, posterior, model_fps, latent_dim, skeleton_edges,
            nan_warning_threshold=nan_warning_threshold,
            confidences=confidences,
            confidence_template=recording_options.get("confidence_template", CONFIDENCE_TEMPLATE),
            confidence_threshold=recording_options.get("confidence_threshold", CONFIDENCE_THRESHOLD),
            error_slope=error_slope, error_intercept=error_intercept,
            noise=noise,
        )
        latent_dim = config["ar_hypparams"]["latent_dim"]
        del training
        model, model_name, selected_seed = _fit_models(
            kpms, project, config, data, metadata, pca, kappa=kappa, training_frames=training_frames,
            ar_kappa_factor=ar_kappa_factor, ar_iters=ar_iters, fit_iters=fit_iters,
            parallel=parallel, verbose=verbose, ar_only=ar_only, num_models=num_models, seed=seed,
            save_every=save_every, double_precision_ar=double_precision_ar,
            ar_y=ar_y, ar_noise_level=noise["ar_noise_level"],
        )
        del ar_y
        full_iters = 0 if ar_only else fit_iters
        iteration = ar_iters + full_iters
        since = recording_options.get("since")
        _save_fit_metrics(kpms, project, model, data, iteration, model_fps, {
            "source": source_paths[0] if len(source_paths) == 1 else source_paths,
            "syllables_output": str(output.resolve()),
            "syllable_key": syllable_key,
            "training_frames": training_frames,
            "model_fps": model_fps,
            "sigmasq_loc": float(config["cen_hypparams"]["sigmasq_loc"]),
            "confidence_template": config["confidence_template"],
            "confidence_threshold": config["confidence_threshold"],
            "error_estimator": config["error_estimator"],
            "added_noise_level": float(config["added_noise_level"]),
            **noise,
            "coordinate_scale": coordinate_scale,
            "model_name": model_name, "num_models": num_models,
            "seed": seed, "selected_seed": selected_seed,
            "interpolate_gap_frames": recording_options.get("interpolate_gap_frames", DEFAULT_INTERPOLATE_GAP_FRAMES) or 0,
            "skip_start_seconds": recording_options.get("skip_start_seconds", DEFAULT_SKIP_START_SECONDS) or 0,
            "latent_dim": latent_dim,
            "ar_kappa": kappa if ar_only else kappa * ar_kappa_factor,
            "kappa": kappa,
            "ar_iterations": ar_iters,
            "ar_precision": "float64" if double_precision_ar else model["params"]["pi"].dtype.name,
            "full_model_iterations": full_iters,
            "checkpoint_interval": save_every,
            "ar_only": ar_only,
            "size_normalization": normalization,
            "since": pd.Timestamp(since).isoformat() if since is not None else None,
        }, model_name=model_name)
        del data, metadata, pca
    else:
        del training
        probability_path = posterior_output or project / f"{output.stem}_probabilities.parquet"
        if resume_posterior_from is not None:
            order = metrics.get("syllable_order")
            if not order:
                raise ValueError("Recovering raw probabilities requires the fit's saved syllable order.")
            if probability_path.exists() or probability_path.with_suffix(".json").exists():
                raise FileExistsError(f"Posterior output already exists at {probability_path} or its JSON sidecar.")
            shape = (len(sidecar), len(order))
            if resume_posterior_from.stat().st_size != shape[0] * shape[1] * np.dtype(np.float32).itemsize:
                raise ValueError("Scratch file size differs from the checkpoint's frame and state counts.")
            saved_probabilities = np.memmap(resume_posterior_from, mode="r", dtype=np.float32, shape=shape)
        reuse_posteriors = posterior_only and consensus_movies and probability_path.exists()
        if reuse_posteriors:
            model, iteration = None, metrics["final_iteration"]
        else:
            model, _, _, iteration = kpms.load_checkpoint(project, model_name)
            if iteration != metrics["final_iteration"]:
                raise ValueError("The checkpoint does not match the completed fit iteration.")
            logger.info("Applying %s checkpoint at iteration %d from %s", model_name, iteration, project)
    order = metrics.get("syllable_order") if apply_checkpoint is not None else None
    movie_coordinates, movie_results = {}, {}
    movie_root = (project / "syllable_movies" if apply_checkpoint is None or (posterior_only and default_output)
                  else project / f"{output.stem}_movies")
    if consensus_movies:
        consensus_movie_dir = consensus_movie_dir or movie_root.with_name(movie_root.name + "_consensus")
        if consensus_movie_dir.resolve() == movie_root.resolve():
            raise ValueError("Consensus movies need a separate directory from the current movies.")
        if consensus_movie_dir.exists():
            raise FileExistsError(f"Consensus movie directory already exists: {consensus_movie_dir}")
    if posterior_only:
        if order is None:
            frequency_path = project / f"{output.stem}_frequencies.csv"
            if not frequency_path.exists():
                raise ValueError("Posterior-only needs a saved syllable order or frequency mapping. "
                                 "Apply the checkpoint to a new hard-label output first.")
            order = pd.read_csv(frequency_path).sort_values("syllable")["model_syllable"].to_numpy()
    else:
        labels, durations, movie_coordinates, movie_results = _label_frames(
            kpms, model, segments, config, len(sidecar), stride, apply_iters, apply_parallel, verbose,
            apply_batch_size=apply_batch_size, syllable_movies=syllable_movies, ar_only=ar_only,
            confidences=confidences,
            display_coordinates=display_coordinates, checkpoint_labeling=apply_checkpoint is not None,
        )
        labels, frequencies, order = _reindex_syllables(
            labels, movie_results, model["params"]["pi"].shape[0], order=order,
        )
        frequency_path = project / f"{output.stem}_frequencies.csv"
        frequencies.to_csv(frequency_path, index=False)
        logger.info("Using frequency-ranked syllable IDs for %d observed syllables",
                    int((frequencies["frames"] > 0).sum()))
        logger.info("Saved model IDs, frame counts, and cumulative coverage to %s", frequency_path)
        if apply_checkpoint is None:
            metrics_path = project / "fit_metrics.json"
            metrics = json.loads(metrics_path.read_text())
            metrics["syllable_order"] = order.tolist()
            metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
        sidecar[syllable_key] = labels
        labeled_mask = ~labels.isna()
        _save_syllable_quality(project, labels, durations, model_fps)

    if posterior_average:
        probability_path = posterior_output or project / f"{output.stem}_probabilities.parquet"
        if reuse_posteriors:
            logger.info("Reusing saved probabilities for consensus movies: %s", probability_path)
        else:
            _save_posterior_probabilities(
                kpms, model, segments, config, sidecar[[session_key, timestamp_key]], stride, order,
                probability_path, model_name=model_name, model_fps=model_fps, iteration=iteration,
                apply_batch_size=apply_batch_size, parallel=apply_parallel, verbose=verbose,
                ar_only=ar_only, confidences=confidences, burn_in=posterior_burn_in,
                num_samples=posterior_samples, steps_per_sample=posterior_steps_per_sample,
                run_directory=project, hard_labels_path=output, labeled_mask=labeled_mask,
                saved_probabilities=saved_probabilities,
            )
        if not posterior_only:
            sidecar[CONSENSUS_KEY] = pd.read_parquet(probability_path, columns=[CONSENSUS_KEY])[CONSENSUS_KEY]

    if not posterior_only:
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
                output_dir=movie_dir, coordinate_scale=coordinate_scale,
                bodyparts=list(dict.fromkeys((*parts, *TAIL_PARTS))) if movie_include_tail else None,
            )

    if consensus_movies:
        _save_consensus_movies(
            kpms, project, segments, sidecar[[session_key, timestamp_key]], probability_path,
            config, model_fps, stride, order, model_name=model_name, iteration=iteration,
            output_dir=consensus_movie_dir, grid=syllable_movie_grid,
            coordinate_scale=coordinate_scale,
            bodyparts=list(dict.fromkeys((*parts, *TAIL_PARTS))) if movie_include_tail else None,
            display_coordinates=display_coordinates, movie_coordinates=movie_coordinates, movie_results=movie_results,
        )
    return probability_path if posterior_only else output


def _save_scan_durations(figure, model_fps, path):
    """Show durations in seconds and keep the kappa legend below both panels."""
    figure.set_size_inches(11, 4)
    for ax, label in zip(figure.axes, ("Median duration (s)", "Final median duration (s)")):
        ax.yaxis.set_major_formatter(lambda frames, _: f"{frames / model_fps:.3g}")
        ax.set_ylabel(label)
        if legend := ax.get_legend():
            legend.remove()
            figure.legend(*ax.get_legend_handles_labels(), title="κ", ncol=7, frameon=False,
                          loc="upper center", bbox_to_anchor=(.5, 0))
    figure.tight_layout()
    # Include every legend row without shrinking the plots as the scan grows.
    figure.savefig(path, dpi=160, bbox_inches="tight")


def scan_kappa(
    source, *, output=None, kappas=SCAN_KAPPAS, target_duration=TARGET_DURATION,
    fps=None, stride=DEFAULT_STRIDE, anterior=ANTERIOR, posterior=POSTERIOR, latent_dim=None,
    ar_kappa_factor=AR_KAPPA_FACTOR, ar_iters=SCAN_AR_ITERS, fit_iters=SCAN_FIT_ITERS,
    serial=False, verbose=False, runs_dir=None, train_seconds=SCAN_TRAIN_SECONDS, skeleton_edges=(),
    nan_warning_threshold=NAN_WARNING_THRESHOLD, ar_only=False, double_precision_ar=False,
    error_slope=ERROR_SLOPE, error_intercept=ERROR_INTERCEPT,
    added_noise_level=None, pca_noise_level=None, ar_noise_level=None, slds_noise_level=None,
    seed=0, continue_on_nan=False, **recording_options,
):
    """Compare syllable durations and diversity and return the timestamped run directory."""
    _require_latent_dim(latent_dim)
    sources = _parquet_paths(source)
    if output is not None and runs_dir is not None:
        raise ValueError("Specify either the runs directory or its output alias.")
    if output is not None:
        runs_dir = output
    kappas = sorted(set(map(float, kappas)))
    if len(kappas) < 2 or not all(np.isfinite(k) and k > 0 for k in kappas):
        raise ValueError("Provide at least two distinct, finite, positive kappa values.")

    frame_keys, segments, training, parts, normalization, confidences, _, fps = _prepare_recordings(
        sources, fps=fps, stride=stride, train_seconds=train_seconds, **recording_options
    )
    del frame_keys, segments
    training_frames = sum(map(len, training.values()))
    import keypoint_moseq as kpms

    model_fps = fps / stride
    logger.info("Scan timing: %.6g Hz source, stride %d, %.6g model frames/s", fps, stride, model_fps)
    parallel = False if serial else None
    prefix = "kappa"
    project = _create_run_directory(sources[0].parent, runs_dir, suffix="_kappa_scan")
    _save_preprocessing(project, normalization, fps=fps, stride=stride, sources=sources,
                        train_seconds=train_seconds, **recording_options)
    noise = _noise_schedule(added_noise_level, pca_noise_level, ar_noise_level, slds_noise_level)
    config, data, metadata, pca, ar_y = _prepare_fit(
        kpms, project, training, parts, anterior, posterior, model_fps, latent_dim, skeleton_edges,
        nan_warning_threshold=nan_warning_threshold,
        confidences=confidences,
        confidence_template=recording_options.get("confidence_template", CONFIDENCE_TEMPLATE),
        confidence_threshold=recording_options.get("confidence_threshold", CONFIDENCE_THRESHOLD),
        error_slope=error_slope, error_intercept=error_intercept,
        noise=noise,
    )
    latent_dim = config["ar_hypparams"]["latent_dim"]
    del training
    completed = []
    for index, kappa in enumerate(kappas, 1):
        logger.info("Scan candidate %d/%d: kappa %.6g", index, len(kappas), kappa)
        name = f"{prefix}-{kappa}"
        error = stage = ""
        stats = {"kappa": kappa}
        try:
            _fit_model(
                kpms, project, config, data, metadata, pca, kappa=kappa,
                ar_kappa_factor=ar_kappa_factor, ar_iters=ar_iters, fit_iters=fit_iters,
                parallel=parallel, verbose=verbose, ar_only=ar_only,
                model_name=name, save_every=5, seed=seed, double_precision_ar=double_precision_ar,
                scan_stats=stats, ar_y=ar_y, ar_noise_level=noise["ar_noise_level"],
            )
            completed.append(stats)
        except SamplerNaNError as exc:
            if not continue_on_nan:
                raise
            stage, error = exc.stage, str(exc)
            logger.warning("Skipping candidate %.6g: %s", kappa, error)
        if continue_on_nan:
            with (project / "fit_status.csv").open("a", newline="") as stream:
                writer = csv.writer(stream)
                if index == 1:
                    writer.writerow(["kappa", "ar_kappa", "training_frames", "status", "failed_stage", "error"])
                writer.writerow([kappa, kappa if ar_only else kappa * ar_kappa_factor,
                                 training_frames, "sampler_nan" if error else "passed", stage, error])
        _log_gpu_peak(data, training_frames, name, "--reference-peak" if index == len(kappas) else None,
                      report_path=project / "gpu_memory.csv", latent_dim=latent_dim, parallel=parallel,
                      double_precision_ar=double_precision_ar)
    if not completed:
        logger.warning("All candidates encountered NaNs. See %s", project / "fit_status.csv")
        return project
    kappas = [row["kappa"] for row in completed]
    # Keypoint-MoSeq tries to fit its single-column legend before we replace it.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Tight layout not applied", category=UserWarning)
        figure, median_frames = kpms.plot_kappa_scan(kappas, project, prefix)
    durations = np.asarray(median_frames) / model_fps
    summary = pd.DataFrame({
        "kappa": kappas,
        "jax_precision": data["Y"].dtype.name,
        "ar_precision": "float64" if double_precision_ar else data["Y"].dtype.name,
        "ar_only": ar_only,
        "ar_kappa": np.asarray(kappas) * (1 if ar_only else ar_kappa_factor),
        "training_frames": training_frames,
        "source_fps": fps,
        "stride": stride,
        "model_fps": model_fps,
        "sigmasq_loc": float(config["cen_hypparams"]["sigmasq_loc"]),
        "confidence_template": config["confidence_template"],
        "confidence_threshold": config["confidence_threshold"],
        "error_slope": config["error_estimator"]["slope"],
        "error_intercept": config["error_estimator"]["intercept"],
        "added_noise_level": float(config["added_noise_level"]),
        **noise,
        "latent_dim": latent_dim,
        "coordinate_scale": recording_options.get("coordinate_scale", 1.0),
        "seed": seed,
        "median_duration_frames": median_frames,
        "median_duration_seconds": durations,
        "target_duration_seconds": target_duration,
        "distance_to_target_seconds": np.abs(durations - target_duration),
    }).merge(pd.DataFrame(completed), on="kappa")
    _save_scan_durations(figure, model_fps, project / "durations.png")
    summary.sort_values("distance_to_target_seconds").to_csv(project / "summary.csv", index=False)
    for kappa, duration in zip(kappas, durations):
        logger.info("Kappa %.6g: median syllable duration %.3f s", kappa, duration)
    logger.info("Wrote scan summary and duration plot to %s", project)

    return project
