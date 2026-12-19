"""Convert merged 3D tracking recordings to the fitter's frame-level Parquet format."""

from contextlib import ExitStack
import logging
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import NAMESPACE_URL, uuid5

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow.parquet import ParquetWriter, read_metadata
import tifffile
import toml

from .kpmoseq import (
    CONFIDENCE_TEMPLATE, CONFIDENCE_THRESHOLD, COORDINATE_TEMPLATE, RECONSTRUCTION_CONFIDENCE_FACTOR,
    SESSION_KEY, TIMESTAMP_KEY,
)

logger = logging.getLogger(__name__)


TRAJECTORIES = {"original": "merged_keypoints_smooth", "conservative": "merged_keypoints_conservative"}


def _supported_directory(source):
    """Keep unversioned exports and v1. Check both a supplied link and its target."""
    for path in (source.absolute(), source.resolve()):
        for folder in path.parent.parts:
            match = re.fullmatch(r"(?:_?k(?:ey)?points_)?v([0-9]+)(?:_.*)?", folder, re.I)
            if match and match[1] != "1":
                return False
    return True


def _frame_ids(h5, metadata, nframes, *, required):
    """Never infer a trigger from a row number or a floating-point clock."""
    for key in ("frame_id", "index/frame_id"):
        if key in h5:
            dataset = h5[key]
            camera = dataset.attrs.get("camera")
            if camera is not None and camera != metadata["reference_camera"]:
                raise ValueError("frame_id belongs to a different reference camera.")
            ids = dataset[...]
            if (ids.shape != (nframes,) or ids.dtype.kind not in "iu"
                    or (ids < 0).any() or (ids > np.iinfo(np.int64).max).any()
                    or (ids[1:] <= ids[:-1]).any()):
                raise ValueError("Expected one nonnegative, strictly increasing integer frame_id per frame.")
            if "source_frame_id" in h5 and "cameras" in h5["source_frame_id"].attrs:
                source_ids = h5["source_frame_id"]
                cameras = list(source_ids.attrs["cameras"])
                ref = metadata["reference_camera"]
                if (source_ids.shape != (len(cameras), nframes) or cameras.count(ref) != 1
                        or not np.array_equal(source_ids[cameras.index(ref)], ids)):
                    raise ValueError("frame_id and source_frame_id disagree for the reference camera.")
            if "source_row" in h5:
                rows = h5["source_row"]
                cameras = list(rows.attrs.get("cameras", []))
                ref = metadata["reference_camera"]
                if (rows.shape != (len(cameras), nframes) or cameras.count(ref) != 1
                        or not np.array_equal(rows[cameras.index(ref)], np.arange(nframes))):
                    raise ValueError("Reference source_row must preserve the original row order.")
            return pa.array(ids, pa.int64())
    if required or metadata.get("time_alignment", {}).get("frame_id_preserved"):
        raise ValueError("Missing reference frame_id for the checked trajectory.")
    return pa.nulls(nframes, type=pa.int64())


def _alignment(metadata):
    """Report the applied source-row offset, never the estimated lag."""
    timing = metadata.get("time_alignment", {})
    if timing.get("reference_camera", metadata["reference_camera"]) != metadata["reference_camera"]:
        raise ValueError("time_alignment and merged reference cameras differ.")
    if timing.get("reference_clock_unchanged", True) is not True or timing.get("reference_shift_ms", 0) != 0:
        raise ValueError("The reference clock must be unchanged.")
    cameras = timing.get("cameras", {})
    ref = cameras.get(metadata["reference_camera"], {})
    if ref.get("applied_offset_rows", 0) != 0 or ref.get("observation_shift_ms", 0) != 0:
        raise ValueError("The reference camera must be unshifted.")
    if "status" in timing and "applied" in timing and (timing["status"] == "applied") != timing["applied"]:
        raise ValueError("Inconsistent time_alignment status and applied flag.")
    selected = timing.get("camera") if timing.get("applied") is True else None
    if any(q.get("applied_offset_rows", 0) != 0 for c, q in cameras.items() if c != selected):
        raise ValueError("Unexpected applied offset on another camera.")
    if timing.get("applied") is False:
        return None, 0
    if "applied" not in timing:
        return None, None
    if timing["applied"] is not True:
        raise ValueError("Invalid applied flag in time_alignment.")
    camera = timing["camera"]
    offset = timing["cameras"][camera]["applied_offset_rows"]
    if camera == metadata["reference_camera"] or type(offset) is not int or offset == 0:
        raise ValueError("Invalid applied camera or source-row offset in time_alignment.")
    return camera, offset


def _shifted_ids(h5, camera, nframes, info):
    """Keep the paired camera's actual trigger separate from the reference join key."""
    if camera is None:
        return pa.nulls(nframes, type=pa.int64())
    if "source_frame_id" not in h5:
        if info.get("frame_id_available"):
            raise ValueError("Missing source_frame_id for the shifted camera.")
        return pa.nulls(nframes, type=pa.int64())
    dataset = h5["source_frame_id"]
    names = list(dataset.attrs.get("cameras", []))
    if names.count(camera) != 1 or dataset.shape != (len(names), nframes):
        raise ValueError("Cannot identify the shifted camera in source_frame_id.")
    ids = dataset[names.index(camera)]
    if ids.dtype.kind not in "iu" or (ids < -1).any() or (ids > np.iinfo(np.int64).max).any():
        raise ValueError("Invalid shifted camera source_frame_id.")
    missing = ids == -1
    valid = ids[~missing]
    if (valid[1:] <= valid[:-1]).any() or info.get("withheld_rows", missing.sum()) != missing.sum():
        raise ValueError("Inconsistent shifted camera triggers or withheld row count.")
    expected = np.arange(nframes) + info["applied_offset_rows"]
    if ((expected[~missing] < 0) | (expected[~missing] >= nframes)).any():
        raise ValueError("Out-of-bounds shifted camera trigger.")
    if "source_row" in h5:
        rows = h5["source_row"]
        cameras = list(rows.attrs.get("cameras", []))
        if cameras.count(camera) != 1 or rows.shape != (len(cameras), nframes):
            raise ValueError("Cannot identify the shifted camera in source_row.")
        if not np.array_equal(rows[cameras.index(camera)], np.where(missing, -1, expected)):
            raise ValueError("source_row and applied camera offset disagree.")
    return pa.array(ids, type=pa.int64(), mask=missing)


def _timing_columns(h5, metadata, nframes):
    """Expose session timing in every row, without re-applying the correction."""
    timing = metadata.get("time_alignment", {})
    camera, offset = _alignment(metadata)
    if timing.get("rows", nframes) != nframes:
        raise ValueError("time_alignment and HDF5 row counts differ.")
    info = timing["cameras"][camera] if camera is not None else {}
    nominal = 0.0 if offset == 0 else info.get("nominal_offset_ms")
    observed = 0.0 if offset == 0 else info.get("observation_shift_ms")
    before, after = info.get("median_skew_ms"), info.get("median_skew_after_ms")
    for value in (nominal, observed, before, after):
        if value is not None and (type(value) not in (float, int) or not np.isfinite(value)):
            raise ValueError("Invalid timing metadata in milliseconds.")
    if offset and ((nominal is not None and nominal * offset <= 0)
                   or (observed is not None and observed * offset >= 0)):
        raise ValueError("The signed shifts in milliseconds disagree with the source-row offset.")
    if offset and nominal is not None and "median_interval_ms" in timing:
        if not np.isclose(nominal, offset * timing["median_interval_ms"], rtol=1e-6):
            raise ValueError("Nominal offset and recorded frame period disagree.")

    def repeated(value, dtype):
        return pa.repeat(pa.scalar(value, dtype), nframes)

    return {
        "reference_camera": repeated(metadata["reference_camera"], pa.string()),
        "time_alignment_status": repeated(timing.get("status"), pa.string()),
        "time_alignment_reason": repeated(timing.get("reason"), pa.string()),
        "time_shift_camera": repeated(camera, pa.string()),
        "time_shift_rows": repeated(offset, pa.int64()),
        "time_shift_ms": repeated(nominal, pa.float64()),
        "observation_shift_ms": repeated(observed, pa.float64()),
        "median_skew_before_ms": repeated(before, pa.float64()),
        "median_skew_after_ms": repeated(after, pa.float64()),
        "shifted_camera_frame_id": _shifted_ids(h5, camera, nframes, info),
    }


def _registration_columns(metadata, nframes):
    """Preserve the decision for this merge, including an unknown legacy refit flag."""
    qc = metadata.get("registration_qc", {})
    if not isinstance(qc, dict):
        raise ValueError("Expected a registration_qc table.")
    source = qc.get("transform_source")
    refit = qc.get("refit_attempted")
    filename = qc.get("supplied_file")
    issues = qc.get("supplied_issues")
    if source is not None and not isinstance(source, str):
        raise ValueError("Expected a string for registration_qc.transform_source.")
    if refit is not None and not isinstance(refit, bool):
        raise ValueError("Expected a boolean for registration_qc.refit_attempted.")
    if filename is not None:
        if not isinstance(filename, str):
            raise ValueError("Expected a string for registration_qc.supplied_file.")
        # The calibration may have been saved on a different operating system.
        filename = re.split(r"[/\\]", filename)[-1]
    if issues is not None and (not isinstance(issues, list)
                               or not all(isinstance(issue, str) for issue in issues)):
        raise ValueError("Expected a list of strings for registration_qc.supplied_issues.")
    if (source == "supplied" and (refit or issues)) or (refit is False and issues):
        raise ValueError("Inconsistent registration_qc source, refit flag or rejection reasons.")

    def repeated(value, dtype):
        return pa.repeat(pa.scalar(value, dtype), nframes)

    # Explicit types keep schemas identical when the first recording lacks QC.
    return {
        "registration_status": repeated(qc.get("status"), pa.string()),
        "registration_transform_source": repeated(source, pa.string()),
        "registration_refit_attempted": repeated(refit, pa.bool_()),
        "registration_supplied_file": repeated(filename, pa.string()),
        "registration_supplied_issues": repeated(issues, pa.list_(pa.string())),
    }


def _timestamps(h5, source, nframes):
    for key in ("device_timestamp_ref", "index/device_timestamp_ref"):
        if key in h5:
            logger.debug("Reading timestamps from HDF5 dataset %s", key)
            times = h5[key][...]
            break
    else:
        # Older recordings keep the synchronized timestamps beside the keypoint directory.
        path = source.parent.parent / "timestamps.txt"
        logger.debug("Reading timestamps from %s", path)
        times = pd.read_csv(path, usecols=["device_timestamp_ref"])["device_timestamp_ref"].to_numpy()
    times = np.asarray(times, dtype=np.float64)
    if times.shape != (nframes,) or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("Expected one finite, strictly increasing device timestamp per frame.")
    return times - times[0]


def _floor_distance(h5, metadata, directory):
    filename = metadata["reference_camera"] + ".tiff"
    background = directory / filename
    if not background.is_file():
        background = directory.parent.parent / "_bground" / filename
    logger.debug("Reading reference-camera background %s", background)
    depth = tifffile.imread(background)
    roi = h5["roi"][...] > 0
    if roi.shape != depth.shape or not roi.any():
        raise ValueError(f"The floor ROI must select pixels in the background {background}.")
    scale = float(metadata["camera_parameters"]["zscale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive, finite camera zscale.")
    floor_mm = np.median(depth[roi]) / scale
    if not np.isfinite(floor_mm) or floor_mm <= 0:
        raise ValueError(f"Invalid floor depth in {background}.")
    return floor_mm


def read_recording(source, *, trajectory="original", denoise=False, cable_repair=False, denoise_pcs=None, detect_outliers=True,
                   reconstruction_confidence_factor=RECONSTRUCTION_CONFIDENCE_FACTOR,
                   kinematics=False, kinematics_confidence_threshold=CONFIDENCE_THRESHOLD):
    """Read one recording, scaling the output confidence only where the denoiser writes a reconstruction."""
    if trajectory not in TRAJECTORIES:
        raise ValueError("trajectory must be original or conservative.")
    dataset = TRAJECTORIES[trajectory]
    if not _supported_directory(Path(source)):
        raise ValueError("Use v1 keypoint directories for versioned recordings.")
    source = Path(source).resolve()
    if cable_repair and not detect_outliers:
        raise ValueError("--cable-repair uses selective detection and cannot be combined with --no-detect-outliers.")
    if denoise_pcs is None:
        denoise_pcs = 10 if cable_repair else 5
    if not isinstance(denoise_pcs, (int, np.integer)) or denoise_pcs < 1:
        raise ValueError("denoise_pcs must be a positive integer.")
    if not 0 <= reconstruction_confidence_factor <= 1:
        raise ValueError("reconstruction_confidence_factor must be between 0 and 1.")
    metadata_path = source.with_suffix(".toml")
    logger.debug("Reading recording metadata from %s", metadata_path)
    metadata = toml.load(metadata_path)
    logger.info("Reading keypoints and camera scores from %s", source)
    with h5py.File(source, "r") as h5:
        if dataset not in h5:
            raise ValueError(f"Missing {dataset} for --trajectory {trajectory}.")
        if trajectory == "conservative":
            if h5[dataset].shape != h5[TRAJECTORIES["original"]].shape:
                raise ValueError("The conservative and original trajectories must have identical shapes.")
        xyz = h5[dataset][...]
        if xyz.ndim != 3 or not len(xyz) or xyz.shape[2] != 3 or not xyz.shape[1]:
            raise ValueError(f"Expected {dataset} with shape (frames, landmarks, 3).")
        ids = _frame_ids(h5, metadata, len(xyz), required=trajectory == "conservative")
        timing = _timing_columns(h5, metadata, len(xyz))
        times = _timestamps(h5, source, len(xyz))
        floor_mm = _floor_distance(h5, metadata, source.parent)
        scores = h5["merged_keypoints_confidence"].astype(np.float32)[...]

    scores[~np.isfinite(scores)] = np.nan
    if scores.ndim == 3 and scores.shape[-1]:
        # The last dimension indexes cameras, even when its length happens to be three.
        scores = np.fmax.reduce(scores, axis=-1)
    if scores.shape != xyz.shape[:2] or (scores < 0).any():
        raise ValueError("Expected nonnegative confidence scores for each frame and landmark.")

    mapping = metadata["kpoints"]["node_mapping"]
    if sorted(mapping.values()) != list(range(xyz.shape[1])):
        raise ValueError("kpoints.node_mapping must name each landmark index exactly once.")

    xyz = xyz.astype(np.result_type(xyz.dtype, np.float32), copy=False)
    logger.info("Converting Z to height above floor for %d frames and %d landmarks (floor depth %.2f mm)",
                len(times), len(mapping), floor_mm)
    xyz[:, :, 2] = floor_mm - xyz[:, :, 2]
    camera_scores = scores
    denoised = denoise or cable_repair
    if denoised:
        if cable_repair:
            from .cable_repair import repair_cable_pose

            logger.info("Running cable repair with up to %d heading-aligned PCs", denoise_pcs)
            xyz, reconstructed, repaired_z, rejected = repair_cable_pose(xyz, camera_scores, times, mapping,
                                                                         n_pcs=denoise_pcs)
            logger.debug("Repaired %d landmark heights and rejected %d snout observations",
                         repaired_z.sum(), rejected.sum())
        else:
            from .denoise import reconstruct_pose

            logger.info("Running heading-aligned PCA denoising with up to %d PCs (outlier detection %s)",
                        denoise_pcs, "on" if detect_outliers else "off")
            xyz, reconstructed = reconstruct_pose(xyz, camera_scores, times, mapping,
                                                  n_pcs=denoise_pcs, detect_outliers=detect_outliers)
        logger.debug("Scaling confidence for %d reconstructed landmark observations by %g",
                     reconstructed.sum(), reconstruction_confidence_factor)
        scores = np.where(reconstructed, camera_scores * reconstruction_confidence_factor, camera_scores)
        if cable_repair and "snout" in mapping:
            scores[rejected, mapping["snout"]] = 0

    columns = {
        TIMESTAMP_KEY: times,
        "frame_id": ids,
        "keypoint_trajectory": pa.repeat(pa.scalar(trajectory, pa.string()), len(times)),
        **_registration_columns(metadata, len(times)),
        **timing,
    }
    for part, index in sorted(mapping.items()):
        for axis, values in zip("xyz", xyz[:, index].T):
            columns[COORDINATE_TEMPLATE.format(part=part, axis=axis)] = pa.array(values, pa.float32())
        columns[CONFIDENCE_TEMPLATE.format(part=part)] = pa.array(scores[:, index], pa.float32())
        if denoised:
            columns[f"{part}_confidence_raw"] = pa.array(camera_scores[:, index], pa.float32())
            columns[f"{part}_reconstructed"] = pa.array(reconstructed[:, index])
        if cable_repair:
            columns[f"{part}_cable_z_repaired"] = pa.array(repaired_z[:, index])
    if cable_repair and "snout" in mapping:
        columns["snout_rejected"] = pa.array(rejected)

    if kinematics:
        from .kinematics import estimate_kinematics

        logger.info("Estimating kinematics with confidence threshold %g", kinematics_confidence_threshold)
        measures = estimate_kinematics(xyz, scores, times, mapping,
                                       confidence_threshold=kinematics_confidence_threshold)
        columns.update({name: pa.array(values, pa.float32()) for name, values in measures.items()})

    # A recording keeps its ID across conversions from the same path.
    labels = {SESSION_KEY: str(uuid5(NAMESPACE_URL, source.as_uri())), "source_file": str(source)}
    for key in ("subject", "session", "notes"):
        value = metadata.get("user_input", {}).get(key)
        labels[key] = None if value is None else str(value)
    for key, value in labels.items():
        columns[key] = pa.repeat(pa.scalar(value, pa.string()), len(times))
    start = pa.scalar(pd.Timestamp(metadata["start_time"]), pa.timestamp("us"))
    columns["start_time"] = pa.repeat(start, len(times))
    schema_metadata = {}
    if denoised:
        schema_metadata["reconstruction_confidence_factor"] = str(reconstruction_confidence_factor)
    if cable_repair:
        schema_metadata.update(denoiser="cable-repair", denoise_pcs=str(denoise_pcs))
    return pa.table(columns, metadata=schema_metadata or None)


def merge_keypoints(sources, output, *, trajectory="original", denoise=False, cable_repair=False, denoise_pcs=None, detect_outliers=True,
                    reconstruction_confidence_factor=RECONSTRUCTION_CONFIDENCE_FACTOR,
                    kinematics=False, kinematics_confidence_threshold=CONFIDENCE_THRESHOLD, overwrite=False):
    """Write one row per input frame. Opt in to atomic replacement with overwrite=True."""
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean.")
    files = set()
    for source in map(Path, sources):
        if source.is_dir():
            logger.info("Searching %s recursively for merged_keypoints.h5", source.resolve())
            matches = [path for path in source.rglob("merged_keypoints.h5")
                       if _supported_directory(path) and path.is_file()]
            if not matches:
                raise ValueError(f"No merged_keypoints.h5 files found under {source}.")
            files.update(path.resolve() for path in matches)
        else:
            if not _supported_directory(source):
                raise ValueError(f"{source}: Use v1 keypoint directories for versioned recordings.")
            files.add(source.resolve())
    if not files:
        raise ValueError("Provide at least one HDF5 file or recording directory.")
    recordings = sorted(files)
    logger.info("Found %d input files", len(recordings))
    for source in recordings:
        logger.info("Input file: %s", source)
    output = Path(output)
    if overwrite:
        if output.suffix.lower() not in {".parquet", ".pq"}:
            raise ValueError("--overwrite requires a .parquet or .pq output file.")
        if output.is_symlink() or (output.exists() and not output.is_file()):
            raise ValueError(f"Refusing to replace a link or non-regular file: {output}")
        if output.resolve() in files:
            raise ValueError(f"Output is also a source recording: {output}")
    elif output.exists():
        raise FileExistsError(f"Output already exists: {output}. Use --overwrite to replace it.")
    logger.info("Preparing Parquet output %s", output.absolute())
    output.parent.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "merged.parquet"
        with ExitStack() as stack:
            writer = None
            for index, source in enumerate(recordings, start=1):
                start = monotonic()
                logger.info("Processing recording %d/%d: %s", index, len(recordings), source)
                try:
                    table = read_recording(source, trajectory=trajectory,
                                           denoise=denoise, cable_repair=cable_repair,
                                           denoise_pcs=denoise_pcs, detect_outliers=detect_outliers,
                                           kinematics=kinematics,
                                           reconstruction_confidence_factor=reconstruction_confidence_factor,
                                           kinematics_confidence_threshold=kinematics_confidence_threshold)
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    raise ValueError(f"{source}: {exc}") from exc
                if writer is None:
                    writer = stack.enter_context(ParquetWriter(staged, table.schema))
                elif table.schema != writer.schema:
                    raise ValueError(f"{source}: landmark names differ between recordings.")
                logger.info("Writing %d rows and %d columns to Parquet", table.num_rows, table.num_columns)
                writer.write_table(table)
                total_rows += table.num_rows
                logger.info("Finished recording %d/%d in %.1f seconds", index, len(recordings), monotonic() - start)
        logger.debug("Publishing completed Parquet file to %s", output.absolute())
        if overwrite:
            # The writer has closed. Verify its footer before the single same-filesystem rename.
            if read_metadata(staged).num_rows != total_rows:
                raise ValueError("Incomplete staged Parquet file. Output was not replaced.")
            staged.replace(output)
        else:
            # Remain exclusive even if another writer created the path during the merge.
            output.hardlink_to(staged)
    logger.info("Saved %d rows from %d recordings to %s", total_rows, len(recordings), output.absolute())
    return output
