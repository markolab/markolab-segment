"""Convert merged 3D tracking recordings to the fitter's frame-level Parquet format."""

from contextlib import ExitStack
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import NAMESPACE_URL, uuid5

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow.parquet import ParquetWriter
import tifffile
import toml

from .kpmoseq import (
    CONFIDENCE_TEMPLATE, CONFIDENCE_THRESHOLD, COORDINATE_TEMPLATE, RECONSTRUCTION_CONFIDENCE_FACTOR,
    SESSION_KEY, TIMESTAMP_KEY,
)

logger = logging.getLogger(__name__)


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


def read_recording(source, *, denoise=False, cable_repair=False, denoise_pcs=None, detect_outliers=True,
                   reconstruction_confidence_factor=RECONSTRUCTION_CONFIDENCE_FACTOR,
                   kinematics=False, kinematics_confidence_threshold=CONFIDENCE_THRESHOLD):
    """Read one recording, scaling the output confidence only where the denoiser writes a reconstruction."""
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
        xyz = h5["merged_keypoints_smooth"][...]
        if xyz.ndim != 3 or not len(xyz) or xyz.shape[2] != 3 or not xyz.shape[1]:
            raise ValueError("Expected merged_keypoints_smooth with shape (frames, landmarks, 3).")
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

    columns = {TIMESTAMP_KEY: times}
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


def merge_keypoints(sources, output, *, denoise=False, cable_repair=False, denoise_pcs=None, detect_outliers=True,
                    reconstruction_confidence_factor=RECONSTRUCTION_CONFIDENCE_FACTOR,
                    kinematics=False, kinematics_confidence_threshold=CONFIDENCE_THRESHOLD):
    """Write one row per input frame, processing one recording at a time."""
    files = set()
    for source in map(Path, sources):
        if source.is_dir():
            logger.info("Searching %s recursively for merged_keypoints.h5", source.resolve())
            matches = [path for path in source.rglob("merged_keypoints.h5") if path.is_file()]
            if not matches:
                raise ValueError(f"No merged_keypoints.h5 files found under {source}.")
            files.update(path.resolve() for path in matches)
        else:
            files.add(source.resolve())
    if not files:
        raise ValueError("Provide at least one HDF5 file or recording directory.")
    recordings = sorted(files)
    logger.info("Found %d input files", len(recordings))
    for source in recordings:
        logger.info("Input file: %s", source)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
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
                    table = read_recording(source, denoise=denoise, cable_repair=cable_repair,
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
        output.hardlink_to(staged)
    logger.info("Saved %d rows from %d recordings to %s", total_rows, len(recordings), output.absolute())
    return output
