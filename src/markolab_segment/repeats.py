"""Validate the depth-keys evidence for excluded repeats before exporting a recording."""

import numpy as np
import pyarrow as pa

FIELDS = {
    "repeated_frame_status": pa.string(),
    "repeated_frame_count": pa.int64(),
    "repeated_frame_detected": pa.bool_(),
    "repeated_frame_affected": pa.bool_(),
    "repeated_frame_cameras": pa.list_(pa.string()),
    "reassigned_cameras": pa.list_(pa.string()),
    "excluded_cameras": pa.list_(pa.string()),
    "aligned_camera_count": pa.int32(),
    "no_aligned_views": pa.bool_(),
    "reference_source_row": pa.int64(),
    "reference_source_frame_id": pa.int64(),
}


def _camera_lists(cameras, flags):
    """One list of camera names per row, including empty lists on checked rows."""
    indices = np.nonzero(flags.T)[1]
    offsets = np.r_[0, np.cumsum(flags.sum(axis=0))]
    return pa.ListArray.from_arrays(offsets, pa.array(cameras).take(indices))


def _ranges(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).tolist()


def _project_events(qc, timing, names, n, h5):
    """Rebuild the intended slot-to-AVI map independently of the published source rows."""
    slots = np.tile(np.arange(n, dtype=np.int64), (len(names), 1))
    raw = np.zeros_like(slots, bool)
    affected = np.zeros(n, bool)
    ends = np.full(len(names), -1)
    ref = timing["reference_camera"]
    for event in qc["events"]:
        if not isinstance(event, dict) or event.get("camera") not in names:
            raise ValueError("Invalid repeated-frame camera.")
        camera = event["camera"]
        i = names.index(camera)
        r, end = event.get("source_row"), event.get("missing_slot")
        offset = timing["cameras"][camera].get("applied_offset_rows")
        if (
            type(r) is not int
            or type(end) is not int
            or type(offset) is not int
            or not 0 < r <= end < n
            or r <= ends[i]
            or event.get("duplicate_of") != r - 1
            or type(event.get("frame_index")) is not int
            or event["frame_index"] < 0
            or event.get("pixels_verified") is not True
            or (r < end and timing.get("requested") is not True)
        ):
            raise ValueError("Invalid or unverified repeated frame.")
        start, stop = np.clip([r - offset, end + 1 - offset], 0, n)
        if event.get("output_start") != start or event.get("output_stop") != stop:
            raise ValueError("Repeated frame and output range disagree.")
        available = timing["cameras"][camera].get("frame_id_available")
        bad = timing["cameras"][camera].get("frame_id_issue_source_ranges", [])
        if not any(a <= r and end < b for a, b in bad):
            raise ValueError("Repeated source interval missing from frame_id QC.")
        if available != ("frame_id" in event) or (
            available and (type(event["frame_id"]) is not int or event["frame_id"] < 0)
        ):
            raise ValueError("Missing or invalid repeated trigger evidence.")
        # A shared skipped trigger can interrupt a delay. The crossing image
        # is excluded, with ordinary delayed steps on either side of the gap.
        gaps = event.get("gap_missing_slots", [])
        rows = event.get("gap_source_rows", [])
        if (
            not isinstance(gaps, list) or not isinstance(rows, list)
            or (gaps and not available)
            or any(type(s) is not int or not r < s < end - 1 for s in gaps)
            or any(b <= a + 1 for a, b in zip(gaps, gaps[1:]))
            or any(type(row) is not int for row in rows)
            or rows != [s + 1 for s in gaps]
        ):
            raise ValueError(f"Invalid shared gap evidence for {camera} repeat at source row {r}.")
        if camera == ref and available:
            if "frame_id" not in h5 or not np.all(
                h5["frame_id"][r - 1 : r + 1] == event["frame_id"]
            ):
                raise ValueError("Repeated reference frame and trigger disagree.")
            steps = 1 + np.isin(np.arange(r, end), gaps)
            if not np.array_equal(np.diff(h5["frame_id"][r : end + 1]), steps):
                raise ValueError(f"Delayed reference triggers disagree with reported gaps at source rows {r}–{end}.")
        ends[i] = end
        raw[i, r] = True
        affected[r] = True
        affected[start:stop] = True
        slots[i, r:end] += 1
        slots[i, gaps] = -1
        slots[i, end] = -1
    return slots, raw, affected


def repeat_columns(h5, metadata, n):
    """Return independently validated camera maps and nullable flags for both trajectories."""
    timing = metadata.get("time_alignment", {})
    qc = timing.get("repeated_frames")
    keys = ("source_frame_repeated", "repeated_frame_affected", "aligned_camera_count")
    if qc is None and not any(k in h5 for k in keys):
        return None, {k: pa.nulls(n, dtype) for k, dtype in FIELDS.items()}
    if (
        not isinstance(qc, dict)
        or qc.get("schema") != 1
        or not isinstance(qc.get("events"), list)
        or (qc.get("source_mask_dataset"), qc.get("flag_dataset"), qc.get("count_dataset")) != keys
        or not all(k in h5 for k in (*keys, "source_row", "source_frame_id"))
        or not isinstance(timing.get("frame_id_qc"), dict)
    ):
        raise ValueError("Missing paired repeated-frame QC evidence.")
    events = qc["events"]
    if events and (
        timing["frame_id_qc"].get("mode") != "relaxed"
        or timing["frame_id_qc"].get("status") not in ("missing", "unreliable")
        or metadata.get("registration_qc", {}).get("status") != "pass"
        or timing.get("status") not in ("applied", "within_tolerance", "not_requested")
    ):
        raise ValueError("Repeated frames require relaxed trigger QC and passing alignment.")
    if events:
        skew, limit = qc.get("max_pairwise_skew_ms"), timing.get("max_skew_ms")
        if (
            type(skew) not in (int, float)
            or type(limit) not in (int, float)
            or not 0 <= skew <= limit < np.inf
        ):
            raise ValueError("Missing or excessive residual skew for recovered frames.")
    names = list(h5["source_row"].attrs.get("cameras", []))
    ref = metadata["reference_camera"]
    maps = h5["source_row"][:]
    if (
        not names
        or len(set(names)) != len(names)
        or set(names) != set(timing.get("cameras", {}))
        or names != timing.get("source_cameras")
        or names != metadata.get("cameras")
        or ref not in names
        or timing.get("reference_camera") != ref
        or h5[keys[0]].attrs.get("reference_camera") != ref
        or list(h5[keys[0]].attrs.get("cameras", [])) != names
        or list(h5["source_frame_id"].attrs.get("cameras", [])) != names
        or maps.shape != (len(names), n)
        or maps.dtype.kind != "i"
        or h5["source_frame_id"].shape != maps.shape
    ):
        raise ValueError("Camera names or row shapes disagree with repeated-frame QC.")
    slots, raw, affected = _project_events(qc, timing, names, n, h5)
    flags = h5[keys[1]]
    counts = np.sum(maps >= 0, axis=0)
    if (
        h5[keys[0]].dtype.kind != "b"
        or not np.array_equal(raw, h5[keys[0]][:])
        or flags.dtype.kind != "b"
        or not np.array_equal(affected, flags[:])
        or h5[keys[2]].dtype.kind not in "iu"
        or not np.array_equal(counts, h5[keys[2]][:])
    ):
        raise ValueError("Repeated-frame masks or camera counts disagree with the source map.")

    moved = np.zeros_like(raw)
    for i, name in enumerate(names):
        info = timing["cameras"][name]
        offset = info.get("applied_offset_rows")
        if type(offset) is not int or abs(offset) >= n or (name == ref and offset != 0):
            raise ValueError("Invalid nominal offset for repeated-frame QC.")
        nominal = np.arange(n) + offset
        expected = slots[i, nominal.clip(0, n - 1)]
        outside = (nominal < 0) | (nominal >= n)
        expected[outside] = -1
        missing = maps[i] < 0
        if offset:
            # A shifted view can also be withheld at a timing break or boundary.
            expected[missing] = -1
        if (
            not np.array_equal(expected, maps[i])
            or info.get("withheld_rows") != int(missing.sum())
            or info.get("withheld_output_ranges", []) != _ranges(missing)
            or np.any(raw[i, maps[i, ~missing]])
            or np.any(np.diff(maps[i, ~missing]) <= 0)
        ):
            raise ValueError("Repeated frames or unavailable observations in source_row.")
        moved[i] = ~missing & (maps[i] != nominal)
        if info.get("reassigned_rows", 0) != int(moved[i].sum()) or (
            events and info.get("matched_rows") != int((~missing).sum())
        ):
            raise ValueError("Incorrect number of reassigned frames.")
        if events and missing.any():
            scores = h5["merged_keypoints_confidence"]
            if (
                scores.ndim != 3
                or scores.shape[0] != n
                or scores.shape[2] != len(names)
                or np.isfinite(scores[:, :, i][missing]).any()
            ):
                raise ValueError("Excluded camera retains keypoint confidence.")
            if "proj_point_conf" in h5:
                projected = h5["proj_point_conf"]
                if (
                    projected.shape != (len(names), n, scores.shape[1])
                    or np.isfinite(projected[i][missing]).any()
                ):
                    raise ValueError("Excluded camera retains projected confidence.")
    empty = counts == 0
    summary = dict(
        status="excluded" if events else "clean",
        event_count=len(events),
        affected_rows=int(affected.sum()),
        reassigned_observations=int(moved.sum()),
        no_aligned_view_rows=int(empty.sum()),
    )
    if any(
        type(qc.get(k)) is not type(v) or qc[k] != v or flags.attrs.get(k) != v
        for k, v in summary.items()
    ):
        raise ValueError("Inconsistent repeated-frame summary.")
    i = names.index(ref)
    ids = h5["source_frame_id"][i]
    return dict(zip(names, maps)), {
        "repeated_frame_status": pa.repeat(pa.scalar(summary["status"], pa.string()), n),
        "repeated_frame_count": pa.repeat(pa.scalar(len(events), pa.int64()), n),
        "repeated_frame_detected": pa.array(raw.any(axis=0)),
        "repeated_frame_affected": pa.array(affected),
        "repeated_frame_cameras": _camera_lists(names, raw),
        "reassigned_cameras": _camera_lists(names, moved),
        "excluded_cameras": _camera_lists(names, maps < 0),
        "aligned_camera_count": pa.array(counts, pa.int32()),
        "no_aligned_views": pa.array(empty),
        "reference_source_row": pa.array(maps[i], pa.int64(), mask=maps[i] < 0),
        "reference_source_frame_id": pa.array(ids, pa.int64(), mask=ids < 0),
    }
