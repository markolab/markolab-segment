"""Exercise the HDF5 import through the merge CLI and the fitting data loader."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from click.testing import CliRunner
import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tifffile
import toml

from markolab_segment.cli import merge_cli
from markolab_segment.cable_repair import repair_cable_pose
from markolab_segment.denoise import denoise_pose, reconstruct_pose
from markolab_segment.kpmoseq import ANTERIOR, BODY_PARTS, POSTERIOR, _prepare_recordings
from markolab_segment.merge import merge_keypoints


class MergeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.output = self.root / "merged.parquet"

    def recording(self, name, parts, *, embedded=True, times=None):
        session = self.root / name
        source = session / "_proc" / "keypoints" / "merged_keypoints.h5"
        source.parent.mkdir(parents=True)
        background = session / "_bground"
        background.mkdir()
        tifffile.imwrite(background / "ref.tiff", np.array([[800, 1600]], dtype="uint16"))
        if times is None:
            times = np.r_[np.arange(6), np.arange(8, 14)] / 100 + 10
        with h5py.File(source, "w") as h5:
            h5["roi"] = [[1, 0]]
            xyz = np.zeros((len(times), len(parts), 3), dtype="float32")
            xyz[:, :, 2] = 195 + np.arange(len(parts))
            h5["merged_keypoints_smooth"] = xyz
            scores = np.full((*xyz.shape[:2], 2), .6, dtype="float32")
            scores[0, 0] = [np.nan, 1.1]
            scores[1, 0] = np.nan
            h5["merged_keypoints_confidence"] = scores
            if embedded:
                h5["device_timestamp_ref"] = times
            else:
                pd.DataFrame({"device_timestamp_ref": times}).to_csv(
                    source.parent.parent / "timestamps.txt", index=False)
        with source.with_suffix(".toml").open("w") as stream:
            toml.dump({
                "start_time": "2026-01-01T12:00:00", "reference_camera": "ref",
                "camera_parameters": {"zscale": 4}, "user_input": {"subject": name, "session": "veh"},
                "kpoints": {"node_mapping": {part: i for i, part in enumerate(parts)}},
            }, stream)
        return source

    def merge(self, *sources):
        return CliRunner().invoke(merge_cli, [*map(str, sources), "-o", str(self.output)])

    def paired(self, name="paired"):
        source = self.recording(name, ["ear", "hip"])
        ids = np.r_[np.arange(6), np.arange(8, 14)] + 2**35
        with h5py.File(source, "r+") as h5:
            conservative = h5["merged_keypoints_smooth"][...]
            conservative[3, 0, 2] += 2
            h5["merged_keypoints_conservative"] = conservative
            h5["frame_id"] = ids
            h5["frame_id"].attrs["camera"] = "ref"
            h5["source_frame_id"] = np.stack([np.r_[ids[4:], [-1] * 4], ids])
            h5["source_frame_id"].attrs["cameras"] = ["other", "ref"]
        with source.with_suffix(".toml").open("a") as stream:
            toml.dump({
                "time_alignment": {"reference_camera": "ref", "applied": True, "camera": "other",
                                   "status": "applied", "frame_id_preserved": True,
                                   "cameras": {"other": {"applied_offset_rows": 4}}},
                "registration_qc": {"status": "pass"},
            }, stream)
        return source, ids

    def test_select_paired_trajectory_preserves_gapped_reference_ids(self):
        source, ids = self.paired()
        result = self.merge(source)
        self.assertEqual(result.exit_code, 0, result.output)
        original = pd.read_parquet(self.output)
        self.output = self.root / "conservative.parquet"
        result = self.merge("--trajectory", "conservative", source)
        self.assertEqual(result.exit_code, 0, result.output)
        corrected = pd.read_parquet(self.output)
        self.assertEqual(original.frame_id.dtype, np.int64)
        np.testing.assert_array_equal(original.frame_id, ids)
        self.assertTrue(original.keypoint_trajectory.eq("original").all())
        self.assertTrue(corrected.keypoint_trajectory.eq("conservative").all())
        self.assertEqual(original.ear_z_mm[3], 5.)
        self.assertEqual(corrected.ear_z_mm[3], 3.)
        self.assertTrue(corrected.time_shift_camera.eq("other").all())
        self.assertTrue(corrected.time_shift_rows.eq(4).all())
        self.assertTrue(corrected.reference_camera.eq("ref").all())
        self.assertTrue(corrected.time_shift_ms.isna().all())
        self.assertTrue(corrected.observation_shift_ms.isna().all())
        np.testing.assert_array_equal(corrected.shifted_camera_frame_id[:8], ids[4:])
        self.assertTrue(corrected.shifted_camera_frame_id[8:].isna().all())
        self.assertTrue(corrected.registration_status.eq("pass").all())
        self.assertTrue(corrected.time_alignment_status.eq("applied").all())
        original.loc[3, "ear_z_mm"] = 3.
        pd.testing.assert_frame_equal(original.drop(columns="keypoint_trajectory"),
                                      corrected.drop(columns="keypoint_trajectory"))
        keys, *_ = _prepare_recordings(self.output, bodyparts=("ear", "hip"), stride=1,
                                       min_segment_frames=5, skip_start_seconds=0)
        pd.testing.assert_frame_equal(keys, corrected[["session_uuid", "timestamp"]])

    def test_legacy_rows_have_null_ids_and_no_silent_fallback(self):
        source, ids = self.paired("a")
        legacy = self.recording("b", ["ear", "hip"])
        result = self.merge(source, legacy)
        self.assertEqual(result.exit_code, 0, result.output)
        data = pq.read_table(self.output)
        self.assertEqual(data["frame_id"].to_pylist(), [*ids, *[None]*12])
        self.assertEqual(data["time_shift_rows"].null_count, 12)
        self.assertEqual(data["time_shift_ms"].null_count, 24)
        self.assertEqual(data["shifted_camera_frame_id"].to_pylist(), [*ids[4:], *[None]*16])
        self.output = self.root / "mixed.parquet"
        result = self.merge("--trajectory", "conservative", source, legacy)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("merged_keypoints_conservative", result.output)
        self.assertFalse(self.output.exists())

    def test_registration_decisions_survive_both_trajectory_exports(self):
        issues = ["offset 30 mm", "median error 43.5 px, 30.2 mm"]
        cases = [
            ("a", {"status": "pass", "transform_source": "session_fit", "refit_attempted": False}),
            ("b", {"status": "pass", "transform_source": "supplied", "refit_attempted": False,
                   "supplied_file": "/source dir/kept rig.toml", "supplied_issues": []}),
            ("c", {"status": "pass", "transform_source": "session_fit", "refit_attempted": True,
                   "supplied_file": r"C:\input\rejected.toml", "supplied_issues": issues}),
        ]
        sources = []
        for name, qc in cases:
            source, ids = self.paired(name)
            sidecar = source.with_suffix(".toml")
            meta = toml.load(sidecar)
            meta["registration_qc"] = qc
            sidecar.write_text(toml.dumps(meta))
            sources.append(source)
        snapshots = {p: p.read_bytes() for s in sources for p in (s, s.with_suffix(".toml"))}
        for trajectory in ("original", "conservative"):
            with self.subTest(trajectory=trajectory):
                self.output = self.root / f"{trajectory}.parquet"
                result = self.merge("--trajectory", trajectory, *sources)
                self.assertEqual(result.exit_code, 0, result.output)
                table = pq.read_table(self.output)
                self.assertEqual(table["registration_refit_attempted"].type, pa.bool_())
                self.assertEqual(table["registration_supplied_issues"].type, pa.list_(pa.string()))
                for column, values in (
                    ("registration_status", ["pass"] * 3),
                    ("registration_transform_source", ["session_fit", "supplied", "session_fit"]),
                    ("registration_refit_attempted", [False, False, True]),
                    ("registration_supplied_file", [None, "kept rig.toml", "rejected.toml"]),
                    ("registration_supplied_issues", [None, [], issues]),
                ):
                    self.assertEqual(table[column].to_pylist(), [v for v in values for _ in ids])
                np.testing.assert_array_equal(table["frame_id"].to_numpy(), np.tile(ids, 3))
                keys, *_ = _prepare_recordings(self.output, bodyparts=("ear", "hip"), stride=1,
                                               min_segment_frames=5, skip_start_seconds=0)
                self.assertEqual(len(keys), 3 * len(ids))
        for path, content in snapshots.items():
            self.assertEqual(path.read_bytes(), content)

    def test_legacy_registration_fields_are_nullable_in_mixed_exports(self):
        legacy = self.recording("a", ["ear", "hip"])
        partial, ids = self.paired("b")
        current, _ = self.paired("c")
        for source, additions in (
            (partial, {"transform_source": "session_fit"}),
            (current, {"transform_source": "supplied", "refit_attempted": False,
                       "supplied_file": "rig.toml"}),
        ):
            sidecar = source.with_suffix(".toml")
            meta = toml.load(sidecar)
            meta["registration_qc"].update(additions)
            sidecar.write_text(toml.dumps(meta))
        result = self.merge(legacy, partial, current)
        self.assertEqual(result.exit_code, 0, result.output)
        table = pq.read_table(self.output)
        n = len(ids)
        self.assertEqual(table["registration_status"].to_pylist(), [None]*n + ["pass"]*(2*n))
        self.assertEqual(table["registration_transform_source"].to_pylist(),
                         [None]*n + ["session_fit"]*n + ["supplied"]*n)
        self.assertEqual(table["registration_refit_attempted"].to_pylist(), [None]*(2*n) + [False]*n)
        self.assertEqual(table["registration_supplied_file"].to_pylist(), [None]*(2*n) + ["rig.toml"]*n)
        self.assertEqual(table["registration_supplied_issues"].null_count, 3*n)
        self.assertEqual(table["registration_supplied_issues"].type, pa.list_(pa.string()))

    def test_malformed_registration_provenance_does_not_publish_partial_output(self):
        first, _ = self.paired("a")
        source, _ = self.paired("b")
        sidecar = source.with_suffix(".toml")
        meta = toml.load(sidecar)
        for bad in ("invalid", {"transform_source": 3}, {"refit_attempted": "false"},
                    {"supplied_file": 3}, {"supplied_issues": "bad"}, {"supplied_issues": [1]},
                    {"transform_source": "supplied", "refit_attempted": True},
                    {"refit_attempted": False, "supplied_issues": ["bad transform"]}):
            with self.subTest(bad=bad):
                meta["registration_qc"] = bad
                sidecar.write_text(toml.dumps(meta))
                result = self.merge(first, source)
                self.assertNotEqual(result.exit_code, 0)
                self.assertIn("registration_qc", result.output)
                self.assertFalse(self.output.exists())

    def test_no_shift_and_nested_frame_ids(self):
        source = self.recording("a", ["ear", "hip"])
        with h5py.File(source, "r+") as h5:
            h5["index/frame_id"] = np.arange(12, dtype=np.uint64) + 11
        with source.with_suffix(".toml").open("a") as stream:
            toml.dump({"time_alignment": {"applied": False, "status": "declined"}}, stream)
        result = self.merge(source)
        self.assertEqual(result.exit_code, 0, result.output)
        frames = pd.read_parquet(self.output)
        np.testing.assert_array_equal(frames.frame_id, np.arange(12) + 11)
        self.assertTrue(frames.time_shift_camera.isna().all())
        self.assertTrue(frames.time_shift_rows.eq(0).all())
        self.assertTrue(frames.time_shift_ms.eq(0).all())
        self.assertTrue(frames.observation_shift_ms.eq(0).all())
        self.assertTrue(frames.median_skew_after_ms.isna().all())
        self.assertTrue(frames.shifted_camera_frame_id.isna().all())
        self.assertTrue(frames.time_alignment_status.eq("declined").all())

    def test_milliseconds_are_signed_and_camera_triggers_remain_separate(self):
        for shift in (4, -4):
            with self.subTest(shift=shift):
                source, ids = self.paired(f"shift{shift}")
                meta = toml.load(source.with_suffix(".toml"))
                timing = meta["time_alignment"]
                timing.update(reference_shift_ms=0, reference_clock_unchanged=True,
                              median_interval_ms=10.02, rows=len(ids))
                timing["cameras"]["other"].update(
                    applied_offset_rows=shift, nominal_offset_ms=shift * 10.02,
                    observation_shift_ms=-shift * 10.01, median_skew_ms=1.2 - shift * 10.01,
                    median_skew_after_ms=1.2, withheld_rows=abs(shift) + 1)
                source.with_suffix(".toml").write_text(toml.dumps(meta))
                rows = np.arange(len(ids))
                orig = rows + shift
                missing = (orig < 0) | (orig >= len(ids)) | (rows == 5)
                triggers = ids + 2**54
                with h5py.File(source, "r+") as h5:
                    h5["source_frame_id"][0] = np.where(missing, -1, triggers[orig.clip(0, len(ids) - 1)])
                    h5["source_row"] = np.stack([rows, np.where(missing, -1, orig)])
                    h5["source_row"].attrs["cameras"] = ["ref", "other"]
                self.output = self.root / f"shift{shift}.parquet"
                result = self.merge(source)
                self.assertEqual(result.exit_code, 0, result.output)
                table = pq.read_table(self.output)
                self.assertEqual(table["frame_id"].to_pylist(), ids.tolist())
                self.assertEqual(table["shifted_camera_frame_id"].to_pylist(),
                                 [None if bad else int(triggers[r]) for bad, r in zip(missing, orig)])
                self.assertEqual(table["time_shift_ms"].to_pylist(), [10.02 * shift] * len(ids))
                self.assertEqual(table["observation_shift_ms"].to_pylist(), [-10.01 * shift] * len(ids))
                self.assertEqual(table["median_skew_before_ms"][0].as_py(), 1.2 - 10.01 * shift)
                self.assertEqual(table["median_skew_after_ms"][0].as_py(), 1.2)

    def test_inconsistent_timing_fails_before_publication(self):
        source, _ = self.paired()
        metadata = source.with_suffix(".toml")
        original = metadata.read_text()
        for root, camera, message in (
            ({"reference_shift_ms": 40}, {}, "reference clock"),
            ({"reference_clock_unchanged": False}, {}, "reference clock"),
            ({"status": "declined"}, {}, "applied flag"),
            ({"rows": 9}, {}, "row counts"),
            ({}, {"observation_shift_ms": 40}, "signed shifts"),
            ({}, {"median_skew_after_ms": float("inf")}, "milliseconds"),
            ({"median_interval_ms": 10.0}, {"nominal_offset_ms": 50}, "frame period"),
            ({}, {"withheld_rows": 0}, "withheld row count"),
        ):
            with self.subTest(message=message):
                meta = toml.loads(original)
                meta["time_alignment"].update(root)
                meta["time_alignment"]["cameras"]["other"].update(camera)
                metadata.write_text(toml.dumps(meta))
                self.assertIn(message, self.merge(source).output)
                self.assertFalse(self.output.exists())
        metadata.write_text(original)
        with h5py.File(source, "r+") as h5:
            h5["source_row"] = np.stack([np.arange(12) + 1, np.arange(12)])
            h5["source_row"].attrs["cameras"] = ["ref", "other"]
        self.assertIn("Reference source_row", self.merge(source).output)
        self.assertFalse(self.output.exists())
        with h5py.File(source, "r+") as h5:
            h5["source_row"][0] = np.arange(12)
        self.assertIn("source_row and applied camera offset disagree", self.merge(source).output)
        self.assertFalse(self.output.exists())

    def test_invalid_frame_ids_and_camera_are_rejected(self):
        source, ids = self.paired()
        with h5py.File(source, "r+") as h5:
            del h5["frame_id"]
        for values in (None, ids[:-1], ids.astype(float), ids[:, None], ids[::-1],
                       ids - ids[-1], np.zeros(12, int), ids + 1, np.arange(12, dtype=np.uint64) + 2**63):
            with self.subTest(values=values):
                with h5py.File(source, "r+") as h5:
                    if "frame_id" in h5:
                        del h5["frame_id"]
                    if values is not None:
                        h5["frame_id"] = values
                result = self.merge("--trajectory", "conservative", source)
                self.assertNotEqual(result.exit_code, 0)
                self.assertIn("frame_id", result.output)
                self.assertFalse(self.output.exists())
        with h5py.File(source, "r+") as h5:
            del h5["frame_id"]
            h5["frame_id"] = ids
            h5["frame_id"].attrs["camera"] = "other"
        self.assertIn("different reference camera", self.merge(source).output)

    def test_shape_mismatch_is_only_an_error_for_selected_trajectory(self):
        source, _ = self.paired()
        with h5py.File(source, "r+") as h5:
            del h5["merged_keypoints_conservative"]
            h5["merged_keypoints_conservative"] = np.zeros((11, 2, 3))
        self.assertIn("identical shapes", self.merge("--trajectory", "conservative", source).output)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.merge(source).exit_code, 0)

    def test_only_v1_in_versioned_directories(self):
        good = self.recording("_kpoints_v1_3d", ["ear", "hip"])
        for name in ("v0", "_kpoints_v0_3d", "_keypoints_v0"):
            old = self.root / name / "merged_keypoints.h5"
            old.parent.mkdir()
            old.touch()
            self.assertIn("Use v1", self.merge(old).output)
        result = self.merge(self.root)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(pd.read_parquet(self.output).source_file.unique().tolist(), [str(good)])

    def test_default_output_in_working_directory(self):
        source = self.recording("a", ["ear", "hip"])
        runner = CliRunner()
        output = Path("_kpms/kinematics_dataframe.parquet")
        for directory_exists in (False, True):
            with self.subTest(directory_exists=directory_exists), runner.isolated_filesystem():
                if directory_exists:
                    output.parent.mkdir()
                result = runner.invoke(merge_cli, [str(source)])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(result.stdout.splitlines()[-1], str(output))
                self.assertEqual(pq.ParquetFile(output).metadata.num_rows, 12)

    def test_no_sources_discovers_and_logs_nested_recordings(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            self.root = Path.cwd()
            first = self.recording("a", ["ear", "hip"])
            second = self.recording("group/b", ["ear", "hip"])
            Path("unrelated.h5").touch()
            result = runner.invoke(merge_cli, [])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn(f"Input file: {first}", result.output)
            self.assertIn(f"Input file: {second}", result.output)
            self.assertIn("Saved 24 rows from 2 recordings", result.output)
            frames = pd.read_parquet("_kpms/kinematics_dataframe.parquet", columns=["source_file"])
            self.assertEqual(frames.source_file.value_counts().to_dict(), {str(first): 12, str(second): 12})

    def test_no_sources_in_empty_directory(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            result = runner.invoke(merge_cli, [])
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn(f"No merged_keypoints.h5 files found under {Path.cwd()}", result.output)
            self.assertFalse(Path("_kpms").exists())

    def test_merge_uses_each_recordings_mapping_clock_and_floor(self):
        source = self.recording("a", ["ear", "hip"])
        self.recording("b", ["hip", "ear"], embedded=False)
        result = self.merge(self.root, source)
        self.assertEqual(result.exit_code, 0, result.output)
        frames = pd.read_parquet(self.output)
        self.assertEqual(frames.groupby("session_uuid").size().tolist(), [12, 12])
        np.testing.assert_array_equal(frames["ear_z_mm"], [5.] * 12 + [4.] * 12)
        np.testing.assert_allclose(frames.groupby("subject").timestamp.first(), 0)
        np.testing.assert_allclose(frames.groupby("subject").timestamp.last(), .13)
        self.assertAlmostEqual(frames.ear_confidence[0], 1.1)
        self.assertTrue(np.isnan(frames.ear_confidence[1]))
        _, segments, *_ = _prepare_recordings(self.output, bodyparts=("ear", "hip"),
                                              stride=1, min_segment_frames=5, skip_start_seconds=0)
        self.assertEqual(len(segments), 2)

    def test_bad_later_input_does_not_publish_partial_output(self):
        first = self.recording("a", ["ear", "hip"])
        second = self.recording("b", ["ear", "hip"])
        with h5py.File(second, "r+") as h5:
            h5["device_timestamp_ref"][1] = h5["device_timestamp_ref"][0]
        result = self.merge(first, second)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn(str(second), result.output)
        self.assertIn("timestamp", result.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.merge(first).exit_code, 0)
        old = self.output.read_bytes()
        result = self.merge(first, second, "--overwrite")
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("timestamp", result.output)
        self.assertEqual(self.output.read_bytes(), old)

    def test_overwrite_requires_opt_in_and_publishes_a_complete_new_file(self):
        source, ids = self.paired()
        self.assertEqual(self.merge(source).exit_code, 0)
        old = self.output.read_bytes()
        rejected = self.merge(source, "--trajectory", "conservative")
        self.assertNotEqual(rejected.exit_code, 0)
        self.assertIn("--overwrite", rejected.output)
        self.assertEqual(self.output.read_bytes(), old)
        replace = Path.replace
        published = []

        def publish(staged, target):
            self.assertEqual(target, self.output)
            self.assertEqual(staged.parent.parent, self.output.parent)
            self.assertEqual(target.read_bytes(), old)
            self.assertEqual(pq.read_metadata(staged).num_rows, len(ids))
            published.append(target)
            return replace(staged, target)

        with patch.object(Path, "replace", publish):
            result = self.merge(source, "--trajectory", "conservative", "--overwrite")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(published, [self.output])
        data = pq.read_table(self.output)
        self.assertEqual(data["keypoint_trajectory"].to_pylist(), ["conservative"] * len(ids))
        np.testing.assert_array_equal(data["frame_id"].to_numpy(), ids)

    def test_overwrite_can_create_a_new_file_and_python_default_is_exclusive(self):
        source, _ = self.paired()
        self.output = self.root / "new dir" / "out.pq"
        self.assertEqual(self.merge(source, "--overwrite").exit_code, 0)
        with self.assertRaises(FileExistsError):
            merge_keypoints([source], self.output)
        with self.assertRaisesRegex(TypeError, "boolean"):
            merge_keypoints([source], self.output, overwrite="false")
        self.assertEqual(merge_keypoints([source], self.output, overwrite=True), self.output)

    def test_overwrite_preserves_output_on_footer_or_rename_failure(self):
        source, _ = self.paired()
        self.output.write_bytes(b"previous output")
        original_files = set(self.root.iterdir())
        with patch("markolab_segment.merge.read_metadata") as footer:
            footer.return_value.num_rows = 1
            result = self.merge(source, "--overwrite")
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn("Incomplete staged Parquet", result.output)
        self.assertEqual(self.output.read_bytes(), b"previous output")
        with patch.object(Path, "replace", side_effect=OSError("rename failed")):
            result = self.merge(source, "--overwrite")
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn("rename failed", result.output)
        self.assertEqual(self.output.read_bytes(), b"previous output")
        self.assertEqual(set(self.root.iterdir()), original_files)

    def test_overwrite_protects_recordings_and_sidecars(self):
        source, _ = self.paired()
        avi = source.parent.parent / "ref.avi"
        avi.write_bytes(b"video")
        for target in (source, source.with_suffix(".toml"), avi):
            with self.subTest(target=target):
                self.output = target
                before = target.read_bytes()
                result = self.merge(source, "--overwrite")
                self.assertNotEqual(result.exit_code, 0)
                self.assertIn(".parquet", result.output)
                self.assertEqual(target.read_bytes(), before)
        self.output = source.rename(source.with_suffix(".parquet"))
        self.assertIn("also a source", self.merge(self.output, "--overwrite").output)

    def test_overwrite_refuses_symlink(self):
        source, _ = self.paired()
        try:
            self.output.symlink_to(source)
        except OSError as exc:
            self.skipTest(f"Symlink support unavailable: {exc}")
        old = source.read_bytes()
        result = self.merge(source, "--overwrite")
        self.assertNotEqual(result.exit_code, 0)
        self.assertTrue(self.output.is_symlink())
        self.assertEqual(source.read_bytes(), old)

    def test_all_frame_reconstruction_scales_scores_and_preserves_camera_scores(self):
        parts = ["left_ear", *POSTERIOR, *ANTERIOR]
        source = self.recording("cable", parts, times=10 + np.arange(12) / 100)
        with h5py.File(source, "r+") as h5:
            xyz = h5["merged_keypoints_smooth"]
            xyz[:, :, 0] = np.arange(12)[:, None] + [22, 0, 0, 18, 18]
            xyz[5, 0, 2] = 100  # Cable briefly appears 95 mm above the ear.
            xyz[6:8, 1, :] = np.nan
            h5["merged_keypoints_confidence"][6:8, 1, :] = .05
        self.assertEqual(self.merge(source).exit_code, 0)
        original = pd.read_parquet(self.output)
        self.assertEqual(original.left_ear_z_mm[5], 100)
        self.assertTrue(original.left_hip_z_mm[6:8].isna().all())

        self.output = self.root / "denoised.parquet"
        result = self.merge("--denoise", "--no-detect-outliers", "--reconstruction-confidence-factor", .25, source)
        self.assertEqual(result.exit_code, 0, result.output)
        denoised = pd.read_parquet(self.output)
        np.testing.assert_allclose(denoised.left_ear_z_mm, 5)
        np.testing.assert_allclose(denoised.left_hip_z_mm, 4)
        np.testing.assert_allclose(denoised.left_hip_x_mm, np.arange(12), atol=1e-5)
        keys = ["session_uuid", "timestamp"]
        pd.testing.assert_frame_equal(denoised[keys], original[keys])
        for part in parts:
            self.assertTrue(denoised[f"{part}_reconstructed"].all())
            np.testing.assert_array_equal(denoised[f"{part}_confidence_raw"], original[f"{part}_confidence"])
            np.testing.assert_array_equal(denoised[f"{part}_confidence"], original[f"{part}_confidence"] * .25)
        self.assertEqual(pq.read_schema(self.output).metadata[b"reconstruction_confidence_factor"], b"0.25")

    def test_denoise_short_recordings_with_wholly_missing_coordinates(self):
        mapping = {p: i for i, p in enumerate((*ANTERIOR, *POSTERIOR))}
        for length in (1, 2, 4, 8):
            with self.subTest(length=length):
                xyz = np.full((length, len(mapping), 3), np.nan)
                xyz[:, 0, 0] = 3
                pose = denoise_pose(xyz, np.ones(xyz.shape[:2]), np.arange(length)/100, mapping,
                                    n_pcs=5, detect_outliers=False)
                self.assertTrue(np.isnan(pose).all())

    def test_interpolate_only_bracketed_gaps_in_device_time(self):
        parts = [*ANTERIOR, *POSTERIOR, "snout"]
        mapping = {part: i for i, part in enumerate(parts)}
        times = np.cumsum(np.resize([.008, .011, .012], 60))
        times[30:] += .4
        xyz = np.zeros((len(times), len(parts), 3))
        xyz[:, :2, 0] = 20
        xyz[:, -1] = times[:, None] * [3, 5, -8]
        original = xyz.copy()
        scores = np.ones(xyz.shape[:2])
        for gap in (slice(0, 2), slice(8, 13), slice(17, 23), slice(29, 31), slice(58, 60)):
            scores[gap, -1] = .1
            xyz[gap, -1] = 1000
        xyz[10, -1, 2] = np.nan
        for selective in (True, False):
            with self.subTest(selective=selective):
                pose, repaired = reconstruct_pose(xyz, scores, times, mapping, n_pcs=5,
                                                  detect_outliers=selective)
                np.testing.assert_allclose(pose[8:13, -1], original[8:13, -1])
                self.assertTrue(repaired[8:13, -1].all())
                for gap in (slice(0, 2), slice(17, 23), slice(29, 31), slice(58, 60)):
                    self.assertTrue(np.isnan(pose[gap, -1]).all())
                    self.assertFalse(repaired[gap, -1].any())

    def test_pca_uses_visible_landmarks_on_incomplete_frames(self):
        parts = [*ANTERIOR, *POSTERIOR, "left_ear", "snout", "tail_tip"]
        mapping = {part: i for i, part in enumerate(parts)}
        times = np.arange(240) / 100
        xyz = np.zeros((len(times), len(parts), 3))
        xyz[:, :2, 0] = 20
        signal = 8 * np.sin(times * 4)
        xyz[:, 4:, 2] = signal[:, None] * [1, 2, 3]
        scores = np.ones(xyz.shape[:2])
        # One shoulder is never tracked. The ear overlaps each of the partially
        # observed snout and tail, so all three can still train a shared mode.
        scores[:, 0] = .1
        scores[:120, -1] = .1
        scores[120:, -2] = .1
        pose, repaired = reconstruct_pose(xyz, scores, times, mapping, n_pcs=1, detect_outliers=False)
        xyz[scores < .5] = -1e6
        alternate, mask = reconstruct_pose(xyz, scores, times, mapping, n_pcs=1, detect_outliers=False)
        np.testing.assert_array_equal(repaired, mask)
        np.testing.assert_allclose(pose, alternate, equal_nan=True)
        self.assertTrue(np.isnan(pose[:, 0]).all())
        for part, rows, scale in ((4, slice(10, 230), 1), (5, slice(10, 110), 2), (6, slice(130, 230), 3)):
            self.assertTrue(repaired[rows, part].all())
            np.testing.assert_allclose(pose[rows, part, 2], signal[rows] * scale, atol=.15)

    def test_flagged_shoulders_can_be_reconstructed_from_the_visible_torso(self):
        mapping = {part: i for i, part in enumerate(BODY_PARTS)}
        t = np.arange(180) / 100
        xyz = np.zeros((len(t), len(mapping), 3))
        offsets = {"back_bottom": (2, 0), "back_middle_lower": (7, 0), "back_middle_upper": (12, 0),
                   "back_top": (17, 0), "left_hip": (0, 4), "right_hip": (0, -4),
                   "left_shoulder": (20, 4), "right_shoulder": (20, -4),
                   "left_ear": (25, 3), "right_ear": (25, -3)}
        for part, (x, y) in offsets.items():
            xyz[:, mapping[part], 0] = x * np.cos(t) - y * np.sin(t) + 8 * t
            xyz[:, mapping[part], 1] = x * np.sin(t) + y * np.cos(t)
        ids = [mapping[p] for p in ANTERIOR]
        for height in (40, 100):
            corrupted = xyz.copy()
            corrupted[80:92, ids] += [5, -3, height]
            pose, repaired = reconstruct_pose(corrupted, np.ones(xyz.shape[:2]), t, mapping,
                                              n_pcs=5, detect_outliers=True)
            self.assertTrue(repaired[80:92, ids].all())
            np.testing.assert_allclose(pose[80:92, ids], xyz[80:92, ids], atol=.01)

    def test_no_reconstruction_keeps_the_camera_score(self):
        parts = [*ANTERIOR, *POSTERIOR, "snout"]
        source = self.recording("stationary", parts)
        with h5py.File(source, "r+") as h5:
            h5["merged_keypoints_smooth"][:, -1] = np.nan
            h5["merged_keypoints_confidence"][1, 0] = .6
        for mode in ("--detect-outliers", "--no-detect-outliers"):
            self.output = self.root / f"{mode}.parquet"
            result = self.merge("--denoise", mode, "--reconstruction-confidence-factor", 0, source)
            self.assertEqual(result.exit_code, 0, result.output)
            frames = pd.read_parquet(self.output)
            self.assertFalse(frames.snout_reconstructed.any())
            np.testing.assert_array_equal(frames.snout_confidence, frames.snout_confidence_raw)
            if mode == "--detect-outliers":
                self.assertFalse(frames.left_shoulder_reconstructed.any())
                np.testing.assert_array_equal(frames.left_shoulder_confidence, frames.left_shoulder_confidence_raw)

    def test_conservative_repair_only_changes_the_flagged_body_landmark(self):
        parts = [*reversed(BODY_PARTS), "tail_tip"]
        times = np.arange(160) / 100
        times[90:] += 1
        source = self.recording("cable", parts, times=times)
        ear, tail = parts.index("right_ear"), parts.index("tail_tip")
        with h5py.File(source, "r+") as h5:
            xyz = h5["merged_keypoints_smooth"]
            xyz[:, :, 2] = np.full(xyz.shape[:2], 190.)
            xyz[:, :, 0] = np.tile([20 if p in ANTERIOR else 0 for p in parts], (len(times), 1))
            xyz[40:43, ear, 2] = 150
            xyz[55, tail, 2] = 100
            xyz[65, ear, 2] = 150
            h5["merged_keypoints_confidence"][1, 0] = .6
            h5["merged_keypoints_confidence"][65, ear, :] = .1
            xyz[88:92, ear, 2] = 150  # No observations bracket this event within either block.
        self.assertEqual(self.merge(source).exit_code, 0)
        original = pd.read_parquet(self.output)
        self.output = self.root / "selective.parquet"
        result = self.merge("--denoise", "--kinematics", source)
        self.assertEqual(result.exit_code, 0, result.output)
        selective = pd.read_parquet(self.output)
        np.testing.assert_allclose(selective.right_ear_z_mm[40:43], 10)
        mask = np.zeros(len(times), dtype=bool)
        mask[36:47] = True  # The padded repair window includes observations equal to the input.
        mask[65] = True  # One low-confidence observation between trusted neighbors.
        np.testing.assert_array_equal(selective.right_ear_reconstructed, mask)
        for part in parts:
            np.testing.assert_array_equal(selective[f"{part}_confidence_raw"], original[f"{part}_confidence"])
            if part != "right_ear":
                self.assertFalse(selective[f"{part}_reconstructed"].any())
        self.assertTrue(selective.centroid_head_z_mm[36:47].isna().all())  # .6 * .8 falls below .5.
        self.assertTrue(np.isfinite(selective.centroid_head_z_mm[[35, 47]]).all())
        expected = original.copy()
        expected.loc[40:42, "right_ear_z_mm"] = 10
        expected.loc[65, "right_ear_z_mm"] = 10
        expected.loc[mask, "right_ear_confidence"] *= .8
        pd.testing.assert_frame_equal(selective[original.columns], expected, atol=1e-5, rtol=0)
        for factor in (0., 1.):
            self.output = self.root / f"factor-{factor}.parquet"
            result = self.merge("--denoise", "--reconstruction-confidence-factor", factor, source)
            self.assertEqual(result.exit_code, 0, result.output)
            frames = pd.read_parquet(self.output)
            np.testing.assert_array_equal(frames.right_ear_reconstructed, mask)
            np.testing.assert_array_equal(frames.right_ear_z_mm, selective.right_ear_z_mm)
            np.testing.assert_array_equal(frames.right_ear_confidence,
                                         np.where(mask, original.right_ear_confidence * factor,
                                                  original.right_ear_confidence))

    def test_heading_alignment_round_trip_and_cli_pc_count(self):
        parts = [*ANTERIOR, *POSTERIOR, "snout"]
        times = np.arange(180) / 100
        source = self.recording("turning", parts, times=times)
        yaw = np.repeat([0., 1.7, -2.5], 60)
        x, y = np.array([[20, 20, 0, 0, 30], [-4, 4, -5, 5, 0]])
        with h5py.File(source, "r+") as h5:
            xyz = h5["merged_keypoints_smooth"]
            cos, sin = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
            xyz[:, :, 0] = 50 + cos * x - sin * y
            xyz[:, :, 1] = 60 + sin * x + cos * y
            xyz[:, 0, 2] = 190 + 3 * np.sin(12 * times)
            xyz[:, 1, 2] = 190 + 3 * np.cos(12 * times)
            original = xyz[:]
        inside = (np.arange(len(times)) % 60 > 10) & (np.arange(len(times)) % 60 < 50)
        z_errors = []
        for k in (1, 5):
            self.output = self.root / f"aligned-{k}.parquet"
            result = self.merge("--denoise", "--no-detect-outliers", "--denoise-pcs", k, source)
            self.assertEqual(result.exit_code, 0, result.output)
            result = pd.read_parquet(self.output)
            np.testing.assert_allclose(result.loc[inside, [f"{p}_x_mm" for p in parts]],
                                       original[inside, :, 0], atol=1e-4)
            np.testing.assert_allclose(result.loc[inside, [f"{p}_y_mm" for p in parts]],
                                       original[inside, :, 1], atol=1e-4)
            z_errors.append(np.abs(result.left_shoulder_z_mm[inside] - (200 - original[inside, 0, 2])).mean())
        self.assertLess(z_errors[1], z_errors[0] / 5)

    def test_invalid_denoising_options(self):
        source = self.recording("unnamed", ["ear", "hip"])
        self.assertIn("left_shoulder", self.merge("--denoise", source).output)
        self.assertIn("--denoise-pcs", self.merge("--denoise", "--denoise-pcs", 0, source).output)
        for factor in (-.1, 1.1, "nan"):
            result = self.merge("--denoise", "--reconstruction-confidence-factor", factor, source)
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn("factor", result.output)
        self.assertFalse(self.output.exists())

    def test_cable_repair_cli_separates_height_repairs_and_rejected_snouts(self):
        parts = [*reversed(BODY_PARTS), "snout"]
        times = np.arange(180) / 100
        source = self.recording("cable", parts, times=times)
        ear, snout = parts.index("right_ear"), parts.index("snout")
        x = np.zeros(len(parts))
        x[[parts.index(p) for p in ANTERIOR]] = 20
        x[[parts.index(p) for p in ("left_ear", "right_ear", "snout")]] = 30
        y = [5 * (int(p.startswith("right")) - int(p.startswith("left"))) for p in parts]
        # The body rises and falls during the ear occlusion. Linear interpolation
        # of the ear's endpoints alone would flatten the real lift.
        lift = np.zeros(len(times))
        lift[28:37] = [0, 2, 4, 6, 8, 6, 4, 2, 0]
        with h5py.File(source, "r+") as h5:
            xyz = h5["merged_keypoints_smooth"]
            xyz[:, :, 0] = np.broadcast_to(x, xyz.shape[:2])
            xyz[:, :, 1] = np.broadcast_to(y, xyz.shape[:2])
            xyz[:, :, 2] = np.broadcast_to(190 - lift[:, None], xyz.shape[:2])
            xyz[30:35, ear, 2] -= 8  # Above the liberal cutoff only.
            xyz[30:35, ear, 0] += 2
            xyz[72:75, snout, 2] -= 35
            xyz[110:113, snout, 2] -= 35
            xyz[110:113, snout, 0] += 27
            xyz[140, snout, 2] -= 35
            xyz[140:, snout, 0] += 27  # One abrupt XY step with only 13.5 mm of interpolation error.
            h5["merged_keypoints_confidence"][:] = .9

        result = self.merge("--cable-repair", "--kinematics", source)
        self.assertEqual(result.exit_code, 0, result.output)
        frames = pd.read_parquet(self.output)
        metadata = pq.read_schema(self.output).metadata
        self.assertEqual(metadata[b"denoiser"], b"cable-repair")
        self.assertEqual(metadata[b"denoise_pcs"], b"10")
        rows = np.arange(30, 35)
        np.testing.assert_allclose(frames.right_ear_z_mm[rows], 10 + lift[rows], atol=1e-5)
        np.testing.assert_allclose(frames.right_ear_x_mm[rows], 32)
        self.assertTrue(frames.right_ear_cable_z_repaired[rows].all())
        self.assertTrue(frames.right_ear_reconstructed[rows].all())
        np.testing.assert_allclose(frames.right_ear_confidence[rows], .9 * .8)
        self.assertFalse(frames.left_hip_reconstructed.any())

        rows = np.arange(72, 75)
        np.testing.assert_allclose(frames.snout_z_mm[rows], 10)
        np.testing.assert_allclose(frames.snout_x_mm[rows], 30)
        self.assertTrue(frames.snout_cable_z_repaired[rows].all())
        np.testing.assert_allclose(frames.snout_confidence[rows], .9 * .8)
        rows = [110, 111, 112, 140]
        np.testing.assert_array_equal(np.flatnonzero(frames.snout_rejected), rows)
        snout_measures = ["snout_x_mm", "snout_y_mm", "snout_z_mm", "snout_height_mm"]
        self.assertTrue(frames.loc[rows, snout_measures].isna().all().all())
        self.assertFalse(frames.snout_reconstructed[rows].any())
        np.testing.assert_array_equal(frames.snout_confidence[rows], 0)
        np.testing.assert_allclose(frames.snout_confidence_raw, .9)

        self.output = self.root / "override.parquet"
        result = self.merge("--denoise", "--cable-repair", "--denoise-pcs", 3, source)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(pq.read_schema(self.output).metadata[b"denoise_pcs"], b"3")
        self.output = self.root / "conflicting.parquet"
        result = self.merge("--cable-repair", "--no-detect-outliers", source)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("--no-detect-outliers", result.output)
        self.assertFalse(self.output.exists())

    def test_cable_repair_respects_missing_references_and_clock_breaks(self):
        parts = [*ANTERIOR, *POSTERIOR, "back_top", "right_ear", "snout"]
        mapping = {p: i for i, p in enumerate(parts)}
        t = np.arange(150) / 100
        t[81:] += 1
        xyz = np.zeros((len(t), len(parts), 3))
        xyz[:, :2, 0] = 20
        xyz[:, :, 2] = 10 + t[:, None]  # Collinear references force the timed linear fallback.
        xyz[40:43, -2, 2] += 8
        xyz[79:83, -2, 2] += 30  # No same-block bracket around either half.
        xyz[50:54, -1] += 50  # The recording has only one ear.
        scores = np.ones(xyz.shape[:2])
        scores[110:118, -2] = .1
        pose, reconstructed, local_z, rejected = repair_cable_pose(xyz, scores, t, mapping)
        self.assertTrue(local_z[40:43, -2].all())
        np.testing.assert_allclose(pose[40:43, -2, 2], 10 + t[40:43])
        np.testing.assert_array_equal(pose[79:83, -2], xyz[79:83, -2])
        self.assertFalse(local_z[79:83].any())
        np.testing.assert_array_equal(pose[:, -1], xyz[:, -1])
        self.assertFalse(rejected.any())
        self.assertTrue(np.isnan(pose[110:118, -2]).all())
        self.assertFalse(reconstructed[110:118, -2].any())

    def test_optional_kinematics_threshold_leaves_exported_keypoints_intact(self):
        source = self.recording("tracked", [*ANTERIOR, *POSTERIOR, "snout"])
        result = self.merge("--kinematics", "--kinematics-confidence-threshold", .7, source)
        self.assertEqual(result.exit_code, 0, result.output)
        frames = pd.read_parquet(self.output)
        self.assertTrue(frames.rearing_height_mm.isna().all())
        self.assertTrue(frames.snout_height_mm.isna().all())
        np.testing.assert_allclose(frames.snout_z_mm, 1)
        np.testing.assert_allclose(frames.snout_confidence, .6)
