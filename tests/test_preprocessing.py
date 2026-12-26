"""Checkpoint preprocessing and duration accounting, without the GPU sampler."""

from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import warnings

from click.testing import CliRunner
from jax import config as jax_config  # Load once before tests temporarily patch sys.modules.
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from markolab_segment import kpmoseq as km
from markolab_segment.cli import cli, estimate_cli, pca_cli, scan_cli


class StopAfterPreparation(Exception):
    pass


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.project = Path(self.directory.name)
        self.source = self.project / "input.parquet"
        self.source.touch()
        self.metrics = {"source": str(self.source), "model_fps": 30., "since": "2026-09-10"}
        self.kpms = Mock()
        self.kpms.load_config.return_value = {
            "bodyparts": list(km.BODY_PARTS), "added_noise_level": .1,
            "ar_hypparams": {"latent_dim": 8},
            "confidence_template": km.CONFIDENCE_TEMPLATE, "confidence_threshold": .5,
        }

    def prepare_checkpoint(self):
        (self.project / "fit_metrics.json").write_text(json.dumps(self.metrics))
        with patch.dict("sys.modules", {"keypoint_moseq": self.kpms}), patch.object(
            km, "_prepare_recordings", side_effect=StopAfterPreparation,
        ) as prepare:
            with self.assertRaises(StopAfterPreparation):
                km.fit_syllables(self.source, apply_checkpoint=self.project,
                                 output=self.project / "labels.parquet", fps=90, stride=3)
        return prepare.call_args.kwargs

    def test_new_run_directories_follow_input_and_runs_dir(self):
        other = self.project / "elsewhere" / self.source.name
        other.parent.mkdir()
        other.touch()
        inputs = [str(other), str(self.source)]
        labels = self.project / "labels" / "syllables.parquet"
        prepared = (None, {}, {"clip": np.zeros((10, 4, 3))}, km.BODY_PARTS, None, {}, {}, 100.)
        with patch.dict("sys.modules", {"keypoint_moseq": self.kpms}), patch.object(
            km, "_prepare_recordings", return_value=prepared,
        ), patch.object(km, "_prepare_model", side_effect=StopAfterPreparation) as model:
            for command, suffix in ((pca_cli, "_pca"), (cli, "_model_fit"), (scan_cli, "_kappa_scan")):
                for root in (None, self.project / "custom"):
                    with self.subTest(command=command.name, runs_dir=root):
                        options = ["--stride=1"]
                        if command is not pca_cli:
                            options.append("--latent-dim=6")
                        if command is cli:
                            options.extend(["--output", str(labels)])
                        if root is not None:
                            options.extend(["--runs-dir", str(root), "--coordinate-scale", "1000"])
                        with self.assertRaises(StopAfterPreparation):
                            CliRunner().invoke(command, [*options, *inputs], catch_exceptions=False)
                        run = model.call_args.args[1]
                        self.assertEqual(run.parent, root or other.parent)
                        self.assertTrue(run.name.endswith(suffix), run.name)
                        recipe = json.loads((run / "preprocessing.json").read_text())
                        self.assertNotIn("anti_alias", recipe)
                        self.assertEqual(recipe["sources"], [str(Path(path).resolve()) for path in inputs])
                        self.assertEqual(recipe["coordinate_scale"], 1000 if root else 1)
                        self.assertEqual(recipe["interpolate_gap_frames"], 5)
                        self.assertEqual(recipe["min_segment_frames"], 25)
                        self.assertEqual(recipe["skip_start_seconds"], 1)
        self.assertTrue(labels.parent.is_dir())

    def test_checkpoint_requires_original_input_list_in_order(self):
        paths = [self.source, self.project / "other.parquet"]
        self.metrics["source"] = [str(path) for path in paths]
        (self.project / "fit_metrics.json").write_text(json.dumps(self.metrics))
        km._save_preprocessing(self.project, None, fps=90, stride=3, sources=paths, min_segment_frames=10)
        with patch.dict("sys.modules", {"keypoint_moseq": self.kpms}), patch.object(
            km, "_prepare_recordings", side_effect=StopAfterPreparation,
        ) as prepare:
            for inputs in (paths[:1], paths[::-1]):
                with self.assertRaisesRegex(ValueError, "same order"):
                    km.fit_syllables(inputs, apply_checkpoint=self.project)
            with self.assertRaises(StopAfterPreparation):
                km.fit_syllables(paths, apply_checkpoint=self.project)
            self.assertEqual(prepare.call_args.args[0], paths)
            self.assertEqual((prepare.call_args.kwargs["fps"], prepare.call_args.kwargs["stride"]), (90, 3))
            self.assertEqual(prepare.call_args.kwargs["min_segment_frames"], 10)
            self.assertNotIn("sources", prepare.call_args.kwargs)

    def test_scan_cli_grid(self):
        cases = [
            ([], np.geomspace(1e3, 1e6, 10)),
            (["--kappa-min=100"], np.geomspace(100, 1e6, 10)),
            (["--kappa-min=1e2", "--kappa-max=1e5", "--num-kappas=4"], [100, 1000, 10000, 100000]),
            (["--kappa=10", "--kappa=30"], [10, 30]),
        ]
        for flags, expected in cases:
            with self.subTest(flags=flags), patch("markolab_segment.cli._run") as run:
                result = CliRunner().invoke(scan_cli, ["--latent-dim=6", *flags, str(self.source)])
                self.assertEqual(result.exit_code, 0, result.output)
                np.testing.assert_allclose(run.call_args.args[3]["kappas"], expected)

    def test_scan_cli_invalid_grid(self):
        for flags in (["--num-kappas=1"], ["--kappa-min=0"], ["--kappa-max=inf"], ["--kappa-max=1000"],
                      ["--kappa=10", "--kappa=30", "--num-kappas=10"]):
            with self.subTest(flags=flags):
                result = CliRunner().invoke(scan_cli, ["--latent-dim=6", *flags, str(self.source)])
                self.assertEqual(result.exit_code, 2, result.output)

    def test_model_cli_precision_is_scoped_to_the_command(self):
        def check_precision(sources, **options):
            self.assertEqual(options.get("double_precision_ar", False), "--double-precision-ar" in flags)
            return str(jax_config.jax_enable_x64)

        self.addCleanup(jax_config.update, "jax_enable_x64", jax_config.jax_enable_x64)
        for command, name in ((cli, "fit_syllables"), (scan_cli, "scan_kappa"), (pca_cli, "check_pca")):
            cases = [([], False), (["--single-precision"], False), (["--double-precision"], True)]
            if command is not pca_cli:
                cases.append((["--double-precision-ar"], False))
                cases.append((["--double-precision-ar", "--double-precision"], True))
            for flags, x64 in cases:
                with self.subTest(command=command.name, flags=flags), patch(
                    f"markolab_segment.cli.{name}", check_precision,
                ):
                    jax_config.update("jax_enable_x64", not x64)
                    result = CliRunner().invoke(command, ["--latent-dim=6", *flags, str(self.source)])
                    self.assertEqual(result.exit_code, 0, result.output)
                    self.assertEqual(result.stdout.strip(), str(x64))
                    self.assertEqual(jax_config.jax_enable_x64, not x64)

    def test_ar_precision_is_restored_before_checkpoint_load_and_on_failure(self):
        options = dict(kappa=100, ar_kappa_factor=10, ar_iters=2, fit_iters=3,
                       parallel=None, verbose=False, double_precision_ar=True)
        stages = []

        def record(stage, result):
            stages.append((stage, jax_config.jax_enable_x64))
            return result

        self.kpms.load_config.side_effect = lambda project: record("config", {"anterior_idxs": np.array([1], np.int64)})
        self.kpms.init_model.side_effect = lambda *a, **kw: record("init", {})
        self.kpms.fit_model.side_effect = lambda *a, **kw: record("ar" if kw.get("ar_only") else "full", ({}, "m"))
        iterations = iter([2, 5])
        self.kpms.load_checkpoint.side_effect = lambda *a: record("load", ({}, {}, {}, next(iterations)))
        with km.jax_precision(single_precision=True):
            km._fit_model(self.kpms, self.project, {}, {}, {}, None, **options)
            self.assertEqual(stages, [("config", True), ("init", True), ("ar", True),
                                      ("load", False), ("full", False), ("load", False)])
            self.assertEqual(self.kpms.init_model.call_args.kwargs["anterior_idxs"].dtype, np.int64)
            self.kpms.fit_model.side_effect = RuntimeError("interrupted")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                km._fit_model(self.kpms, self.project, {}, {}, {}, None, **options)
            self.assertFalse(jax_config.jax_enable_x64)

    def test_estimate_only_counts_sampled_frames_without_starting_jax(self):
        frames = pd.DataFrame({"session_uuid": "mouse", "timestamp": np.arange(150) / 50,
                               "nose_x_mm": 1., "nose_y_mm": 2., "nose_z_mm": 3., "nose_confidence": .9})
        frames.to_parquet(self.source)
        with patch.dict("sys.modules", {"keypoint_moseq": None, "jax": None}):
            result = CliRunner().invoke(estimate_cli, ["--bodypart=nose", "--stride=2", "--reference-peak",
                                                      "100", "2", str(self.source)])
            self.assertEqual(result.exit_code, 0, (result.output, result.exception))
            self.assertIn("150 selected source rows", result.output)
            self.assertRegex(result.output, r"(?m)^\s*2\s+25.000\s+Fit\s+50\s")
            self.assertIn("1.000", result.output)
            exact = CliRunner().invoke(estimate_cli, ["--exact", "--bodypart=nose", "--stride=2", str(self.source)])
            self.assertEqual(exact.exit_code, 0, (exact.output, exact.exception))
            self.assertRegex(exact.output, r"(?m)^\s*2\s+25.000\s+Fit\s+50\s")
        self.assertEqual(list(self.project.iterdir()), [self.source])

    def test_login_estimate_reads_only_footer_with_explicit_rate(self):
        pd.DataFrame({"session_uuid": "a", "timestamp": np.arange(1000) / 50}).to_parquet(self.source)
        with km.ParquetFile(self.source) as parquet, patch.object(km, "ParquetFile") as factory:
            reader = Mock(wraps=parquet)
            reader.schema, reader.metadata, reader.num_row_groups = parquet.schema, parquet.metadata, parquet.num_row_groups
            factory.return_value.__enter__.return_value = reader
            result = km.estimate_fit_size(self.source, fps=50)
            self.assertRegex(result, r"(?m)^\s*2\s+25.000\s+Fit\s+475\s")
            self.assertEqual(len([line for line in result.splitlines() if "Apply batch" in line]), 5)
            self.assertEqual([v for v in result.splitlines()[2].split() if v.startswith("D")],
                             [f"D{d}" for d in range(4, 11)])
            factory.assert_called_once_with(self.source)
            reader.iter_batches.assert_not_called()

    def test_login_estimate_mixed_sessions_and_split_recording(self):
        frames = pd.DataFrame({"session_uuid": np.tile(["a", "b"], 600),
                               "timestamp": np.repeat(np.arange(600) / 50, 2),
                               "subject": np.tile(["one", "two"], 600)})
        other = self.project / "other.parquet"
        even = (np.arange(len(frames)) // 2) % 2 == 0
        frames[even].to_parquet(self.source)
        frames[~even].to_parquet(other)
        result = km.estimate_fit_size([self.source, other], size_normalize=True, exclude_subjects=("two",),
                                      train_seconds=2, stride=2)
        self.assertIn("1,200 selected source rows", result)
        self.assertRegex(result, r"(?m)^\s*2\s+25.000\s+Fit\s+100\s")

    def test_inference_estimate_uses_largest_sorted_batch_including_partial_batch(self):
        frames = pd.concat([pd.DataFrame({"session_uuid": str(n), "timestamp": np.arange(n) / 50,
                                          "nose_x_mm": 1., "nose_y_mm": 2., "nose_z_mm": 3., "nose_confidence": .9})
                            for n in (200, 220, 300)])
        frames.to_parquet(self.source)
        for exact in (False, True):
            with self.subTest(exact=exact):
                report = km.estimate_fit_size(self.source, fps=50, stride=2, bodyparts=["nose"],
                                              train_seconds=.5, skip_start_seconds=0, apply_batch_size=2,
                                              exact=exact, reference_apply_peak=(105, 2))
                self.assertRegex(report, r"Apply batch\s+210\s+2.667\s+3.333\s+4.000")

    def test_estimated_clip_seconds_can_be_reused_by_training(self):
        frames = pd.concat([pd.DataFrame({"session_uuid": str(n), "timestamp": np.arange(n) / 50,
                                          "nose_x_mm": 1., "nose_y_mm": 2., "nose_z_mm": 3., "nose_confidence": .9})
                            for n in (200, 600)])
        frames.to_parquet(self.source)
        options = dict(fps=50, stride=2, bodyparts=["nose"], skip_start_seconds=0)
        with patch.object(km, "_prepare_recordings", wraps=km._prepare_recordings) as prepare:
            report = km.estimate_fit_size(self.source, latent_dim=6, exact=True, **options)
            self.assertEqual(prepare.call_count, 1)
        rows = [line.split() for line in report.splitlines() if " Fit " in line]
        self.assertEqual([(row[-2], row[-1]) for row in rows],
                         [("25%", "1"), ("50%", "2"), ("75%", "4"), ("100%", "0")])
        for row in rows:
            _, _, training, *_ = km._prepare_recordings(self.source, train_seconds=float(row[-1]), **options)
            self.assertEqual(int(row[3]), sum(map(len, training.values())))

    def test_training_uses_parquet_rate_or_cli_override(self):
        frames = pd.DataFrame({"session_uuid": "mouse", "timestamp": np.arange(150) / 50,
                               "nose_x_mm": 1., "nose_y_mm": 2., "nose_z_mm": 3., "nose_confidence": .9})
        frames.to_parquet(self.source)
        with patch.dict("sys.modules", {"keypoint_moseq": self.kpms}), patch.object(
            km, "_prepare_model", side_effect=StopAfterPreparation,
        ) as model:
            for flags, fps in (([], 50.), (["--fps=60"], 60.)):
                with self.subTest(flags=flags), self.assertRaises(StopAfterPreparation):
                    CliRunner().invoke(cli, ["--latent-dim=2", "--bodypart=nose", "--stride=2",
                                             *flags, str(self.source)], catch_exceptions=False)
                self.assertAlmostEqual(model.call_args.args[6], fps / 2)
                recipe = json.loads((model.call_args.args[1] / "preprocessing.json").read_text())
                self.assertAlmostEqual(recipe["fps"], fps)
                self.assertEqual(recipe["stride"], 2)
                self.assertIs(recipe["anti_alias"], True)

    def test_lowpass_before_sampling_and_clip_selection(self):
        fps = 99.8355
        times = np.arange(610) / fps
        slow, fast = (np.sin(2 * np.pi * hz * times) for hz in (2, 40))
        xyz = np.column_stack((slow, fast, slow + fast)).astype(np.float32)
        frames = pd.DataFrame(xyz, columns=["nose_x_mm", "nose_y_mm", "nose_z_mm"])
        frames.assign(session_uuid="a", timestamp=times, nose_confidence=.9).to_parquet(self.source)
        trimmed = xyz[10:] * 2
        for stride in (1, 2, 3):
            with self.subTest(stride=stride):
                _, segments, clips, *_ = km._prepare_recordings(
                    self.source, bodyparts=["nose"], fps=fps, stride=stride, skip_start_seconds=.1,
                    coordinate_scale=2, train_seconds=1.2,
                )
                key = "recording_0_segment_0"
                pose, rows, indices = segments[key]
                expected = trimmed
                if stride > 1:
                    sos = butter(4, fps / (2 * stride), fs=fps, output="sos")
                    expected = sosfiltfilt(sos, trimmed.astype(float), axis=0, padlen=30).astype(np.float32)
                    np.testing.assert_allclose(pose[20:-20, 0, 0], trimmed[::stride][20:-20, 0], atol=1e-5)
                    self.assertLess(np.max(np.abs(pose[20:-20, 0, 1])), .001)
                self.assertEqual(pose.dtype, np.float32)
                np.testing.assert_array_equal(pose[:, 0], expected[::stride])
                np.testing.assert_array_equal(rows, np.arange(10, 610))
                np.testing.assert_array_equal(indices, np.arange(600) // stride)
                for half, fraction in enumerate((.25, .75)):
                    center = times[10] + fraction * (times[-1] - times[10])
                    selected = np.abs(times[10::stride] - center) < .6
                    np.testing.assert_array_equal(clips[f"{key}_clip_{half}"], pose[selected])

    def test_lowpass_isolates_landmarks_missing_ticks_and_segments(self):
        ticks = np.r_[0:90, 91:155, 170:250]
        xyz = np.random.default_rng(7).normal(size=(250, 2, 3)).astype(np.float32)
        scores = np.full((250, 2), .9, dtype=np.float32)
        scores[30, 0] = .1
        xyz[123, 0, 1] = np.nan
        parts = ["nose", "hip"]
        frames = pd.DataFrame({"session_uuid": "a", "timestamp": ticks / 100})
        for j, part in enumerate(parts):
            frames[f"{part}_confidence"] = scores[ticks, j]
            for axis, values in zip("xyz", xyz[ticks, j].T):
                frames[f"{part}_{axis}_mm"] = values
        frames.to_parquet(self.source)
        keys, segments, _, _, _, conf, *_ = km._prepare_recordings(
            self.source, bodyparts=parts, stride=3, skip_start_seconds=0,
        )
        pd.testing.assert_frame_equal(keys, frames[["session_uuid", "timestamp"]])
        xyz[[30, 123], 0] = xyz[90] = np.nan
        scores[[30, 123], 0] = scores[90] = 0
        # The first 30 nose ticks stay raw. The 31 ticks after tick 123 are filtered.
        sos = butter(4, 1 / 3, output="sos")
        for part, spans in enumerate(([(31, 90), (91, 123), (124, 155)], [(0, 90), (91, 155)])):
            for start, stop in spans + [(170, 250)]:
                span = xyz[start:stop, part]
                span[:] = sosfiltfilt(sos, span.astype(float), axis=0, padlen=30)
        for index, (start, stop) in enumerate(((0, 155), (170, 250))):
            key = f"recording_0_segment_{index}"
            pose, rows, indices = segments[key]
            expected_rows = np.flatnonzero((ticks >= start) & (ticks < stop))
            np.testing.assert_array_equal(rows, expected_rows)
            np.testing.assert_array_equal(indices, (ticks[expected_rows] - start) // 3)
            np.testing.assert_array_equal(pose, xyz[start:stop:3])
            np.testing.assert_array_equal(conf[key], scores[start:stop:3])

    def test_checkpoint_lowpass_requires_enabled_recipe_marker(self):
        xyz = np.random.default_rng(1).normal(size=(120, 3)).astype(np.float32)
        frames = pd.DataFrame(xyz, columns=["nose_x_mm", "nose_y_mm", "nose_z_mm"])
        frames.assign(session_uuid="a", timestamp=np.arange(120) / 90, nose_confidence=.9).to_parquet(self.source)
        metrics = dict(source=str(self.source), model_fps=30, final_iteration=5, syllable_order=[0])
        (self.project / "fit_metrics.json").write_text(json.dumps(metrics))
        self.kpms.load_config.return_value["bodyparts"] = ["nose"]
        self.kpms.load_checkpoint.return_value = ({}, None, None, 5)
        filtered = sosfiltfilt(butter(4, 1 / 3, output="sos"), xyz.astype(float), axis=0, padlen=30)
        path = self.project / "preprocessing.json"
        for marker in ("no recipe", True, False, "missing"):
            if marker is True:
                km._save_preprocessing(self.project, None, fps=90, stride=3, skip_start_seconds=0)
                recipe = json.loads(path.read_text())
            elif marker is False:
                recipe["anti_alias"] = False
                path.write_text(json.dumps(recipe))
            elif marker == "missing":
                recipe.pop("anti_alias")
                path.write_text(json.dumps(recipe))
            expected = filtered.astype(np.float32) if marker is True else xyz
            for posterior_only, target in ((False, "_label_frames"), (True, "_save_posterior_probabilities")):
                with self.subTest(marker=marker, posterior_only=posterior_only), patch.dict(
                    "sys.modules", {"keypoint_moseq": self.kpms},
                ), patch.object(km, target, side_effect=StopAfterPreparation) as apply:
                    with self.assertRaises(StopAfterPreparation):
                        km.fit_syllables(self.source, apply_checkpoint=self.project, fps=90, stride=3,
                                         posterior_only=posterior_only, consensus_movies=False)
                    pose = apply.call_args.args[2]["recording_0_segment_0"][0]
                    np.testing.assert_array_equal(pose[:, 0], expected[::3])

    def test_scan_frame_cap_is_shared_across_files_and_includes_bridged_gaps(self):
        ticks = np.delete(np.arange(50), [5, 6])
        frames = pd.DataFrame({"session_uuid": "a", "timestamp": ticks / 10,
                               "start_time": datetime(2026, 9, 10),
                               "nose_x_mm": ticks, "nose_y_mm": 2., "nose_z_mm": 3., "nose_confidence": .9})
        other = self.project / "other.parquet"
        frames.assign(start_time=datetime(2026, 9, 1)).to_parquet(self.source)
        frames.to_parquet(other, row_group_size=10)
        last = self.project / "last.parquet"
        frames.assign(session_uuid="b").to_parquet(last)
        inputs = [self.source, other, last]
        options = dict(bodyparts=["nose"], fps=10, stride=1, skip_start_seconds=0, since=datetime(2026, 9, 5))
        keys, _, training, _, _, scores, *_ = km._prepare_recordings(
            [*inputs, self.project / "never-opened.parquet"], max_frames=75, **options,
        )
        self.assertEqual(keys.session_uuid.tolist(), ["a"] * 48 + ["b"] * 27)
        self.assertEqual(list(map(len, training.values())), [50, 25])
        for key, pose in training.items():
            self.assertEqual(len(scores[key]), len(pose))
        _, _, training, *_ = km._prepare_recordings(inputs, max_frames=0, **options)
        self.assertEqual(list(map(len, training.values())), [50, 50])

    def test_scan_saves_cumulative_gpu_peaks_after_each_candidate(self):
        from matplotlib.figure import Figure

        device = Mock(platform="gpu")
        device.memory_stats.side_effect = [{"peak_bytes_in_use": n * 2**30} for n in (2, 3, 4)]
        data = {"Y": Mock(dtype=np.dtype("float32"))}
        data["Y"].devices.return_value = [device]
        prepared = (None, {}, {"clip": np.zeros((123, 4, 3))}, km.BODY_PARTS, None, {}, {}, 100.)
        config = {**self.kpms.load_config.return_value, "cen_hypparams": {"sigmasq_loc": 1.},
                  "error_estimator": {"slope": -1., "intercept": .5}}
        figure = Figure()
        figure.subplots(1, 2)
        self.kpms.plot_kappa_scan.return_value = figure, [5, 10]
        with patch.dict("sys.modules", {"keypoint_moseq": self.kpms}), patch.object(
            km, "_prepare_recordings", return_value=prepared,
        ), patch.object(km, "_prepare_fit", return_value=(config, data, {}, None, None)) as prepare, patch.object(
            km, "_fit_model", side_effect=[{}, RuntimeError("interrupted"), {}, {}],
        ):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                km.scan_kappa(self.source, kappas=[100, 200], latent_dim=8)
            partial = pd.read_csv(prepare.call_args.args[1] / "gpu_memory.csv")
            self.assertEqual(partial.stage.tolist(), ["kappa-100.0"])
            self.assertEqual(partial.process_peak_gib.tolist(), [2])
            with self.assertLogs(km.logger, "INFO") as log:
                run = km.scan_kappa(self.source, kappas=[100, 200], latent_dim=8, double_precision_ar=True)
        rows = pd.read_csv(run / "gpu_memory.csv")
        self.assertEqual(rows.stage.tolist(), ["kappa-100.0", "kappa-200.0"])
        self.assertEqual(rows.process_peak_gib.tolist(), [3, 4])
        self.assertTrue((rows.training_frames == 123).all())
        self.assertTrue((rows.latent_dim == 8).all())
        self.assertTrue((rows.jax_precision == "float32").all())
        self.assertTrue((rows.ar_precision == "float64").all())
        self.assertTrue((pd.read_csv(run / "summary.csv").ar_precision == "float64").all())
        self.assertTrue(rows.parallel_message_passing.all())
        self.assertIn("--reference-peak 123 4.000 --reference-latent-dim 8", "\n".join(log.output))

    def test_scan_counts_valid_syllables_at_each_completed_stage(self):
        from matplotlib.figure import Figure

        prepared = (None, {}, {"clip": np.zeros((10, 4, 3))}, km.BODY_PARTS, None, {}, {}, 100.)
        config = {**self.kpms.load_config.return_value, "cen_hypparams": {"sigmasq_loc": 1.},
                  "error_estimator": {"slope": -1., "intercept": .5}}
        # Two AR lags, one internal gap and one padded frame.
        data = {"Y": np.zeros(1), "mask": np.array([[1, 1, 1, 1, 0, 1, 1, 1, 1, 0]])}
        ar = ({"states": {"z": [[0, 1, -1, 2, 3, 4, 5, 99]]}}, data, {}, 2)
        full = ({"states": {"z": [[0] * 8]}}, data, {}, 5)
        self.kpms.fit_model.return_value = {}, "model"
        self.kpms.load_checkpoint.side_effect = [
            ar, full, ar, km.SamplerNaNError("failed", stage="Full-model fit"), ar, ar,
        ]
        self.kpms.plot_kappa_scan.side_effect = [(Figure(), [10]), (Figure(), [5, 10])]
        with patch.dict("sys.modules", {"keypoint_moseq": self.kpms}), patch.object(
            km, "_prepare_recordings", return_value=prepared,
        ), patch.object(km, "_prepare_fit", return_value=(config, data, {}, None, None)), self.assertLogs(
            km.logger, "INFO",
        ) as log:
            run = km.scan_kappa(self.source, latent_dim=8, kappas=[100, 200], ar_iters=2, fit_iters=3,
                                continue_on_nan=True)
            only = km.scan_kappa(self.source, latent_dim=8, kappas=[100, 200], ar_iters=2, ar_only=True)
        rows = pd.read_csv(run / "syllable_counts.csv")
        self.assertEqual(rows.stage.tolist(), ["AR", "SLDS", "AR"])
        self.assertEqual(rows.kappa.tolist(), [100, 100, 200])
        self.assertEqual(rows.stage_kappa.tolist(), [1000, 100, 2000])
        self.assertEqual(rows.frames.tolist(), [6, 6, 6])
        self.assertEqual(rows.syllables_used.tolist(), [6, 1, 6])
        self.assertTrue(any(r.levelname == "WARNING" and "top five cover 100.00%" in r.getMessage()
                            for r in log.records))
        summary = pd.read_csv(run / "summary.csv")
        self.assertEqual(summary.kappa.tolist(), [100])
        self.assertEqual(summary.ar_common_syllables.tolist(), [6])
        self.assertAlmostEqual(summary.ar_top5_fraction[0], 5 / 6)
        self.assertEqual(summary.effective_syllables.tolist(), [1])
        self.assertEqual(pd.read_csv(only / "syllable_counts.csv").stage.tolist(), ["AR", "AR"])
        self.assertEqual(pd.read_csv(only / "summary.csv").syllables_used.tolist(), [6, 6])

    def test_scan_continues_only_on_requested_sampler_nans(self):
        from matplotlib.figure import Figure

        prepared = (None, {}, {"clip": np.zeros((100, 4, 3))}, km.BODY_PARTS, None, {}, {}, 100.)
        config = {**self.kpms.load_config.return_value, "cen_hypparams": {"sigmasq_loc": 1.},
                  "error_estimator": {"slope": -1., "intercept": .5}}
        self.kpms.plot_kappa_scan.return_value = Figure(), [5]
        ar = km.SamplerNaNError("AR failed", stage="AR fit")
        full = km.SamplerNaNError("SLDS failed", stage="Full-model fit")
        with patch.dict("sys.modules", {"keypoint_moseq": self.kpms}), patch.object(
            km, "_prepare_recordings", return_value=prepared,
        ), patch.object(km, "_prepare_fit", return_value=(config, {"Y": np.zeros(1)}, {}, None, None)), patch.object(
            km, "_fit_model", side_effect=[ar, ar, {}, full, full, ar, RuntimeError("GPU error")],
        ):
            with self.assertRaises(km.SamplerNaNError):
                km.scan_kappa(self.source, latent_dim=8, kappas=[100, 200])
            run = km.scan_kappa(self.source, latent_dim=8, kappas=[100, 200, 300], continue_on_nan=True)
            failed = km.scan_kappa(self.source, latent_dim=8, kappas=[100, 200], continue_on_nan=True)
            with self.assertRaisesRegex(RuntimeError, "GPU error"):
                km.scan_kappa(self.source, latent_dim=8, kappas=[100, 200], continue_on_nan=True)
        rows = pd.read_csv(run / "fit_status.csv", keep_default_na=False)
        self.assertEqual(rows.status.tolist(), ["sampler_nan", "passed", "sampler_nan"])
        self.assertEqual(rows.failed_stage.tolist(), ["AR fit", "", "Full-model fit"])
        self.assertEqual(rows.ar_kappa.tolist(), [1000, 2000, 3000])
        self.kpms.plot_kappa_scan.assert_called_once_with([200], run, "kappa")
        self.assertEqual(pd.read_csv(run / "summary.csv").kappa.tolist(), [200])
        self.assertEqual(pd.read_csv(failed / "fit_status.csv").status.tolist(), ["sampler_nan"] * 2)
        self.assertFalse((failed / "summary.csv").exists())

    def test_large_scan_legend_fits_below_both_panels(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from PIL import Image

        heights = []
        for count in (20, 50):
            figure = Figure(figsize=(8, 2.5))
            canvas = FigureCanvasAgg(figure)
            history, final = figure.subplots(1, 2)
            kappas = np.geomspace(1e3, 1e6, count)
            for i, kappa in enumerate(kappas):
                history.plot([0, i], label=f"{kappa:.1e}")
            history.legend(loc="center left", bbox_to_anchor=(1, .5))
            final.scatter(kappas, np.arange(count))
            final.set_xscale("log")
            path = self.project / "durations.png"
            km._save_scan_durations(figure, 33.3, path)
            canvas.draw()
            self.assertIsNone(history.get_legend())
            legend, = figure.legends
            self.assertEqual(len(legend.get_texts()), count)
            for ax in figure.axes:
                self.assertLess(legend.get_window_extent().y1, ax.get_tightbbox(canvas.get_renderer()).y0)
            with Image.open(path) as image:
                heights.append(image.height)
        self.assertGreater(heights[1], heights[0])

    def test_scan_reports_seconds_from_timestamps_or_explicit_fps(self):
        from matplotlib.figure import Figure

        # Each recording spans both files, with a missing frame and a separate time origin.
        ticks = np.delete(np.arange(60), 12)
        frames = pd.DataFrame({"session": np.repeat(["a", "b"], len(ticks)),
                               "seconds": np.r_[100 + ticks / 50, ticks / 50]})
        for part in km.BODY_PARTS:
            for axis in "xyz":
                frames[f"{part}_{axis}_mm"] = 1.
            frames[f"{part}_confidence"] = .9
        other = self.project / "other.parquet"
        frames.iloc[::2].to_parquet(self.source)
        frames.iloc[1::2].to_parquet(other)
        config = {**self.kpms.load_config.return_value, "cen_hypparams": {"sigmasq_loc": 1.},
                  "error_estimator": {"slope": -1., "intercept": .5}}
        for flags, source_fps in (([], 50.), (["--fps=60"], 60.)):
            figure = Figure()
            figure.subplots(1, 2)
            self.kpms.plot_kappa_scan.return_value = figure, [5, 10]
            with self.subTest(flags=flags), patch.dict("sys.modules", {"keypoint_moseq": self.kpms}), patch.object(
                km, "_prepare_fit", return_value=(config, {"Y": np.zeros(1, dtype=np.float32)}, {}, None, None),
            ) as model, patch.object(km, "_fit_model"):
                result = CliRunner().invoke(scan_cli, [
                    "--latent-dim=8", "--kappa=100", "--kappa=1000", "--stride=2", "--skip-start-seconds=0",
                    "--session-key=session", "--timestamp-key=seconds", *flags, str(self.source), str(other),
                ], catch_exceptions=False)
                self.assertEqual(result.exit_code, 0, result.output)
                run = model.call_args.args[1]
                self.assertAlmostEqual(model.call_args.args[6], source_fps / 2)
                summary = pd.read_csv(run / "summary.csv").sort_values("kappa")
                np.testing.assert_allclose(summary.source_fps, source_fps)
                np.testing.assert_allclose(summary.model_fps, source_fps / 2)
                np.testing.assert_array_equal(summary.stride, [2, 2])
                np.testing.assert_allclose(summary.median_duration_seconds, np.array([5, 10]) * 2 / source_fps)
                self.assertAlmostEqual(json.loads((run / "preprocessing.json").read_text())["fps"], source_fps)
                self.assertTrue((run / "durations.png").is_file())
                for ax in figure.axes:
                    self.assertTrue(ax.get_ylabel().endswith("(s)"))
                    self.assertAlmostEqual(float(ax.yaxis.get_major_formatter()(source_fps / 2)), 1.)

        frames.loc[frames.session == "b", "seconds"] *= 2
        frames.to_parquet(self.source)
        with self.assertRaisesRegex(ValueError, "inconsistent frame rates"):
            km.scan_kappa(self.source, latent_dim=8, session_key="session", timestamp_key="seconds",
                          skip_start_seconds=0)

    def test_checkpoint_restores_exact_recipe_and_vehicle_scales(self):
        normalization = {
            "subject_key": "mouse", "treatment_key": "condition", "vehicle_label": "PBS",
            "size_factors": {"mouse-a": 1.1}, "exclude_subjects": ["unmatched"],
        }
        self.metrics["size_normalization"] = normalization
        km._save_preprocessing(
            self.project, normalization, fps=60., stride=2, session_key="recording",
            timestamp_key="seconds", coordinate_template="{part}_{axis}_depth", coordinate_scale=10,
            start_time_key="date", since=datetime(2026, 9, 10),
            gap_factor=1.5, min_segment_frames=30, skip_start_seconds=1.,
            interpolate_gap_frames=5, train_seconds=200.,
        )
        options = self.prepare_checkpoint()
        self.assertEqual((options["fps"], options["stride"]), (60., 2))
        self.assertEqual((options["session_key"], options["timestamp_key"]), ("recording", "seconds"))
        self.assertEqual(options["coordinate_template"], "{part}_{axis}_depth")
        self.assertEqual(options["coordinate_scale"], 10)
        self.assertEqual((options["start_time_key"], options["since"]), ("date", datetime(2026, 9, 10)))
        self.assertEqual((options["gap_factor"], options["min_segment_frames"]), (1.5, 30))
        self.assertEqual((options["skip_start_seconds"], options["interpolate_gap_frames"]), (1., 5))
        self.assertEqual(options["size_factors"], {"mouse-a": 1.1})
        self.assertEqual(options["exclude_subjects"], ["unmatched"])
        self.assertIsNone(options["train_seconds"])
        self.assertTrue((self.project / "size_factors.csv").exists())

    def test_legacy_checkpoint_restores_date_even_without_normalization(self):
        with self.assertLogs(km.logger, "WARNING") as log:
            options = self.prepare_checkpoint()
        self.assertIn("Legacy checkpoint", log.output[0])
        self.assertEqual(options["coordinate_scale"], 1)
        self.assertEqual(options["since"], datetime(2026, 9, 10))
        self.assertEqual(options["interpolate_gap_frames"], 0)
        self.assertEqual(options["min_segment_frames"], 10)
        self.assertEqual(options["skip_start_seconds"], 0)

    def test_cli_legacy_timing_from_fit_metrics_or_explicit_options(self):
        self.metrics["interpolate_gap_frames"] = 2
        self.metrics["skip_start_seconds"] = .5
        (self.project / "fit_metrics.json").write_text(json.dumps(self.metrics))
        args = [str(self.source), "--apply-checkpoint", str(self.project), "--fps=90", "--stride=3"]
        with patch.dict("sys.modules", {"keypoint_moseq": self.kpms}), patch.object(
            km, "_prepare_recordings", side_effect=StopAfterPreparation,
        ) as prepare:
            for extra, gap, skip in (([], 2, .5), (["--interpolate-gap-frames=0", "--skip-start-seconds=0"], 0, 0)):
                with self.subTest(extra=extra), self.assertRaises(StopAfterPreparation):
                    CliRunner().invoke(cli, [*args, *extra], catch_exceptions=False)
                self.assertEqual(prepare.call_args.kwargs["interpolate_gap_frames"], gap)
                self.assertEqual(prepare.call_args.kwargs["skip_start_seconds"], skip)
                self.assertEqual(prepare.call_args.kwargs["min_segment_frames"], 10)
                self.assertEqual(prepare.call_args.kwargs["stride"], 3)
            with self.assertRaises(StopAfterPreparation):
                CliRunner().invoke(cli, [str(self.source), "--apply-checkpoint", str(self.project), "--fps=30"],
                                   catch_exceptions=False)
            self.assertEqual(prepare.call_args.kwargs["stride"], 1)

    def test_training_bouts_do_not_merge_across_sequence_boundaries(self):
        def durations(states):
            return np.diff(np.flatnonzero(np.diff(np.r_[-1, states, -1])))

        model = {"states": {"z": np.array([[0, 0], [0, 0]])}, "params": {"pi": np.eye(1, dtype=np.float32)}}
        data = {"mask": np.ones((2, 5), dtype=bool)}  # z excludes the first three AR lags.
        metrics = {}
        with patch.dict("sys.modules", {"jax_moseq.utils": SimpleNamespace(get_durations=durations)}):
            km._save_fit_metrics(self.kpms, self.project, model, data, 50, 10., metrics)
        self.assertEqual(metrics["median_syllable_duration_seconds"], .2)
        self.assertEqual(metrics["syllables_used"], 1)
        self.assertEqual(json.loads((self.project / "fit_metrics.json").read_text())["jax_precision"], "float32")

    def test_labeling_nan_warning_stops_before_accepting_partial_results(self):
        def fail(*args, **kwargs):
            warnings.warn("\nEarly termination of fitting: NaNs encountered\n - 3 NaNs in states/v")

        self.kpms.format_data.return_value = ({"Y": np.ones((1, 10, 4, 3))}, {})
        self.kpms.apply_model.side_effect = fail
        segments = {"recording": (np.ones((10, 4, 3)), np.arange(10), None)}
        with patch.dict("sys.modules", {"jax_moseq.utils": SimpleNamespace(get_durations=Mock())}):
            with self.assertRaisesRegex(km.SamplerNaNError, "Labeling segments 1–1"):
                km._label_frames(self.kpms, {}, segments, {}, 10, 1, 100, False, False)


if __name__ == "__main__":
    unittest.main()
