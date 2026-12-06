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
import numpy as np

from markolab_segment import kpmoseq as km
from markolab_segment.cli import cli, pca_cli, scan_cli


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
        prepared = (None, {}, {"clip": np.zeros((10, 4, 3))}, km.BODY_PARTS, None, {}, {})
        with patch.dict("sys.modules", {"keypoint_moseq": self.kpms}), patch.object(
            km, "_prepare_recordings", return_value=prepared,
        ), patch.object(km, "_prepare_model", side_effect=StopAfterPreparation) as model:
            for command in (pca_cli, cli, scan_cli):
                for root in (None, self.project / "custom"):
                    with self.subTest(command=command.name, runs_dir=root):
                        options = ["--output", str(labels)] if command is cli else []
                        if root is not None:
                            options.extend(["--runs-dir", str(root)])
                        with self.assertRaises(StopAfterPreparation):
                            CliRunner().invoke(command, [*options, *inputs], catch_exceptions=False)
                        run = model.call_args.args[1]
                        self.assertEqual(run.parent, root or other.parent)
                        recipe = json.loads((run / "preprocessing.json").read_text())
                        self.assertEqual(recipe["sources"], [str(Path(path).resolve()) for path in inputs])
                        self.assertEqual(recipe["interpolate_gap_frames"], 5)
                        self.assertEqual(recipe["skip_start_seconds"], 1)
        self.assertTrue(labels.parent.is_dir())

    def test_checkpoint_requires_original_input_list_in_order(self):
        paths = [self.source, self.project / "other.parquet"]
        self.metrics["source"] = [str(path) for path in paths]
        (self.project / "fit_metrics.json").write_text(json.dumps(self.metrics))
        km._save_preprocessing(self.project, None, fps=90, stride=3, sources=paths)
        with patch.dict("sys.modules", {"keypoint_moseq": self.kpms}), patch.object(
            km, "_prepare_recordings", side_effect=StopAfterPreparation,
        ) as prepare:
            for inputs in (paths[:1], paths[::-1]):
                with self.assertRaisesRegex(ValueError, "same order"):
                    km.fit_syllables(inputs, apply_checkpoint=self.project)
            with self.assertRaises(StopAfterPreparation):
                km.fit_syllables(paths, apply_checkpoint=self.project)
            self.assertEqual(prepare.call_args.args[0], paths)
            self.assertNotIn("sources", prepare.call_args.kwargs)

    def test_checkpoint_restores_exact_recipe_and_vehicle_scales(self):
        normalization = {
            "subject_key": "mouse", "treatment_key": "condition", "vehicle_label": "PBS",
            "size_factors": {"mouse-a": 1.1}, "exclude_subjects": ["unmatched"],
        }
        self.metrics["size_normalization"] = normalization
        km._save_preprocessing(
            self.project, normalization, fps=60., stride=2, session_key="recording",
            timestamp_key="seconds", coordinate_template="{part}_{axis}_depth",
            start_time_key="date", since=datetime(2026, 9, 10),
            gap_factor=1.5, min_segment_frames=30, skip_start_seconds=1.,
            interpolate_gap_frames=5, train_seconds=200.,
        )
        options = self.prepare_checkpoint()
        self.assertEqual((options["fps"], options["stride"]), (60., 2))
        self.assertEqual((options["session_key"], options["timestamp_key"]), ("recording", "seconds"))
        self.assertEqual(options["coordinate_template"], "{part}_{axis}_depth")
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
        self.assertEqual(options["since"], datetime(2026, 9, 10))
        self.assertEqual(options["interpolate_gap_frames"], 0)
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

    def test_training_bouts_do_not_merge_across_sequence_boundaries(self):
        def durations(states):
            return np.diff(np.flatnonzero(np.diff(np.r_[-1, states, -1])))

        model = {"states": {"z": np.array([[0, 0], [0, 0]])}}
        data = {"mask": np.ones((2, 5), dtype=bool)}  # z excludes the first three AR lags.
        metrics = {}
        with patch.dict("sys.modules", {"jax_moseq.utils": SimpleNamespace(get_durations=durations)}):
            km._save_fit_metrics(self.kpms, self.project, model, data, 50, 10., metrics)
        self.assertEqual(metrics["median_syllable_duration_seconds"], .2)
        self.assertEqual(metrics["syllables_used"], 1)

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
