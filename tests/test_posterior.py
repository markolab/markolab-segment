"""Posterior probabilities preserve frame alignment, model IDs, and existing hard labels."""

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import warnings
import weakref

from click.testing import CliRunner
import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile, read_schema

from markolab_segment import kpmoseq as km
from markolab_segment.cli import cli


class PosteriorTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.project = Path(self.directory.name)
        self.output = self.project / "probabilities.parquet"
        self.model = {"seed": 7, "params": {"pi": np.eye(3)}, "hypparams": {}}
        self.kpms = Mock()
        self.frames = pd.DataFrame({"recording": ["a"] * 7, "seconds": np.arange(7) / 10})
        self.segments = {
            "repeat": (np.ones((2, 4, 3)), np.array([1, 2, 3]), None),
            "gap": (np.ones((2, 4, 3)), np.array([4, 6]), np.array([0, 1])),
        }
        self.values = {"repeat": np.array([[.1, .2, .7], [.3, .5, .2]]),
                       "gap": np.array([[.8, .1, .1], [.2, .3, .5]])}
        self.scores = {key: np.full(pose.shape[:2], .9) for key, (pose, _, _) in self.segments.items()}
        self.kpms.format_data.side_effect = lambda coords, **kwargs: ({"Y": np.stack(list(coords.values()))}, {})
        self.kpms.estimate_syllable_marginals.side_effect = lambda *args, **kwargs: self.values

    def save(self, **options):
        return km._save_posterior_probabilities(
            self.kpms, self.model, self.segments, {"added_noise_level": .1}, self.frames, 2,
            [2, 0, 1], self.output, model_name="model-7", model_fps=5., iteration=550,
            confidences=self.scores, **options,
        )

    def test_original_frame_grid_nulls_and_ranked_probability_columns(self):
        self.save(burn_in=3, num_samples=4, steps_per_sample=2, parallel=True)
        frame = pd.read_parquet(self.output)
        pd.testing.assert_frame_equal(frame[self.frames.columns], self.frames)
        columns = [f"syllable_{i}_probability" for i in range(3)]
        expected = pd.Series([None, 0, 0, 2, 1, None, 0], name="consensus_syllable", dtype="Int32")
        pd.testing.assert_series_equal(frame["consensus_syllable"], expected)
        self.assertTrue(frame.loc[[0, 5], columns].isna().all().all())
        np.testing.assert_allclose(frame.loc[[1, 2], columns], [[.7, .1, .2]] * 2)
        np.testing.assert_allclose(frame.loc[[3, 4, 6], columns], [[.2, .3, .5], [.1, .8, .1], [.5, .2, .3]])
        np.testing.assert_allclose(frame.loc[[1, 2, 3, 4, 6], columns].sum(axis=1), 1.)
        self.assertTrue(all(frame[col].dtype == np.float32 for col in columns))
        call = self.kpms.estimate_syllable_marginals.call_args
        self.assertIs(call.args[0], self.model)
        self.assertEqual((call.kwargs["burn_in_iters"], call.kwargs["num_samples"],
                          call.kwargs["steps_per_sample"]), (3, 4, 2))
        self.assertFalse(call.kwargs["return_samples"])
        self.assertTrue(call.kwargs["parallel_message_passing"])
        self.assertEqual(self.kpms.format_data.call_args.kwargs["added_noise_level"], .1)
        for key, value in self.kpms.format_data.call_args.kwargs["confidences"].items():
            np.testing.assert_equal(value, self.scores[key])
        info = json.loads(self.output.with_suffix(".json").read_text())
        self.assertEqual((info["model_name"], info["syllable_order"], info["modeled_rows"]),
                         ("model-7", [2, 0, 1], 5))
        self.assertEqual(json.loads(read_schema(self.output).metadata[b"markolab_segment.posterior"]), info)
        self.assertEqual(info["consensus_column"], expected.name)
        original = self.output.read_bytes()
        with self.assertRaises(FileExistsError):
            self.save()
        self.assertEqual(self.output.read_bytes(), original)

    def test_invalid_marginals_and_nan_termination_do_not_publish_output(self):
        for bad in (np.full((2, 3), np.nan), np.full((2, 3), .1), np.ones((3, 3))):
            with self.subTest(shape=bad.shape):
                self.values["repeat"] = bad
                with self.assertRaisesRegex(ValueError, "Invalid posterior"):
                    self.save()
                self.assertFalse(self.output.exists())
                self.assertFalse(self.output.with_suffix(".json").exists())
        def fail(*args, **kwargs):
            warnings.warn("Early termination of fitting: NaNs encountered")
        self.kpms.estimate_syllable_marginals.side_effect = fail
        with self.assertRaises(km.SamplerNaNError):
            self.save()
        self.assertFalse(self.output.exists())
        self.assertFalse(any(self.project.glob(".kpms-posterior-*")))

    def test_batched_inference_and_chunked_output_preserve_source_row_order(self):
        self.frames = pd.DataFrame({"recording": ["a"] * 100_005, "seconds": np.arange(100_005) / 10})
        pose, _, indices = self.segments["gap"]
        self.segments["gap"] = pose, np.array([4, 100_004]), indices
        self.save(apply_batch_size=1)
        self.assertEqual(self.kpms.estimate_syllable_marginals.call_count, 2)
        self.assertEqual(ParquetFile(self.output).num_row_groups, 2)
        frame = pd.read_parquet(self.output)
        pd.testing.assert_frame_equal(frame[self.frames.columns], self.frames)
        np.testing.assert_allclose(frame.filter(like="_probability").iloc[-1], [.5, .2, .3])
        self.assertEqual(frame["consensus_syllable"].iloc[-1], 0)

    def test_scratch_mapping_is_released_before_staging_cleanup(self):
        memmap = np.memmap
        mapping_ref = None

        def track_mapping(*args, **kwargs):
            nonlocal mapping_ref
            array = memmap(*args, **kwargs)
            mapping_ref = weakref.ref(array._mmap)
            return array

        @contextmanager
        def check_before_cleanup(**kwargs):
            with TemporaryDirectory(**kwargs) as staging:
                try:
                    yield staging
                finally:
                    mapping = mapping_ref()
                    self.assertTrue(mapping is None or mapping.closed, "scratch file is still mapped")

        with patch.object(np, "memmap", side_effect=track_mapping), \
                patch.object(km, "TemporaryDirectory", check_before_cleanup):
            self.save()

    def test_ar_only_uses_exact_marginals_with_matching_lag_padding(self):
        initialized = {"states": {"x": np.ones((1, 6, 2)), "z": np.zeros((1, 4), dtype=int)},
                       "params": self.model["params"]}
        self.kpms.init_model.return_value = initialized
        marginals = Mock(return_value=np.array([[[.1, .2, .7], [.2, .3, .5], [.3, .4, .3], [.4, .5, .1]]]))
        def unbatch(values, keys, bounds):
            self.assertEqual(bounds.tolist(), [[2, 6]])
            return {"a": np.concatenate([np.zeros((2, 3)), values[0]])}
        with patch.dict("sys.modules", {
            "jax_moseq.models.arhmm": SimpleNamespace(stateseq_marginals=marginals),
            "jax_moseq.utils": SimpleNamespace(unbatch=unbatch),
        }):
            result = km._posterior_marginals(
                self.kpms, self.model, {"mask": np.ones((1, 6))}, (np.array(["a"]), np.array([[0, 6]])),
                {}, ar_only=True, burn_in=20, num_samples=100, steps_per_sample=10,
                parallel=True, verbose=False,
            )
        self.kpms.estimate_syllable_marginals.assert_not_called()
        self.kpms.apply_model.assert_not_called()
        self.assertIs(self.kpms.init_model.call_args.kwargs["params"], self.model["params"])
        np.testing.assert_allclose(result["a"][:3], [[.1, .2, .7]] * 3)
        np.testing.assert_allclose(result["a"][3:], marginals.return_value[0, 1:])

    def test_checkpoint_recovers_104_segments_and_restarts_unfinished_batch(self):
        source = self.project / "input.parquet"
        metrics = {"source": str(source), "model_fps": 5., "model_name": "model-7",
                   "final_iteration": 550, "syllable_order": [2, 0, 1]}
        (self.project / "fit_metrics.json").write_text(json.dumps(metrics))
        self.kpms.load_config.return_value = {"bodyparts": [*km.ANTERIOR, *km.POSTERIOR]}
        self.kpms.load_checkpoint.return_value = self.model, {}, {}, np.int64(550)
        frames = pd.DataFrame({"recording": ["a"] * 212, "seconds": np.arange(212) / 5})
        frames.to_parquet(source, index=False)
        segments = {str(i): (np.ones((2, 4, 3)), np.arange(2 * i, 2 * i + 2), None) for i in range(106)}
        scratch = self.project / ".kpms-posterior-test" / "probabilities.dat"
        scratch.parent.mkdir()
        saved = np.tile(np.array([.6, .1, .3], dtype=np.float32), (212, 1))
        saved[208:210] = [.1, .2, .7]  # A valid segment in the unfinished final batch.
        saved[210:] = np.nan
        self.values = {key: np.tile([.2, .7, .1], (2, 1)) for key in ("104", "105")}
        prepared = frames.copy(), segments, {}, [], None, None, {}, 5.
        args = ["--apply-checkpoint", str(self.project), "--resume-posterior-from", str(scratch),
                "--apply-batch-size", "8", "--session-key", "recording", "--timestamp-key", "seconds",
                "--fps", "5", "--stride", "1", "--syllable-movies", str(source)]
        hard = pd.array([0] * len(frames), dtype="Int32")
        hard[0] = pd.NA
        saved[0] = np.nan
        with patch.dict("sys.modules", {"keypoint_moseq": self.kpms, "jax": Mock()}), \
                patch.object(km, "_prepare_recordings", return_value=prepared), \
                patch.object(km, "_label_frames", return_value=(hard, [212], {}, {})) as label, \
                patch.object(km, "_save_syllable_quality"), patch.object(km, "_save_syllable_movies") as movies:
            saved[:-1].tofile(scratch)
            result = CliRunner().invoke(cli, args)
            self.assertIn("Scratch file size differs", result.output)
            label.assert_not_called()
            saved.tofile(scratch)
            result = CliRunner().invoke(cli, args)
        self.assertEqual(result.exit_code, 0, (result.output, result.exception))
        self.assertEqual(movies.call_count, 2)
        self.kpms.estimate_syllable_marginals.assert_called_once()
        self.assertEqual(list(self.kpms.format_data.call_args.args[0]), ["104", "105"])
        self.assertEqual(scratch.read_bytes(), saved.tobytes())
        info = json.loads((self.project / "syllables_probabilities.json").read_text())
        self.assertEqual(info["final_iteration"], 550)
        self.assertEqual(info["recovered_segments"], 104)
        output = pd.read_parquet(self.project / "syllables_probabilities.parquet")
        np.testing.assert_allclose(output.filter(like="_probability").iloc[:208], saved[:208], equal_nan=True)
        np.testing.assert_allclose(output.filter(like="_probability").iloc[208:], [[.1, .2, .7]] * 4)
        labels = pd.read_parquet(self.project / "syllables.parquet")
        pd.testing.assert_series_equal(labels.consensus_syllable, output.consensus_syllable)
        self.assertIn("syllable", labels)

    def test_existing_fit_preserves_labels_metrics_and_movies_and_loads_winner(self):
        source = self.project / "input.parquet"
        hard_labels = self.project / "original.parquet"
        parts = (*km.ANTERIOR, *km.POSTERIOR)
        frames = pd.DataFrame({"recording": ["a"] * 10, "seconds": np.arange(10) / 10})
        for index, part in enumerate(parts):
            for axis in "xyz":
                frames[f"{part}_{axis}_mm"] = np.arange(10) + index
            frames[f"{part}_confidence"] = .9
        frames.to_parquet(source, index=False)
        original = frames[["recording", "seconds"]].copy()
        original["syllable"] = pd.array([None, 0, 0, 0, 0, None, 0, 0, 0, 0], dtype="Int32")
        original.to_parquet(hard_labels, index=False)
        metrics = {"source": str(source), "syllables_output": str(hard_labels), "model_fps": 10.,
                   "model_name": "model-7", "final_iteration": 550, "syllable_order": [2, 0, 1]}
        metrics_path = self.project / "fit_metrics.json"
        metrics_path.write_text(json.dumps(metrics))
        km._save_preprocessing(self.project, None, fps=10., stride=1, session_key="recording",
                               timestamp_key="seconds", bodyparts=parts, skip_start_seconds=.1,
                               min_segment_frames=5)
        self.kpms.load_config.return_value = {"bodyparts": parts, "confidence_template": "{part}_confidence",
                                              "confidence_threshold": .5, "added_noise_level": .1}
        self.kpms.load_checkpoint.return_value = self.model, {}, {}, 550
        self.kpms.format_data.side_effect = lambda coords, **kwargs: (
            {"Y": np.stack(list(coords.values()))}, {key:len(value) for key, value in coords.items()})
        self.kpms.estimate_syllable_marginals.side_effect = lambda model, data, metadata, **kwargs: {
            key:np.tile([.1, .2, .7], (length, 1)) for key, length in metadata.items()}
        original_labels, original_metrics = hard_labels.read_bytes(), metrics_path.read_bytes()
        with patch.dict("sys.modules", {"keypoint_moseq": self.kpms}), \
                patch.object(km, "_fit_models") as fit, patch.object(km, "_label_frames") as label, \
                patch.object(km, "_save_syllable_movies") as movies:
            result = km.fit_syllables(source, apply_checkpoint=self.project, posterior_only=True, consensus_movies=False,
                                      posterior_burn_in=3, posterior_samples=4, posterior_steps_per_sample=2)
        self.assertEqual(result, self.project / "original_probabilities.parquet")
        self.assertEqual(hard_labels.read_bytes(), original_labels)
        self.assertEqual(metrics_path.read_bytes(), original_metrics)
        fit.assert_not_called()
        label.assert_not_called()
        movies.assert_not_called()
        self.kpms.load_checkpoint.assert_called_once_with(self.project, "model-7")
        result = pd.read_parquet(result)
        self.assertEqual(len(result), 10)
        self.assertTrue(result.loc[[0, 5], result.columns.str.endswith("_probability")].isna().all().all())
        np.testing.assert_allclose(result.loc[[1, 2, 3, 4, 6, 7, 8, 9], "syllable_0_probability"], .7)
        # A rebuilt source cannot silently attach probabilities to a different hard-label frame grid.
        frames.loc[9, "seconds"] = 1.
        frames.to_parquet(source, index=False)
        with patch.dict("sys.modules", {"keypoint_moseq": self.kpms}):
            with self.assertRaisesRegex(ValueError, "frame keys differ"):
                km.fit_syllables(source, apply_checkpoint=self.project, posterior_only=True,
                                 posterior_output=self.project / "mismatched.parquet")

    def test_cli_collects_posterior_options_and_requires_checkpoint_for_only(self):
        source = self.project / "input.parquet"
        source.touch()
        with patch("markolab_segment.cli.fit_syllables", return_value=self.output) as fit:
            fit.__name__ = "fit_syllables"
            result = CliRunner().invoke(cli, ["--latent-dim=6", "--posterior-average", "--posterior-burn-in=50",
                "--posterior-samples=20", "--posterior-steps-per-sample=3", str(source)])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertTrue(fit.call_args.kwargs["posterior_average"])
            self.assertIsNone(fit.call_args.kwargs["consensus_movies"])
            self.assertEqual((fit.call_args.kwargs["posterior_burn_in"], fit.call_args.kwargs["posterior_samples"],
                              fit.call_args.kwargs["posterior_steps_per_sample"]), (50, 20, 3))
            result = CliRunner().invoke(cli, ["--latent-dim=6", "--posterior-average", "--no-consensus-movies", str(source)])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertFalse(fit.call_args.kwargs["consensus_movies"])
        with self.assertRaisesRegex(ValueError, "requires --apply-checkpoint"):
            km.fit_syllables(source, posterior_only=True)
        with self.assertRaisesRegex(ValueError, "separate from the hard-label output"):
            km.fit_syllables(source, output=self.output, posterior_average=True, posterior_output=self.output)


if __name__ == "__main__":
    unittest.main()
