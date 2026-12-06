"""Consensus movies preserve original labels, ranked IDs, missing frames, and cached inference."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from click.testing import CliRunner
import pyarrow.parquet as pq

from markolab_segment import kpmoseq as km
from markolab_segment.cli import cli


class ConsensusMovieTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.project = Path(self.directory.name)
        self.path = self.project / "probabilities.parquet"
        self.parts = list((*km.ANTERIOR, *km.POSTERIOR))
        self.pose = np.tile([[4., 1., 10.], [4., -1., 10.], [0., 1., 10.], [0., -1., 10.]], (6, 1, 1))
        self.frames = pd.DataFrame({"recording": ["a"] * 12, "seconds": np.arange(12) / 10})
        self.segments = {"r": (self.pose, np.arange(12), None)}
        self.model = {"params": {"pi": np.eye(3)}}
        self.config = {"bodyparts": self.parts, "use_bodyparts": self.parts, "skeleton": [],
                       "confidence_template": "{part}_confidence", "confidence_threshold": .5,
                       "added_noise_level": .001}
        self.kpms = Mock()
        self.kpms.format_data.return_value = {"Y": self.pose[None]}, {}
        probabilities = np.array([[.1, .2, .7], [.3, .6, .1], [.3, .6, .1],
                                  [.3, .6, .1], [.7, .1, .2], [.1, .2, .7]])
        mask = np.ones(12, dtype=bool)
        mask[4:6] = False
        with patch.object(km, "_posterior_marginals", return_value={"r": probabilities}):
            km._save_posterior_probabilities(
                self.kpms, self.model, self.segments, self.config, self.frames, 2, [2, 0, 1], self.path,
                model_name="model-7", model_fps=5., iteration=550, labeled_mask=mask,
            )

    def render(self, **options):
        return km._save_consensus_movies(
            self.kpms, self.project, self.segments, self.frames, self.path, self.config, 5., 2,
            [2, 0, 1], model_name="model-7", iteration=550,
            output_dir=self.project / "consensus", **options,
        )

    def test_ranked_consensus_splits_missing_model_steps_and_retains_display_tail(self):
        tail = np.full((6, 3, 3), 1000.)
        display = np.concatenate([self.pose, tail], axis=1)
        with patch.object(km, "_save_syllable_movies") as render:
            self.render(display_coordinates={"r": display}, bodyparts=[*self.parts, *km.TAIL_PARTS])
        coordinates, results = render.call_args.args[2:4]
        self.assertEqual(list(results), ["r_consensus_0", "r_consensus_3"])
        np.testing.assert_equal(results["r_consensus_0"]["syllable"], [0, 2])
        np.testing.assert_equal(results["r_consensus_3"]["syllable"], [2, 1, 0])
        np.testing.assert_allclose(results["r_consensus_3"]["posterior_probability"], [.6, .7, .7])
        self.assertEqual(results["r_consensus_3"]["model_offset"], 3)
        np.testing.assert_allclose(results["r_consensus_0"]["centroid"], [[2., 0., 10.]] * 2)
        np.testing.assert_allclose(results["r_consensus_0"]["heading"], 0)
        np.testing.assert_equal(coordinates["r_consensus_0"], display[:2])
        self.assertEqual(render.call_args.kwargs["bodyparts"], [*self.parts, *km.TAIL_PARTS])
        info = json.loads((self.project / "consensus/consensus.json").read_text())
        self.assertEqual(info["syllable_order"], [2, 0, 1])
        self.assertIn("no confidence filtering", info["sampling"])
        with self.assertRaises(FileExistsError):
            self.render()

    def test_cached_probabilities_require_matching_frames_and_checkpoint(self):
        self.frames.loc[0, "seconds"] = -.1
        with patch.object(km, "_save_syllable_movies") as render:
            with self.assertRaisesRegex(ValueError, "frame keys differ"):
                self.render()
            render.assert_not_called()
        self.assertFalse((self.project / "consensus").exists())
        self.frames.loc[0, "seconds"] = 0
        with self.assertRaisesRegex(ValueError, "do not match"):
            km._save_consensus_movies(
                self.kpms, self.project, self.segments, self.frames, self.path, self.config, 5., 2,
                [0, 1, 2], model_name="model-7", iteration=550, output_dir=self.project / "consensus",
            )

    def test_cli_posterior_average_with_syllable_movies_exports_both_calls_and_movie_sets(self):
        source = self.project / "input.parquet"
        self.frames.to_parquet(source, index=False)
        output = self.project / "applied.parquet"
        metrics = {"source": str(source), "model_fps": 5., "model_name": "model-7",
                   "final_iteration": 550, "syllable_order": [2, 0, 1]}
        (self.project / "fit_metrics.json").write_text(json.dumps(metrics))
        self.kpms.load_config.return_value = self.config
        self.kpms.load_checkpoint.return_value = self.model, {}, {}, 550
        # Model states 0 and 2 tie. Their ranked IDs are 1 and 0 respectively.
        marginals = np.tile([.45, .1, .45], (len(self.pose), 1))
        hard = pd.array([1] * 12, dtype="Int32")
        hard[4:6] = pd.NA
        prepared = self.frames.copy(), self.segments, {}, self.parts, None, {}, {}, 10.
        poses = {"r": self.pose}
        results = {"r": {"syllable": np.ones(6, dtype=int), "centroid": self.pose.mean(axis=1),
                         "heading": np.zeros(6)}}
        self.kpms.get_syllable_instances.side_effect = lambda sequences, **kw: {
            int(seq[0]): [(key, 0, len(seq))] for key, seq in sequences.items()
        }
        self.kpms.grid_movie.return_value = np.zeros((5, 32, 32, 3), dtype=np.uint8)
        self.kpms.write_video_clip.side_effect = lambda frames, path, fps: Path(path).touch()
        with patch.dict("sys.modules", {"keypoint_moseq": self.kpms, "cv2": Mock()}), \
                patch.object(km, "_prepare_recordings", return_value=prepared), \
                patch.object(km, "_posterior_marginals", return_value={"r": marginals}), \
                patch.object(km, "_label_frames", return_value=(hard, [6], poses, results)) as label, \
                patch.object(km, "_save_syllable_quality"):
            result = CliRunner().invoke(cli, [
                "--posterior-average", "--syllable-movies", "--apply-checkpoint", str(self.project),
                "--output", str(output), "--syllable-key", "hard_call", "--session-key", "recording",
                "--timestamp-key", "seconds", "--fps", "10", "--stride", "2", str(source),
            ])
        self.assertEqual(result.exit_code, 0, (result.output, result.exception))
        frame = pd.read_parquet(output)
        self.assertTrue(label.call_args.kwargs["syllable_movies"])
        pd.testing.assert_frame_equal(frame[self.frames.columns], self.frames)
        pd.testing.assert_series_equal(frame.hard_call, pd.Series([2] * 4 + [None] * 2 + [2] * 6,
                                                                 dtype="Int32", name="hard_call"))
        expected = pd.Series([0] * 4 + [None] * 2 + [0] * 6, dtype="Int32", name="consensus_syllable")
        pd.testing.assert_series_equal(frame.consensus_syllable, expected)
        posterior = pd.read_parquet(self.project / "applied_probabilities.parquet", columns=[expected.name])
        pd.testing.assert_series_equal(posterior.consensus_syllable, expected)
        for view in ("top", "side"):
            self.assertTrue((self.project / "applied_movies" / view / "syllable2.mp4").is_file())
            self.assertTrue((self.project / "applied_movies_consensus" / view / "syllable0.mp4").is_file())

    def test_existing_fit_reuses_probabilities_without_touching_original_artifacts(self):
        # Simulate a cache made before consensus calls were exported.
        legacy = self.project / "legacy.parquet"
        pq.write_table(pq.read_table(self.path).drop(["consensus_syllable"]), legacy)
        source, hard_path = self.project / "input.parquet", self.project / "syllables.parquet"
        source_frames = self.frames.copy()
        xyz = np.repeat(self.pose, 2, axis=0)
        for i, part in enumerate([*self.parts, *km.TAIL_PARTS]):
            for j, axis in enumerate("xyz"):
                source_frames[f"{part}_{axis}_mm"] = xyz[:, i, j] if i < 4 else 1000.
            source_frames[f"{part}_confidence"] = .9
        source_frames.to_parquet(source, index=False)
        hard = self.frames.copy()
        hard["syllable"] = pd.array([0, 0, 0, 0, None, None, 0, 0, 0, 0, 0, 0], dtype="Int32")
        hard.to_parquet(hard_path, index=False)
        metrics_path = self.project / "fit_metrics.json"
        metrics_path.write_text(json.dumps({"source": str(source), "syllables_output": str(hard_path),
            "model_fps": 5., "model_name": "model-7", "final_iteration": 550, "syllable_order": [2, 0, 1]}))
        km._save_preprocessing(self.project, None, fps=10., stride=2, bodyparts=self.parts, skip_start_seconds=0,
                               session_key="recording", timestamp_key="seconds", min_segment_frames=5)
        old_movie = self.project / "syllable_movies/top/syllable0.mp4"
        old_movie.parent.mkdir(parents=True)
        old_movie.write_bytes(b"original movie")
        originals = {path:path.read_bytes() for path in [old_movie, hard_path, metrics_path,
                                                        legacy]}
        self.kpms.load_config.return_value = self.config
        self.kpms.load_checkpoint.reset_mock()
        with patch.dict("sys.modules", {"keypoint_moseq": self.kpms}), \
                patch.object(km, "_fit_models") as fit, patch.object(km, "_label_frames") as label, \
                patch.object(km, "_save_posterior_probabilities") as posterior, \
                patch.object(km, "_save_syllable_movies") as render:
            km.fit_syllables(source, apply_checkpoint=self.project, posterior_only=True,
                             posterior_output=legacy, movie_include_tail=True)
        fit.assert_not_called()
        label.assert_not_called()
        posterior.assert_not_called()
        self.kpms.load_checkpoint.assert_not_called()
        self.assertEqual(render.call_count, 1)  # The separate consensus set only.
        self.assertEqual(render.call_args.kwargs["bodyparts"], [*self.parts, *km.TAIL_PARTS])
        self.assertTrue((self.project / "syllable_movies_consensus/consensus.json").exists())
        calls = pd.read_parquet(self.project / "syllable_movies_consensus/consensus.parquet")
        expected = pd.read_parquet(self.path, columns=[*self.frames.columns, "consensus_syllable"])
        pd.testing.assert_frame_equal(calls, expected)
        for path, content in originals.items():
            self.assertEqual(path.read_bytes(), content)

    def test_cli_collects_consensus_options(self):
        source = self.project / "input.parquet"
        source.touch()
        with patch("markolab_segment.cli.fit_syllables", return_value=source) as fit:
            fit.__name__ = "fit_syllables"
            result = CliRunner().invoke(cli, ["--consensus-movies", "--consensus-movie-dir",
                                              str(self.project / "new_movies"), str(source)])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertTrue(fit.call_args.kwargs["consensus_movies"])
            self.assertEqual(fit.call_args.kwargs["consensus_movie_dir"], self.project / "new_movies")


if __name__ == "__main__":
    unittest.main()
