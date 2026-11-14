"""Movie coverage for frequent, rare, short, and boundary-only syllables."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from markolab_segment import kpmoseq as km


class SyllableMovieTests(unittest.TestCase):
    def test_consensus_examples_show_bout_confidence_without_filtering(self):
        parts = list(km.TORSO_PARTS[:4])
        pose = np.arange(20 * 4 * 3, dtype=float).reshape(20, 4, 3)
        results = {"r": {"syllable": np.zeros(20, dtype=int), "centroid": pose.mean(axis=1),
                         "heading": np.zeros(20), "posterior_probability": np.full(20, .8),
                         "source_segment": "original", "model_offset": 7}}
        kpms, cv2 = Mock(), Mock()
        kpms.get_syllable_instances.return_value = {0: [("r", 5, 10)]}
        kpms.get_edges.return_value = []
        kpms.grid_movie.return_value = np.zeros((10, 192, 192, 3), dtype=np.uint8)
        with TemporaryDirectory() as directory, patch.dict("sys.modules", {"cv2": cv2}):
            km._save_syllable_movies(kpms, Path(directory), {"r": pose}, results,
                                     {"use_bodyparts": parts, "skeleton": []}, 10)
            examples = pd.read_csv(Path(directory) / "syllable_movies/examples.csv")
        self.assertEqual(cv2.putText.call_count, 40)  # Two views, ten frames, outlined text.
        self.assertEqual(cv2.putText.call_args.args[1], "mean p=0.80")
        self.assertEqual(examples.segment.tolist(), ["original"])
        self.assertEqual((examples.start_model_frame.iloc[0], examples.stop_model_frame.iloc[0]), (12, 17))
        self.assertAlmostEqual(examples.mean_posterior_probability.iloc[0], .8)
        self.assertEqual(kpms.get_syllable_instances.call_args.kwargs["min_frequency"], 0)

    def test_all_observed_syllables_render_with_distinct_examples(self):
        parts = list(km.TORSO_PARTS[:4])
        pose = np.arange(64 * len(parts) * 3, dtype=float).reshape(64, len(parts), 3)
        syllables = np.zeros(64, dtype=int)
        syllables[[0, 32, 63]] = [8, 6, 9]
        results = {"recording": {"syllable": syllables, "centroid": pose.mean(axis=1),
                                 "heading": np.zeros(64)}}
        labels = pd.array(syllables, dtype="Int32")
        _, frequencies, _ = km._reindex_syllables(labels, results, 10)
        self.assertGreater(frequencies.iloc[0].frame_fraction, .9)
        np.testing.assert_array_equal(results["recording"]["syllable"][[0, 32, 63]], [2, 1, 3])

        kpms = Mock()
        kpms.get_syllable_instances.return_value = {
            0: [("recording", start, start + 1) for start in range(10, 16)],
            1: [("recording", 32, 33)],
            2: [("recording", 0, 1)],
            3: [("recording", 63, 64)],
        }
        kpms.get_edges.return_value = []

        def grid_movie(bouts, rows, cols, **options):
            self.assertEqual(len(bouts), rows * cols)
            self.assertEqual(len(options["coordinates"]), rows * cols)
            for values in options["coordinates"].values():
                self.assertEqual(values.shape, (20, len(parts), 2))
                self.assertTrue(np.isfinite(values).all())
            return np.zeros((20, 2, 2, 3), dtype=np.uint8)

        kpms.grid_movie.side_effect = grid_movie
        with TemporaryDirectory() as directory:
            km._save_syllable_movies(
                kpms, Path(directory), {"recording": pose}, results,
                {"use_bodyparts": parts, "skeleton": []}, 20, grid=(2, 3),
            )

        options = kpms.get_syllable_instances.call_args.kwargs
        self.assertEqual(options["min_frequency"], 0)
        self.assertEqual(options["min_instances"], 1)
        self.assertEqual(options["min_instance_duration_frames"], 1)
        self.assertEqual(options["before_onset_frames"], 0)
        self.assertEqual(options["after_onset_frames"], 0)
        paths = [Path(call.args[1]) for call in kpms.write_video_clip.call_args_list]
        self.assertEqual({(p.parent.name, p.name) for p in paths},
                         {(view, f"syllable{s}.mp4") for view in ("top", "side") for s in range(4)})
        calls = kpms.grid_movie.call_args_list
        self.assertEqual([call.args[1:3] for call in calls], [(2, 3), (1, 1), (1, 1), (1, 1)] * 2)
        # Missing boundary context is padded with the nearest observed pose.
        start = calls[2].kwargs["coordinates"][0]
        end = calls[3].kwargs["coordinates"][0]
        np.testing.assert_equal(start[:5], np.repeat(start[5:6], 5, axis=0))
        np.testing.assert_equal(end[6:], np.repeat(end[5:6], 14, axis=0))

    def test_no_instances_reports_without_rendering(self):
        kpms = Mock()
        kpms.get_syllable_instances.return_value = {}
        with self.assertLogs(km.logger, level="WARNING"):
            km._save_syllable_movies(kpms, Path("unused"), {}, {}, {}, 20)
        kpms.grid_movie.assert_not_called()

    def test_display_tail_cannot_change_torso_center_or_heading(self):
        body = np.array([[[0., 1., 10.], [0., -1., 10.],
                          [5., 1., 10.], [5., -1., 10.]]])
        body = np.repeat(body, 20, axis=0)
        tail = np.full((20, 3, 3), 10000.)
        tail[:, 1] = np.nan
        options = dict(torso=list(range(4)), onset=5, heading=np.pi / 2,
                       anterior=[2, 3], posterior=[0, 1])
        aligned, centers = km._align_movie_bout(body, np.zeros((20, 3)), **options)
        with_tail, tail_centers = km._align_movie_bout(
            np.concatenate([body, tail], axis=1), np.zeros((20, 3)), **options,
        )
        np.testing.assert_equal(with_tail[:, :4], aligned)
        np.testing.assert_equal(tail_centers, centers)
        # The torso points along +x despite the unrelated supplied model heading.
        self.assertGreater(aligned[5, 2, 0] - aligned[5, 0, 0], 0)
        self.assertAlmostEqual(aligned[5, 2, 1] - aligned[5, 0, 1], 0)

    def test_display_tail_edges_and_missing_coordinates(self):
        parts = list(km.TORSO_PARTS[:4])
        display_parts = [*parts, *km.TAIL_PARTS]
        config = {"use_bodyparts": parts, "skeleton": [[parts[0], parts[1]]]}
        pose = np.arange(64 * len(display_parts) * 3, dtype=float).reshape(64, len(display_parts), 3)
        pose[:, -1] = np.nan
        results = {"r": {"syllable": np.zeros(64, dtype=int),
                         "centroid": np.zeros((64, 3)), "heading": np.zeros(64)}}
        kpms = Mock()
        kpms.get_syllable_instances.return_value = {0: [("r", 10, 20)]}
        kpms.get_edges.return_value = []
        kpms.grid_movie.return_value = np.zeros((20, 2, 2, 3), dtype=np.uint8)
        with TemporaryDirectory() as directory:
            km._save_syllable_movies(kpms, Path(directory), {"r": pose}, results,
                                     config, 20, bodyparts=display_parts)
        names, skeleton = kpms.get_edges.call_args.args
        self.assertEqual(names, display_parts)
        self.assertIn(["back_bottom", "tail_base"], skeleton)
        self.assertIn(["tail_base", "tail_middle"], skeleton)
        self.assertIn(["tail_middle", "tail_tip"], skeleton)
        self.assertEqual(config, {"use_bodyparts": parts, "skeleton": [[parts[0], parts[1]]]})
        for call in kpms.grid_movie.call_args_list:
            shown = call.kwargs["coordinates"][0]
            self.assertEqual(shown.shape, (20, len(display_parts), 2))
            self.assertTrue(np.isnan(shown[:, -1]).all())


if __name__ == "__main__":
    unittest.main()
