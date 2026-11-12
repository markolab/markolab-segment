"""Movie coverage for frequent, rare, short, and boundary-only syllables."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from markolab_segment import kpmoseq as km


class SyllableMovieTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
