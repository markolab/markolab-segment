"""Confidence masking and propagation without running the GPU sampler."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from click.testing import CliRunner

from markolab_segment import kpmoseq as km
from markolab_segment.cli import cli, pca_cli, scan_cli


class ConfidenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.source = Path(self.directory.name) / "input.parquet"
        self.parts = (*km.ANTERIOR, *km.POSTERIOR)
        rows = []
        for mouse, width in (("a", 10), ("b", 20)):
            for treatment in ("veh", "doi"):
                for frame in range(24):
                    row = {"session_uuid": f"{mouse}-{treatment}", "subject": mouse,
                           "session": treatment, "timestamp": frame / 10}
                    for index, part in enumerate(self.parts):
                        outlier = mouse == "a" and treatment == "veh" and frame < 16
                        size = 100 if outlier else width * (1 if index < 2 else .6)
                        row.update({f"{part}_x_mm": float(frame),
                                    f"{part}_y_mm": (-1 if index % 2 else 1) * size / 2,
                                    f"{part}_z_mm": 10.,
                                    f"{part}_confidence": .1 if outlier else .9})
                    rows.append(row)
        self.frames = pd.DataFrame(rows)

    def prepare(self, *, skip_start_seconds=0, **options):
        self.frames.to_parquet(self.source, index=False)
        return km._prepare_recordings(
            self.source, bodyparts=self.parts, fps=10, stride=1, min_segment_frames=4,
            skip_start_seconds=skip_start_seconds, **options,
        )

    def test_mask_precedes_vehicle_size_calibration(self):
        _, segments, _, _, normalization, scores, *_ = self.prepare(size_normalize=True)
        self.assertEqual(normalization["size_factors"], {"a": 1.5, "b": .75})
        pose = segments["recording_0_segment_0"][0]
        self.assertTrue(np.isnan(pose[:16]).all())
        self.assertTrue((scores["recording_0_segment_0"][:16] == 0).all())
        np.testing.assert_allclose(np.linalg.norm(pose[16:, 0] - pose[16:, 1], axis=-1), 15)

        # Hip confidences are still required and masked when only shoulders are modeled.
        _, _, _, _, normalization, *_ = km._prepare_recordings(
            self.source, bodyparts=km.ANTERIOR, fps=10, stride=1,
            min_segment_frames=4, size_normalize=True,
        )
        self.assertEqual(normalization["size_factors"], {"a": 1.5, "b": .75})

    def test_coordinate_scale_applies_once_to_clips_and_full_segments(self):
        options = dict(size_normalize=True, train_seconds=.6)
        keys, segments, training, _, normalization, scores, *_ = self.prepare(**options)
        scaled_keys, scaled, clips, _, norm, conf, *_ = self.prepare(coordinate_scale=10, **options)
        pd.testing.assert_frame_equal(scaled_keys, keys)
        self.assertEqual(norm, normalization)
        for key, (pose, rows, _) in segments.items():
            np.testing.assert_allclose(scaled[key][0], pose * 10)
            np.testing.assert_array_equal(scaled[key][1], rows)
        for key, pose in training.items():
            np.testing.assert_allclose(clips[key], pose * 10)
        for key, values in scores.items():
            np.testing.assert_array_equal(conf[key], values)
        for scale in (0, -1, np.inf, np.nan):
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "Coordinate scale"):
                km._prepare_recordings(self.source, coordinate_scale=scale)

    def test_cutoff_missing_scores_and_custom_columns(self):
        column = "left_shoulder_confidence"
        self.frames.loc[24:29, column] = [.1, .5, .8, np.nan, np.inf, 1.2]
        self.frames = self.frames.rename(columns={f"{part}_confidence": f"score_{part}"
                                                 for part in self.parts})
        _, segments, _, _, _, scores, *_ = self.prepare(confidence_template="score_{part}")
        key = "recording_1_segment_0"
        pose = segments[key][0]
        self.assertTrue(np.isnan(pose[[0, 3, 4], 0]).all())
        self.assertTrue(np.isfinite(pose[[1, 2, 5], 0]).all())
        np.testing.assert_allclose(scores[key][:6, 0], [0, .5, .8, 0, 0, 1.2])
        with self.assertRaisesRegex(ValueError, "confidence-template"):
            km._prepare_recordings(self.source, bodyparts=self.parts)
        with self.assertRaisesRegex(ValueError, "Confidence threshold"):
            self.prepare(confidence_threshold=np.nan)

    def test_split_parquets_share_normalization_and_preserve_frame_order(self):
        keys, segments, _, _, normalization, scores, *_ = self.prepare(size_normalize=True, skip_start_seconds=1)
        inputs = [self.source.with_name("vehicle-first.parquet"), self.source.with_name("rest.parquet")]
        # Split inside a recording. The second file also has an unrelated column.
        self.frames.iloc[:20].to_parquet(inputs[0])
        self.frames.iloc[20:].assign(extra=1).to_parquet(inputs[1])
        options = dict(bodyparts=self.parts, fps=10, stride=1, min_segment_frames=4, size_normalize=True)
        joint_keys, joint_segments, _, _, joint_normalization, joint_scores, *_ = km._prepare_recordings(inputs, **options)
        pd.testing.assert_frame_equal(joint_keys, keys)
        self.assertEqual(joint_normalization, normalization)
        self.assertEqual(joint_segments.keys(), segments.keys())
        for key, (pose, rows, _) in segments.items():
            self.assertEqual(keys.timestamp.iloc[rows[0]], 1.)
            np.testing.assert_allclose(joint_segments[key][0], pose, equal_nan=True)
            np.testing.assert_array_equal(joint_segments[key][1], rows)
            np.testing.assert_array_equal(joint_scores[key], scores[key])
        with self.assertRaisesRegex(ValueError, "uniquely identify each frame"):
            km._prepare_recordings([self.source, inputs[1]], **options)
        self.frames.drop(columns="left_hip_confidence").to_parquet(inputs[1])
        with self.assertRaisesRegex(ValueError, r"rest\.parquet.*left_hip_confidence"):
            km._prepare_recordings(inputs, **options)

    def test_vehicle_scale_is_fixed_across_treatments_and_all_xyz_axes(self):
        # A drug-induced width change must survive normalization.
        self.frames.loc[self.frames.session == "doi", "left_shoulder_z_mm"] += 3
        _, segments, _, _, normalization, *_ = self.prepare(size_normalize=True)
        for recording, (_, group) in enumerate(self.frames.groupby("session_uuid", sort=False)):
            raw = group[[f"{p}_{a}_mm" for p in self.parts for a in "xyz"]].to_numpy().reshape(-1, 4, 3)
            pose = segments[f"recording_{recording}_segment_0"][0]
            factor = normalization["size_factors"][group.subject.iloc[0]]
            # Compare landmark offsets, including the drug-induced Z change.
            np.testing.assert_allclose(pose[-1] - pose[-1, 1],
                                       (raw[-1] - raw[-1, 1]) * factor)
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            self.prepare(size_normalize=True, size_factors={"a": -1., "b": 1.})

    def test_training_clip_with_no_observed_landmark_is_skipped(self):
        _, segments, training, *_ = self.prepare(train_seconds=.6)
        self.assertIn("recording_0_segment_0", segments)
        self.assertNotIn("recording_0_segment_0_clip_0", training)
        self.assertIn("recording_0_segment_0_clip_1", training)
        self.assertTrue(all(np.isfinite(pose).all(axis=2).any(axis=0).all()
                            for pose in training.values()))

    def test_tolerated_timestamp_gaps_preserve_the_model_clock(self):
        recording = self.frames.session_uuid == "a-doi"
        self.frames.loc[recording & (self.frames.timestamp >= 1.2), "timestamp"] += .6
        self.frames.loc[recording & (self.frames.timestamp >= .6), "timestamp"] += .5
        _, segments, _, _, _, scores, *_ = self.prepare()
        key = "recording_1_segment_0"
        pose, rows, indices = segments[key]
        self.assertEqual((len(pose), len(rows)), (17, 12))
        self.assertTrue(np.isnan(pose[6:11]).all())
        self.assertTrue((scores[key][6:11] == 0).all())
        self.assertEqual(indices[6], 11)
        self.assertEqual(len(segments["recording_1_segment_1"][0]), 12)
        _, segments, *_ = self.prepare(interpolate_gap_frames=0)
        self.assertEqual(len(segments[key][0]), 6)

    def test_partial_xyz_observation_is_masked_as_one_keypoint(self):
        self.frames.loc[24, "left_shoulder_x_mm"] = np.nan
        _, segments, _, _, _, scores, *_ = self.prepare()
        self.assertTrue(np.isnan(segments["recording_1_segment_0"][0][0, 0]).all())
        self.assertEqual(scores["recording_1_segment_0"][0, 0], 0)

    def test_confidences_follow_gap_grid_and_training_clips(self):
        times = np.array([0, .1, .2, .5, .6, .7, .8])
        pose = np.arange(7 * 4 * 3, dtype=float).reshape(7, 4, 3)
        scores = np.full((7, 4), .8)
        _, sampled, indices, sampled_scores = km._sample_segment(
            times, pose, 2, np.array([0, 1, 2, 5, 6, 7, 8]), scores,
        )
        self.assertTrue(np.isnan(sampled[2]).all())
        self.assertTrue((sampled_scores[2] == 0).all())
        np.testing.assert_equal(sampled_scores[[0, 1, 3, 4]], .8)
        np.testing.assert_array_equal(indices, [0, 0, 1, 2, 3, 3, 4])

        _, _, training, _, _, confidences, *_ = self.prepare(train_seconds=.6)
        for key, clip in training.items():
            self.assertEqual(confidences[key].shape, clip.shape[:2])
            np.testing.assert_array_equal(confidences[key] == 0, np.isnan(clip).any(axis=-1))

    def test_model_and_labeling_receive_actual_confidences(self):
        _, segments, training, parts, _, confidences, *_ = self.prepare()
        kpms = Mock()
        config = {}
        kpms.setup_project.side_effect = lambda project, **kwargs: config.update(kwargs)
        kpms.load_config.side_effect = lambda project: config.copy()
        kpms.update_config.side_effect = lambda project, **kwargs: config.update(
            cen_hypparams={"sigmasq_loc": kwargs["sigmasq_loc"]})
        kpms.format_data.return_value = ({"Y": np.zeros((1, 24, 4, 3)),
                                         "mask": np.ones((1, 24))}, {})
        kpms.estimate_sigmasq_loc.return_value = 2.
        kpms.fit_pca.return_value = SimpleNamespace(components_=np.zeros((10, 12)))
        for level in (0., .3):
            with self.subTest(added_noise_level=level), patch.object(km, "_save_pca_scree"):
                result, *_ = km._prepare_model(
                    kpms, self.source.parent, training, parts, km.ANTERIOR, km.POSTERIOR,
                    10, 6, confidences=confidences, error_slope=-1., error_intercept=.5,
                    added_noise_level=level,
                )
                self.assertEqual(result["added_noise_level"], level)
                self.assertEqual(kpms.format_data.call_args.kwargs["added_noise_level"], level)
        self.assertEqual(result["error_estimator"], {"slope": -1., "intercept": .5})
        for key, values in kpms.format_data.call_args.kwargs["confidences"].items():
            np.testing.assert_equal(values, confidences[key])

        key = "recording_1_segment_0"
        kpms.apply_model.return_value = {key: {"syllable": np.zeros(24, dtype=int)}}
        utils = SimpleNamespace(get_durations=lambda states: np.array([len(states)]))
        with patch.dict("sys.modules", {"jax_moseq.utils": utils}):
            km._label_frames(kpms, {}, {key: segments[key]}, result, 96, 1, 1, None, False,
                             confidences=confidences)
        np.testing.assert_equal(kpms.format_data.call_args.kwargs["confidences"][key], confidences[key])
        self.assertEqual(kpms.format_data.call_args.kwargs["added_noise_level"], .3)

    def test_added_noise_rejects_negative_or_nonfinite_values(self):
        kpms = Mock()
        for level in (-.1, np.nan, np.inf):
            with self.subTest(level=level), self.assertRaisesRegex(ValueError, "Added noise level"):
                km._prepare_model(kpms, self.source.parent, {}, self.parts,
                                  km.ANTERIOR, km.POSTERIOR, 10, 6, added_noise_level=level)
        kpms.setup_project.assert_not_called()

    def test_display_tail_preserves_model_inputs_scaling_and_gap_alignment(self):
        for index, part in enumerate(km.TAIL_PARTS):
            for axis in "xyz":
                self.frames[f"{part}_{axis}_mm"] = 1000. + index
            # A completely untracked display landmark must not exclude any model segments.
            self.frames[f"{part}_confidence"] = .1 if index == 1 else .9
        self.frames = self.frames[self.frames.timestamp.ne(.7)]
        options = dict(size_normalize=True, interpolate_gap_frames=2, train_seconds=.6)
        baseline = self.prepare(**options)
        displayed = self.prepare(movie_include_tail=True, **options)
        pd.testing.assert_frame_equal(baseline[0], displayed[0])
        self.assertEqual(baseline[3:5], displayed[3:5])
        self.assertEqual(baseline[1].keys(), displayed[1].keys())
        for key, (pose, rows, labels) in baseline[1].items():
            np.testing.assert_equal(displayed[1][key][0], pose)
            np.testing.assert_equal(displayed[1][key][1], rows)
            np.testing.assert_equal(displayed[1][key][2], labels)
            np.testing.assert_equal(displayed[5][key], baseline[5][key])
            shown = displayed[6][key]
            self.assertEqual(shown.shape, (len(pose), len(self.parts) + 3, 3))
            self.assertTrue(np.isnan(shown[:, len(self.parts) + 1]).all())
            self.assertTrue(np.isnan(shown[7]).all())
        for key in baseline[2]:
            np.testing.assert_equal(displayed[2][key], baseline[2][key])
        # Model-only center at this frame is [20, 0, 10]; mouse a has scale 1.5.
        shown = displayed[6]["recording_1_segment_0"]
        np.testing.assert_allclose(shown[20, len(self.parts)], [1490, 1500, 1495])

        # Already-modeled tail landmarks are displayed once, with identical model inputs.
        self.frames["tail_middle_confidence"] = .9
        baseline = self.prepare(include_tail=True, size_normalize=True)
        displayed = self.prepare(include_tail=True, movie_include_tail=True, size_normalize=True)
        self.assertEqual(displayed[3], [*self.parts, *km.TAIL_PARTS])
        for key, (pose, _, _) in baseline[1].items():
            np.testing.assert_equal(displayed[1][key][0], pose)
            self.assertEqual(displayed[6][key].shape, pose.shape)

    def test_labeling_keeps_display_tail_out_of_sampler(self):
        _, segments, _, parts, _, confidences, *_ = self.prepare()
        key = "recording_1_segment_0"
        pose = segments[key][0]
        display = np.concatenate([pose, np.full((len(pose), 3, 3), np.nan)], axis=1)
        kpms = Mock()
        kpms.format_data.return_value = ({"Y": pose[None]}, {})
        kpms.apply_model.return_value = {key: {
            "syllable": np.zeros(len(pose), dtype=int), "centroid": pose.mean(axis=1),
            "heading": np.zeros(len(pose)),
        }}
        utils = SimpleNamespace(get_durations=lambda states: np.array([len(states)]))
        with patch.dict("sys.modules", {"jax_moseq.utils": utils}):
            *_, movie_coords, _ = km._label_frames(
                kpms, {}, {key: segments[key]}, {"bodyparts": parts}, 96, 1, 1, None, False,
                confidences=confidences, syllable_movies=True, display_coordinates={key: display},
            )
        self.assertEqual(kpms.format_data.call_args.args[0][key].shape[1], len(parts))
        self.assertEqual(movie_coords[key].shape[1], len(parts) + 3)
        self.assertTrue(np.isnan(movie_coords[key][:, len(parts):]).all())

    def test_all_commands_collect_recording_options(self):
        self.frames.to_parquet(self.source)
        options = ["--stride=1", "--train-seconds=45", "--confidence-threshold=.6", "--confidence-template=score_{part}",
                   "--error-slope=-1", "--error-intercept=.5", "--added-noise-level=.2", str(self.source)]
        for command, function in ((cli, "fit_syllables"), (scan_cli, "scan_kappa"),
                                  (pca_cli, "check_pca")):
            with self.subTest(command=command.name), patch(
                f"markolab_segment.cli.{function}", return_value=self.source,
            ) as run:
                run.__name__ = function
                result = CliRunner().invoke(command, ["--latent-dim=6", *options])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(run.call_args.kwargs["stride"], 1)
                self.assertEqual(run.call_args.kwargs["train_seconds"], 45)
                self.assertEqual(run.call_args.kwargs["confidence_threshold"], .6)
                self.assertEqual(run.call_args.kwargs["confidence_template"], "score_{part}")
                self.assertEqual(run.call_args.kwargs["error_slope"], -1.)
                self.assertEqual(run.call_args.kwargs["error_intercept"], .5)
                self.assertEqual(run.call_args.kwargs["added_noise_level"], .2)
                result = CliRunner().invoke(command, ["--latent-dim=6", str(self.source)])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertIsNone(run.call_args.kwargs["added_noise_level"])  # Defaults vary by stage.
                self.assertEqual(run.call_args.kwargs["stride"], 3)
                self.assertEqual(run.call_args.kwargs["interpolate_gap_frames"], 5)
                self.assertEqual(run.call_args.kwargs["skip_start_seconds"], 1)


if __name__ == "__main__":
    unittest.main()
