import unittest

import numpy as np

from markolab_segment.kinematics import _turning_bias, estimate_kinematics
from markolab_segment.kpmoseq import ANTERIOR, BODY_PARTS, POSTERIOR, TAIL_PARTS


class KinematicsTests(unittest.TestCase):
    def setUp(self):
        self.parts = (*BODY_PARTS, *TAIL_PARTS, "snout")
        self.mapping = {name: i for i, name in enumerate(self.parts)}
        # Jitter the frame clock to test angular and vertical rates in real seconds.
        self.t = np.cumsum(np.tile([.009, .011, .010], 120))
        self.xyz = np.zeros((len(self.t), len(self.parts), 3))
        self.scores = np.ones(self.xyz.shape[:2])

    def measure(self):
        return estimate_kinematics(self.xyz, self.scores, self.t, self.mapping)

    def test_pivot_and_rearing_have_signed_rates_even_at_rest(self):
        yaw = 2.9 + self.t * 1.6
        for parts, sign, half_width in [(ANTERIOR, 1, 6), (POSTERIOR, -1, 4)]:
            for name, y in zip(parts, [-half_width, half_width]):
                point = self.xyz[:, self.mapping[name]]
                point[:, 0] = sign * 10 * np.cos(yaw) - y * np.sin(yaw)
                point[:, 1] = sign * 10 * np.sin(yaw) + y * np.cos(yaw)
                point[:, 2] = 10 + sign * (5 - abs(self.t - 2))
        f = self.measure()
        np.testing.assert_allclose(f.body_width_mm, 10)
        np.testing.assert_allclose(f.rearing_height_mm, 10 - 2 * abs(self.t - 2))
        np.testing.assert_allclose(f.rearing_velocity_mm_s[(self.t > .1) & (self.t < 1.9)], 2)
        np.testing.assert_allclose(f.rearing_velocity_mm_s[(self.t > 2.1) & (self.t < 3.5)], -2)
        np.testing.assert_allclose(f.body_yaw_rate_rad_s[1:-1], 1.6)
        self.assertTrue(f.turning_metrics_omega_path.isna().all())
        self.assertTrue(f.turning_bias.isna().all())
        np.testing.assert_array_equal(f.turning_valid_fraction, 0.)

    def test_path_turns_and_speed_are_split_at_dropouts_and_clock_gaps(self):
        yaw = self.t * 2.
        self.xyz[:, :, 0] = (40 * np.cos(yaw))[:, None]
        self.xyz[:, :, 1] = (40 * np.sin(yaw))[:, None]
        self.t[200:] += .5
        self.xyz[200:, :, 0] += 300
        self.scores[90, self.mapping["back_top"]] = .49
        f = self.measure()
        self.assertTrue(f.turning_metrics_omega_path.iloc[85:96].isna().all())
        self.assertTrue(f.turning_metrics_omega_path.iloc[195:205].isna().all())
        self.assertTrue(np.isnan(f.velocity_trunk_2d_mm_s[200]))
        np.testing.assert_allclose(np.nanmedian(f.turning_metrics_omega_path), 2., atol=.04)
        np.testing.assert_allclose(f.turning_bias.dropna(), 1.)
        self.assertAlmostEqual(f.sample_duration_s.sum(), self.t[199]-self.t[0] + self.t[-1]-self.t[200])

    def test_each_measure_uses_its_own_landmarks_and_keeps_missing_frames(self):
        self.xyz[:, self.mapping["left_ear"], 2] = 10
        self.xyz[:, self.mapping["right_ear"], 2] = 20
        self.xyz[:, self.mapping["snout"], 2] = 100
        self.scores[20, self.mapping["snout"]] = .49
        self.scores[21, self.mapping["left_ear"]] = np.nan
        self.scores[22, self.mapping["left_hip"]] = 0.
        self.scores[23, self.mapping["left_hip"]] = .5
        f = self.measure()
        self.assertEqual(f.centroid_head_z_mm[20], 15)
        self.assertTrue(np.isnan(f.snout_height_mm[20]))
        self.assertTrue(np.isnan(f.centroid_head_z_mm[21]))
        self.assertEqual(f.snout_height_mm[21], 100)
        self.assertTrue(np.isnan(f.body_width_mm[22]))
        self.assertTrue(np.isnan(f.rearing_height_mm[22]))
        self.assertTrue(f.rearing_velocity_mm_s.iloc[21:24].isna().all())
        self.assertEqual(f.body_width_mm[23], 0)
        self.assertTrue(f.azimuth_rads.isna().all())  # Horizontal body axis has zero length.

    def test_bias_divides_by_valid_seconds_at_irregular_timestamps(self):
        t = np.array([0., .1, .4, .5, .7, .9, 1.])
        metrics = _turning_bias(np.array([np.nan, 2., 2., 0., -2., np.nan, np.nan]), t)
        self.assertAlmostEqual(metrics["turning_valid_s"][3], .75)
        self.assertAlmostEqual(metrics["turning_valid_fraction"][3], .75)
        self.assertAlmostEqual(metrics["turning_bias"][3], (.4 - .2) / .75)
