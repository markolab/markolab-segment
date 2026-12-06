"""Calibrate against known measurement noise, independently of the sampler."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from click.testing import CliRunner

from markolab_segment import kpmoseq as km
from markolab_segment.cli import calibration_cli


def noisy_recordings(n=12_000, slope=-1., intercept=.25):
    rng = np.random.default_rng(41)
    coordinates, confidences, timestamps = {}, {}, {}
    for i, confidence in enumerate((.55, .65, .75)):
        key = f"recording_{i}"
        t = np.arange(n) / 100
        c = np.broadcast_to([confidence, confidence + .3], (n, 2)).copy()
        # Different landmark intercepts and confidence ranges would confound a pooled regression.
        sigma = 10**(intercept + np.array([-.3, .3])) * (c + .001001)**slope
        trajectory = np.stack([50 * t, -10 * t, 0 * t], axis=-1)[:, None, :]
        coordinates[key] = trajectory + rng.normal(size=(n, 2, 3)) * sigma[..., None]
        confidences[key], timestamps[key] = c, t
    return coordinates, confidences, timestamps


class NoiseCalibrationTests(unittest.TestCase):
    def test_recovers_slope_intercept_and_bounds_sample_memory(self):
        data = noisy_recordings()
        estimates, bins = km.estimate_noise_prior(*data, max_bin_samples=5_000)
        self.assertAlmostEqual(estimates["slope"], -1., delta=.1)
        self.assertAlmostEqual(estimates["intercept"], .25, delta=.025)
        self.assertAlmostEqual(estimates["landmark_intercepts"]["keypoint_0"], -.05, delta=.025)
        self.assertAlmostEqual(estimates["landmark_intercepts"]["keypoint_1"], .55, delta=.025)
        self.assertGreater(estimates["within_landmark_r_squared"], .95)
        self.assertTrue((bins["sampled_triplets"] == 5_000).all())
        self.assertEqual(int(bins["triplets"].sum()), 3 * 2 * (12_000 - 2))
        repeated, repeated_bins = km.estimate_noise_prior(*data, max_bin_samples=5_000)
        self.assertEqual(estimates, repeated)
        pd.testing.assert_frame_equal(bins, repeated_bins)

    def test_skips_missing_low_confidence_and_gap_spanning_triplets(self):
        xyz, confidence, times = noisy_recordings(n=1_000)
        confidence["recording_0"][100, 0] = np.nan
        confidence["recording_0"][200, 0] = .1
        xyz["recording_0"][300, 0] = np.nan
        times["recording_0"][501:] += 1
        _, bins = km.estimate_noise_prior(xyz, confidence, times, min_bin_samples=10)
        self.assertEqual(int(bins["triplets"].sum()), 3 * 2 * (1_000 - 2) - 13)

    def test_requires_confidence_variation_within_a_landmark(self):
        xyz, confidence, times = noisy_recordings(n=1_000)
        for c in confidence.values():
            c[:] = [.6, .9]
        with self.assertRaisesRegex(ValueError, "confidence variation within"):
            km.estimate_noise_prior(xyz, confidence, times)

    def test_small_timestamp_irregularities_do_not_look_like_noise(self):
        xyz, confidence, times = noisy_recordings(n=12_000)
        rng = np.random.default_rng(11)
        for key in xyz:
            t = np.r_[0, np.cumsum(np.resize([.0092, .0108], len(xyz[key]) - 1))]
            sigma = .02 * (confidence[key] + .001001)**-1
            xyz[key] = (t[:, None, None] * np.array([1500., 2000., 3000.])
                        + rng.normal(size=xyz[key].shape) * sigma[..., None])
            times[key] = t
        estimates, _ = km.estimate_noise_prior(xyz, confidence, times)
        self.assertAlmostEqual(estimates["slope"], -1., delta=.1)
        self.assertAlmostEqual(estimates["intercept"], np.log10(.02), delta=.025)
        times["recording_0"][10] = times["recording_0"][9]
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            km.estimate_noise_prior(xyz, confidence, times)

    def test_vehicle_only_cli_saves_estimates_without_importing_jax(self):
        xyz, confidence, times = noisy_recordings(n=1_000)
        parts = ["left_shoulder", "right_shoulder"]
        frames = []
        for key in xyz:
            for condition, multiplier in (("veh", 1.), ("DOI", 100.)):
                f = pd.DataFrame({"session_uuid": f"{key}-{condition}", "timestamp": times[key],
                                  "session": condition, "start_time": pd.Timestamp("2026-10-01")})
                for j, part in enumerate(parts):
                    for a, axis in enumerate("xyz"):
                        f[f"{part}_{axis}_mm"] = xyz[key][:, j, a] * multiplier
                    f[f"{part}_confidence"] = confidence[key][:, j]
                frames.append(f)
        with TemporaryDirectory() as directory, patch.object(km, "_plot_noise_calibration") as plot:
            source = Path(directory) / "input.parquet"
            pd.concat(frames).to_parquet(source, index=False)
            result = CliRunner().invoke(calibration_cli, [
                *[f"--bodypart={part}" for part in parts], "--since=2026-09-10",
                "--min-bin-samples=100", str(source),
            ])
            self.assertEqual(result.exit_code, 0, (result.output, result.exception))
            output = Path(result.stdout.strip())
            estimates = json.loads((output / "noise_calibration.json").read_text())
            self.assertEqual(estimates["skip_start_seconds"], 1)
            self.assertAlmostEqual(estimates["slope"], -1., delta=.15)
            self.assertAlmostEqual(estimates["intercept"], .25, delta=.04)
            self.assertTrue((output / "jitter_by_confidence.csv").exists())
            plot.assert_called_once()


if __name__ == "__main__":
    unittest.main()
