"""CPU data screening, matched setting comparisons, and checkpoint-only AR calculations."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from click.testing import CliRunner
import h5py
import numpy as np
import pandas as pd

from markolab_segment.cli import diagnostics_cli
from markolab_segment.diagnostics import diagnose_stability, _ar_conditions
from markolab_segment import kpmoseq as km


class StabilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "data.parquet"

    def frames(self, ticks, session="mouse"):
        ticks = np.asarray(ticks)
        frames = pd.DataFrame({"session_uuid": session, "timestamp": 100 + ticks / 100})
        for j, part in enumerate(km.BODY_PARTS):
            for axis in "xyz":
                frames[f"{part}_{axis}_mm"] = float(j)
            frames[f"{part}_confidence"] = .9
        return frames

    def test_cpu_report_includes_rejected_segments_and_consecutive_missing_windows(self):
        frames = self.frames(np.arange(350))
        frames.loc[40:99, "right_ear_confidence"] = .2
        frames.loc[200, "left_hip_y_mm"] = 100.
        frames.loc[310, [f"{p}_x_mm" for p in km.BODY_PARTS]] = np.nan
        short = self.frames(np.arange(24), "short")
        missing = self.frames(np.arange(25), "absent")
        missing["left_ear_confidence"] = 0
        pd.concat([frames, short, missing]).to_parquet(self.source, index=False)
        before = self.source.read_bytes()
        with patch.dict("sys.modules", {"jax": None, "keypoint_moseq": None}):
            result = CliRunner().invoke(diagnostics_cli, [
                "--skip-start-seconds", "0", "--coordinate-scale", "100", "--min-segment-frames", "25",
                "--stride", "1", str(self.source),
            ], catch_exceptions=False)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.source.read_bytes(), before)
        run = Path(result.stdout.strip())
        info = json.loads((run / "summary.json").read_text())
        self.assertEqual(info["segment_counts"], {"kept": 1, "absent_landmark": 1, "short": 1})
        self.assertEqual(info["training_frames"], 350)
        self.assertEqual(info["all_missing_frames"], 1)
        self.assertEqual(info["multiple_missing_frames"], 1)
        self.assertAlmostEqual(info["missing_fraction_by_landmark"]["right_ear"], 61 / 399)
        self.assertAlmostEqual(info["fractions_shorter_than_seconds"]["0.5"], 2 / 3)
        events = pd.read_csv(run / "review.csv")
        self.assertEqual(set(events.kind), {"jump", "near_stationary", "missing"})
        self.assertEqual(events.loc[events.kind == "jump", "landmark"].tolist(), ["left_hip"])
        event = events.loc[events.kind == "missing"].iloc[0]
        self.assertAlmostEqual(event.start, 100.4)
        self.assertEqual((event.landmark, event.frames), ("right_ear", 60))
        self.assertIn("Timestamp gap", (run / "report.txt").read_text())
        self.assertEqual(len(info["pca_eigenvalues"]), 27)

    def test_settings_match_real_preprocessing_at_stride_and_obey_loss_budget(self):
        frames = self.frames(np.r_[0:1000, 1004:3000, 4000:4022])
        frames.loc[310:340, "left_ear_confidence"] = .1
        frames.to_parquet(self.source)
        options = dict(fps=100, stride=2, skip_start_seconds=0)
        run = diagnose_stability(self.source, **options)
        table = pd.read_csv(run / "settings.csv")
        for row in table.itertuples():
            _, segments, training, *_ = km._prepare_recordings(
                self.source, min_segment_frames=row.min_segment_frames, gap_factor=row.gap_factor,
                interpolate_gap_frames=row.interpolate_gap_frames, **options,
            )
            self.assertEqual(row.source_rows, sum(len(ids) for _, ids, _ in segments.values()))
            self.assertEqual(row.model_frames, sum(map(len, training.values())))
            self.assertEqual(row.segments, len(segments))
        best = table.loc[table.recommended].iloc[0]
        self.assertEqual(best.min_segment_frames, 25)
        # At stride two, restarting the AR history costs six source frames.
        self.assertEqual(best.bridged_source_frames, 4)
        split = table[(table.min_segment_frames == 25) & (table.interpolate_gap_frames == 0)].iloc[0]
        self.assertEqual(split.extra_splits, 1)
        self.assertEqual(split.gap_cost_source_frames, 6)
        self.assertEqual(best.short_segments, 0)
        strict = diagnose_stability(self.source, max_loss_fraction=0, **options)
        table = pd.read_csv(strict / "settings.csv")
        self.assertTrue(table.loc[table.current, "recommended"].item())

    def test_bridge_isolated_drops_but_split_a_longer_gap(self):
        # All candidates meet the loss budget. Only the five-frame gap is worth splitting.
        ticks = np.delete(np.arange(10_000), [1000, 2000, 3000, 4000, *range(5000, 5005)])
        self.frames(ticks).to_parquet(self.source)
        run = diagnose_stability(self.source, fps=100, stride=1, skip_start_seconds=0)
        table = pd.read_csv(run / "settings.csv")
        best = table.loc[table.recommended].iloc[0]
        self.assertEqual((best.segments, best.extra_splits, best.bridged_source_frames), (2, 1, 4))
        self.assertEqual(best.gap_cost_source_frames, 7)
        self.assertIn("Retained segments change from 1 to 2", (run / "report.txt").read_text())

    def test_no_usable_segments_still_produces_review(self):
        self.frames(np.arange(8)).to_parquet(self.source)
        run = diagnose_stability(self.source, fps=100, skip_start_seconds=0)
        info = json.loads((run / "summary.json").read_text())
        self.assertEqual(info["training_frames"], 0)
        self.assertEqual(info["suggested_flags"], "")
        self.assertIsNone(info["pca_covariance_condition"])

    def test_checkpoint_uses_lags_intercept_and_prior_without_crossing_boundaries(self):
        checkpoint = self.root / "checkpoint.h5"
        with h5py.File(checkpoint, "w") as h:
            h["data/mask"] = [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]
            for iteration in [8, 12]:
                group = h.create_group(f"model_snapshots/{iteration}")
                group["states/x"] = np.array([[1, 2, 3, 4, 999], [6, 7, 8, 9, 10.]])[..., None]
                group["states/z"] = [[0, 1, -1], [0, 0, 0]]
                group["hypparams/ar_hypparams/K_0"] = np.eye(3) * 10
                group["hypparams/ar_hypparams/nlags"] = 2
                group["hypparams/ar_hypparams/num_states"] = 3
            h["model_snapshots/8/states/x"][:] = 200
        before = checkpoint.read_bytes()
        info, states = _ar_conditions(checkpoint, None)
        self.assertEqual(info["iteration"], 12)
        self.assertEqual(states.frames.tolist(), [4, 1, 0])
        predictors = np.array([[1, 2, 1], [6, 7, 1], [7, 8, 1], [8, 9, 1]])
        expected = np.linalg.cond(predictors.T @ predictors + .1 * np.eye(3))
        self.assertAlmostEqual(states.regularized_condition[0], expected)
        self.frames(np.arange(50)).to_parquet(self.source)
        run = diagnose_stability(self.source, checkpoint=checkpoint, iteration=8, skip_start_seconds=0)
        self.assertIn("--double-precision", (run / "report.txt").read_text())
        self.assertEqual(len(pd.read_csv(run / "ar_states.csv")), 3)
        self.assertEqual(before, checkpoint.read_bytes())
        with self.assertRaisesRegex(ValueError, "iteration 4"):
            _ar_conditions(checkpoint, 4)
