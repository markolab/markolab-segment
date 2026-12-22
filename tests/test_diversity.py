"""Read-only diversity diagnostics on small, CPU-only checkpoints."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
from click.testing import CliRunner

from markolab_segment.cli import diversity_cli
from markolab_segment.diversity import diagnose_diversity, _occupancy


class DiversityTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name) / "fit"
        self.run.mkdir()

    def checkpoint(self, name):
        path = self.run / name / "checkpoint.h5"
        path.parent.mkdir()
        with h5py.File(path, "w") as h:
            # After two lag frames, row one has an internal gap, row two has padding.
            h["data/mask"] = [[1, 1, 1, 1, 0, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 0]]
            for i in (10, 2, 0):
                group = h.create_group(f"model_snapshots/{i}")
                group["hypparams/ar_hypparams/nlags"] = 2
                group["hypparams/ar_hypparams/num_states"] = 100
                group["hypparams/trans_hypparams/kappa"] = 10 if i > 2 else 100
                group["states/z"] = [[0, 0, -1, 0, 0, 0], [0, 1, 1, 1, 1, 999]]
                if i == 10:
                    group["states/z"][:] = 1
        return path

    def test_all_seeds_stages_mask_bouts_and_applied_labels(self):
        self.checkpoint("model-0")
        self.checkpoint("model-1")
        (self.run / "ensemble_models.csv").write_text(
            "model_name,seed,status,eml_score,selected\nmodel-1,1,complete,5,True\n"
            "model-0,0,complete,3,False\nmodel-2,2,failed,,False\n")
        (self.run / "fit_metrics.json").write_text(json.dumps(dict(
            model_fps=50, ar_iterations=2, model_name="model-1", syllables_output="/old/path/calls.parquet")))
        (self.run / "calls_frequencies.csv").write_text("syllable,frames\n0,300\n1,99\n2,1\n")
        before = {p: p.read_bytes() for p in self.run.rglob("*") if p.is_file()}
        with patch.dict("sys.modules", {"jax": None, "jax_moseq": None, "keypoint_moseq": None}):
            result = CliRunner().invoke(diversity_cli, [str(self.run)], catch_exceptions=False)
        self.assertEqual(result.exit_code, 0, result.output)
        out = Path(result.stdout.strip())
        self.assertEqual(out.parent, self.run.parent.resolve())
        self.assertEqual(before, {p: p.read_bytes() for p in self.run.rglob("*") if p.is_file()})
        df = pd.read_csv(out / "snapshots.csv")
        self.assertEqual(df.iteration.tolist(), [0, 2, 10] * 2)
        self.assertEqual(df.stage.tolist(), ["AR", "AR", "SLDS"] * 2)
        self.assertEqual(df.loc[df.selected, "seed"].tolist(), [1] * 3)
        self.assertEqual(df.eml_score.tolist(), [3] * 3 + [5] * 3)
        self.assertEqual(df.kappa.tolist(), [100, 100, 10] * 2)
        self.assertTrue((df.frames == 10).all())
        self.assertEqual(df.bouts[:3].tolist(), [4, 4, 3])
        self.assertEqual(df.median_frames[:3].tolist(), [2.5, 2.5, 3])
        self.assertAlmostEqual(df.median_seconds[1], .05)
        self.assertEqual(df.occupied[:3].tolist(), [2, 2, 1])
        self.assertAlmostEqual(df.effective[0], np.exp(-.6 * np.log(.6) - .4 * np.log(.4)))
        self.assertEqual(df.effective[2], 1)
        report = (out / "report.txt").read_text()
        self.assertIn("400 labeled source frames, 3 occupied states, 2 common", report)
        self.assertIn("model-2 has no checkpoint", report)
        self.assertTrue((out / "diversity.png").stat().st_size)

    def test_threshold_inclusive_and_five_largest_by_count(self):
        stats = _occupancy(np.array([1, 2, 0, 90, 90, 90, 90, 37]))
        self.assertEqual(stats["occupied"], 7)
        self.assertEqual(stats["common"], 6)
        self.assertAlmostEqual(stats["top5_fraction"], 397 / 400)

    def test_single_checkpoint_and_preprocessing_fallback(self):
        path = self.checkpoint("kappa-10.0")
        (self.run / "preprocessing.json").write_text('{"fps": 100, "stride": 2}')
        self.checkpoint("kappa-20.0")
        out = diagnose_diversity(path, runs_dir=self.run.parent / "reports")
        self.assertIn("Inferred AR end at iteration 2", (out / "report.txt").read_text())
        df = pd.read_csv(out / "snapshots.csv")
        self.assertEqual(df.model.unique().tolist(), ["kappa-10.0"])
        self.assertEqual(df.model_fps.tolist(), [50] * 3)
        self.assertEqual(df.stage.tolist(), ["AR", "AR", "SLDS"])

    def test_empty_or_invalid_data(self):
        with self.assertRaisesRegex(ValueError, "No checkpoint"):
            diagnose_diversity(self.run)
        path = self.checkpoint("model")
        with h5py.File(path, "a") as h:
            h["data/mask"][:] = 0
        with self.assertRaisesRegex(ValueError, "No valid state"):
            diagnose_diversity(path)
        with h5py.File(path, "a") as h:
            h["data/mask"][:] = 1
        with self.assertRaisesRegex(ValueError, "Invalid state ID"):
            diagnose_diversity(path)
