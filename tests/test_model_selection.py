"""Independent fits share data and PCA; EML selects a model rather than averaging IDs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from click.testing import CliRunner

from markolab_segment import kpmoseq as km
from markolab_segment.cli import cli


class ModelSelectionTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.project = Path(self.directory.name)
        self.kpms = Mock()
        self.selected = {"selected": True}
        self.kpms.load_checkpoint.return_value = self.selected, {}, {}, 550
        self.kpms.expected_marginal_likelihoods.return_value = [-20., -10., -30.], [1., 2., 3.]
        self.data, self.metadata, self.pca = {}, {}, object()

    def fit(self, **options):
        config = {"ar_hypparams": {"latent_dim": 7}}
        return km._fit_models(self.kpms, self.project, config, self.data, self.metadata, self.pca,
                              training_frames=1234, **options)

    def test_gpu_peaks_are_saved_before_model_selection(self):
        device = Mock(platform="gpu")
        device.memory_stats.side_effect = [
            {"peak_bytes_in_use": gib * 2**30} for gib in (2, 3, 3, 4)
        ]
        self.data["Y"] = Mock(dtype=np.dtype("float64"))
        self.data["Y"].devices.return_value = [device]
        report = self.project / "gpu_memory.csv"

        def score_models(project_dir, model_names):
            rows = pd.read_csv(report)
            self.assertEqual(rows.stage.tolist(), model_names)
            self.assertEqual(rows.process_peak_gib.tolist(), [2, 3, 3])
            return [1, 2, 3], [0, 0, 0]

        self.kpms.expected_marginal_likelihoods.side_effect = score_models
        with patch.object(km, "_fit_model", return_value={}), patch.object(km, "_plot_eml_scores"):
            self.fit(num_models=3, parallel=False)
        rows = pd.read_csv(report)
        self.assertEqual(rows.stage.iloc[-1], "model selection")
        self.assertEqual(rows.process_peak_gib.iloc[-1], 4)
        self.assertTrue((rows.training_frames == 1234).all())
        self.assertTrue((rows.latent_dim == 7).all())
        self.assertTrue((rows.jax_precision == "float64").all())
        self.assertFalse(rows.parallel_message_passing.any())

    def test_distinct_seeds_shared_inputs_and_eml_winner(self):
        with patch.object(km, "_fit_model", return_value={}) as fit, patch.object(km, "_plot_eml_scores"):
            model, name, seed = self.fit(num_models=3, seed=4)
        self.assertIs(model, self.selected)
        self.assertEqual((name, seed), ("model-5", 5))
        self.assertEqual([c.kwargs["seed"] for c in fit.call_args_list], [4, 5, 6])
        for call in fit.call_args_list:
            self.assertIs(call.args[3], self.data)
            self.assertIs(call.args[4], self.metadata)
            self.assertIs(call.args[5], self.pca)
        self.kpms.expected_marginal_likelihoods.assert_called_once_with(
            project_dir=self.project, model_names=["model-4", "model-5", "model-6"],
        )
        self.kpms.load_checkpoint.assert_called_once_with(self.project, "model-5")
        summary = pd.read_csv(self.project / "ensemble_models.csv")
        self.assertEqual(summary.loc[summary.selected, "model_name"].tolist(), ["model-5"])
        self.assertEqual(summary.iloc[0].eml_score, -10.)

    def test_single_model_keeps_existing_path_and_skips_eml(self):
        with patch.object(km, "_fit_model", return_value=self.selected) as fit:
            result = self.fit(num_models=1, seed=3)
        self.assertEqual(result, (self.selected, "model", 3))
        self.assertEqual(fit.call_args.kwargs["seed"], 3)
        self.kpms.expected_marginal_likelihoods.assert_not_called()

    def test_nan_failure_is_recorded_and_excluded(self):
        self.kpms.expected_marginal_likelihoods.return_value = [-20., -10.], [0., 0.]
        with patch.object(km, "_fit_model", side_effect=[{}, km.SamplerNaNError("NaNs"), {}]), \
                patch.object(km, "_plot_eml_scores"):
            model, name, seed = self.fit(num_models=3)
        self.assertEqual((name, seed), ("model-2", 2))
        self.kpms.expected_marginal_likelihoods.assert_called_once_with(
            project_dir=self.project, model_names=["model-0", "model-2"],
        )
        summary = pd.read_csv(self.project / "ensemble_models.csv")
        failed = summary[summary.status == "failed"].iloc[0]
        self.assertEqual(failed.model_name, "model-1")
        self.assertFalse(failed.selected)
        self.assertEqual(failed.error, "NaNs")

    def test_insufficient_models_and_other_errors_fail_clearly(self):
        with patch.object(km, "_fit_model", side_effect=[{}, km.SamplerNaNError("NaNs")]):
            with self.assertRaisesRegex(ValueError, "at least two"):
                self.fit(num_models=2)
        self.kpms.expected_marginal_likelihoods.assert_not_called()
        with patch.object(km, "_fit_model", side_effect=ValueError("invalid data")) as fit:
            with self.assertRaisesRegex(ValueError, "invalid data"):
                self.fit(num_models=3)
            self.assertEqual(fit.call_count, 1)

    def test_invalid_eml_and_seed_overflow_are_rejected(self):
        self.kpms.expected_marginal_likelihoods.return_value = [np.nan, -10.], [0., 0.]
        with patch.object(km, "_fit_model", return_value={}):
            with self.assertRaisesRegex(ValueError, "finite score"):
                self.fit(num_models=2)
        with patch.object(km, "_fit_model") as fit:
            with self.assertRaisesRegex(ValueError, "seeds between"):
                self.fit(num_models=2, seed=2**32 - 1)
            fit.assert_not_called()

    def test_cli_collects_model_count_and_seed(self):
        source = self.project / "input.parquet"
        source.touch()
        with patch("markolab_segment.cli.fit_syllables", return_value=source) as fit:
            fit.__name__ = "fit_syllables"
            result = CliRunner().invoke(cli, ["--latent-dim=6", str(source)])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(fit.call_args.kwargs["num_models"], 5)
            self.assertTrue(fit.call_args.kwargs["posterior_average"])
            result = CliRunner().invoke(cli, ["--latent-dim=6", "--num-models=1", "--no-posterior-average", str(source)])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(fit.call_args.kwargs["num_models"], 1)
            self.assertFalse(fit.call_args.kwargs["posterior_average"])
            result = CliRunner().invoke(cli, ["--latent-dim=6", "--num-models=3", "--seed=7", str(source)])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(fit.call_args.kwargs["num_models"], 3)
            self.assertEqual(fit.call_args.kwargs["seed"], 7)


if __name__ == "__main__":
    unittest.main()
