"""Regression tests for the AR-only perturbation. No GPU sampler required."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from click.testing import CliRunner
import numpy as np

from markolab_segment import kpmoseq as km
from markolab_segment.cli import cli, pca_cli, scan_cli


class NoiseScheduleTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "tracks.parquet"
        self.source.touch()

    def test_defaults_legacy_and_per_stage_overrides(self):
        self.assertEqual(km._noise_schedule(), {
            "pca_noise_level": .001, "ar_noise_level": .3, "slds_noise_level": .001,
        })
        for level in (0., .001, .3):
            self.assertEqual(set(km._noise_schedule(level).values()), {level})
        self.assertEqual(km._noise_schedule(.2, ar=.1, slds=0), {
            "pca_noise_level": .2, "ar_noise_level": .1, "slds_noise_level": 0.,
        })
        for key in ("added", "pca", "ar", "slds"):
            for bad in (-1, np.inf, np.nan):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    km._noise_schedule(**{key: bad})

    def test_new_models_require_explicit_dimension(self):
        for cmd, function in ((cli, km.fit_syllables), (scan_cli, km.scan_kappa)):
            result = CliRunner().invoke(cmd, [str(self.source)])
            self.assertEqual(result.exit_code, 2)
            self.assertIn("--latent-dim", result.output)
            with self.assertRaisesRegex(ValueError, "--latent-dim"):
                function(self.source)

    def test_cli_passes_dimension_and_noise_flags(self):
        for cmd, name in ((cli, "fit_syllables"), (scan_cli, "scan_kappa"), (pca_cli, "check_pca")):
            with patch("markolab_segment.cli." + name, return_value=self.root) as target:
                target.__name__ = name
                flags = ["--pca-noise-level", ".02"]
                if cmd is not pca_cli:
                    flags.extend(["--latent-dim=7", "--ar-noise-level=.12", "--slds-noise-level=0"])
                result = CliRunner().invoke(cmd, [*flags, str(self.source)])
                self.assertEqual(result.exit_code, 0, result.output)
                args = target.call_args.kwargs
                self.assertEqual(args["latent_dim"], None if cmd is pca_cli else 7)
                self.assertIsNone(args["fps"])
                self.assertEqual(args["pca_noise_level"], .02)
                if cmd is not pca_cli:
                    self.assertEqual((args["ar_noise_level"], args["slds_noise_level"]), (.12, 0.))
                    self.assertEqual(args["ar_iters"], 50)
                if cmd is cli:
                    self.assertEqual(args["apply_batch_size"], 16)
                    self.assertEqual((args["kappa"], args["ar_kappa_factor"]), (500000, 10))
                    self.assertEqual((args["fit_iters"], args["num_models"]), (500, 5))
                if cmd is scan_cli:
                    np.testing.assert_allclose(args["kappas"], np.logspace(3, 6, 10))
                    self.assertEqual((args["target_duration"], args["fit_iters"]), (.45, 100))

    def prepare(self, noise, mismatch=False):
        kpms = Mock()
        tracks = {"clip": np.zeros((18, 4, 3), np.float32)}
        confidences = {"clip": np.ones((18, 4), np.float32)}
        config = {}

        def update(project, **params):
            if "latent_dim" in params:
                config["ar_hypparams"] = {"latent_dim": params.pop("latent_dim")}
            config.update(params)

        def format_data(coords, confidences, added_noise_level, **options):
            # Eighteen ticks become two overlapping windows with two padded entries.
            indices = np.array([np.arange(11), np.minimum(np.arange(9, 20), 17)])
            y = coords.pop("clip")[indices] + added_noise_level
            scores = confidences.pop("clip")[indices]
            mask = np.ones((2, 11))
            mask[1, -2:] = 0
            if mismatch and added_noise_level == noise["ar_noise_level"]:
                scores = scores * .7
            return {"Y": y, "mask": mask, "conf": scores}, (["clip"] * 2, [[0, 11], [9, 18]])

        kpms.setup_project.side_effect = kpms.update_config.side_effect = update
        kpms.load_config.side_effect = lambda project: config.copy()
        kpms.format_data.side_effect = format_data
        kpms.estimate_sigmasq_loc.return_value = 2.
        kpms.fit_pca.return_value = SimpleNamespace(
            components_=np.zeros((3, 12)), explained_variance_ratio_=[.75, .18, .07],
        )
        with patch.object(km, "_save_pca_scree"):
            prepared = km._prepare_fit(kpms, self.root, tracks, list(km.ANTERIOR + km.POSTERIOR),
                                       km.ANTERIOR, km.POSTERIOR, 100., 3,
                                       confidences=confidences, noise=noise)
        self.assertIn("clip", tracks)
        self.assertIn("clip", confidences)
        self.assertEqual(json.loads((self.root / "noise_schedule.json").read_text()), noise)
        self.assertEqual(config["ar_hypparams"]["latent_dim"], 3)
        self.assertEqual(config["nlags"], 3)
        self.assertEqual(config["PCA_fitting_num_frames"], 20)
        self.assertEqual(kpms.fit_pca.call_args.kwargs["PCA_fitting_num_frames"], 20)
        self.assertEqual(config["added_noise_level"], noise["slds_noise_level"])
        np.testing.assert_allclose(kpms.fit_pca.call_args.kwargs["Y"], noise["pca_noise_level"])
        np.testing.assert_allclose(kpms.estimate_sigmasq_loc.call_args.args[0], noise["pca_noise_level"])
        return kpms, prepared

    def test_only_initial_latents_see_ar_coordinates(self):
        for noise in (km._noise_schedule(), km._noise_schedule(.0, ar=.15, slds=.02),
                      km._noise_schedule(.1, slds=.003), km._noise_schedule(.001)):
            with self.subTest(noise=noise):
                kpms, (config, data, metadata, pca, ar_y) = self.prepare(noise)
                self.assertEqual(kpms.format_data.call_count, len(set(noise.values())))
                kpms.fit_model.return_value = {}, "model"
                kpms.load_checkpoint.side_effect = [({}, data, metadata, i) for i in (2, 5)]
                km._fit_model(kpms, self.root, config, data, metadata, pca,
                              ar_y=ar_y, ar_noise_level=noise["ar_noise_level"],
                              kappa=100, ar_kappa_factor=10, ar_iters=2, fit_iters=3,
                              parallel=None, verbose=False)
                call = kpms.init_model.call_args
                np.testing.assert_allclose(call.args[0]["Y"], noise["ar_noise_level"])
                self.assertEqual(call.kwargs["added_noise_level"], noise["ar_noise_level"])
                self.assertEqual(kpms.fit_model.call_count, 2)
                for fit in kpms.fit_model.call_args_list:
                    self.assertIs(fit.args[1], data)
                    np.testing.assert_allclose(fit.args[1]["Y"], noise["slds_noise_level"])
                    self.assertEqual(fit.kwargs["added_noise_level"], noise["slds_noise_level"])

    def test_rejects_confidence_misalignment(self):
        with self.assertRaisesRegex(ValueError, "confidences"):
            self.prepare(km._noise_schedule(), mismatch=True)
