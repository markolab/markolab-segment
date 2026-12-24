"""Exercise the PACE argument builder without submitting jobs."""

from pathlib import Path
import re
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from markolab_segment.cli import cli, pca_cli, scan_cli


@unittest.skipUnless(shutil.which("bash"), "Bash required for Slurm wrappers")
class SlurmTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.files = [str(Path(folder.name) / name) for name in ("one 'two'.parquet", 'a $b "c".parquet')]
        for path in self.files:
            Path(path).touch()

    def job(self, task, *args, fails=False):
        script = Path(__file__).resolve().parents[1] / "scripts/kpms-slurm.sh"
        capture = r"""
            set -eu
            source "$1"
            shift
            markolab-cli() { printf '%s\0' "$@"; }
            "$@"
        """
        proc = subprocess.run(["bash", "-c", capture, "test", str(script), "make_kpmoseq_" + task, *args],
                              capture_output=True, text=True)
        if fails:
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertFalse(proc.stdout)
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        slurm = proc.stdout.rstrip("\0").split("\0")
        self.assertEqual(slurm[0], "create-slurm")
        self.assertEqual(slurm[slurm.index("--ngpus") + 1], "0" if task == "pca" else "1")
        self.assertEqual(slurm.count("--ncpus"), 1)
        self.assertEqual(slurm[slurm.index("--ncpus") + 1], "4")
        # Undo create-slurm's outer double-quoted --wrap without executing shell input.
        command = shlex.split(re.sub(r'\\([\\$"\x60])', r'\1', slurm[-1]))
        platform = "cpu" if task == "pca" else "cuda"
        self.assertEqual(command[:5], ["exec", "env", "-u", "LD_LIBRARY_PATH", f"JAX_PLATFORMS={platform}"])
        script, target = {"pca": ("markolab-segment-pca", pca_cli),
                          "kappa_scan": ("markolab-segment-kappa-scan", scan_cli),
                          "train": ("markolab-segment-train-kpms", cli)}[task]
        self.assertEqual(command[5], script)
        with target.make_context(script, command[6:]) as context:
            params = context.params
            self.assertEqual(list(map(str, params["sources"])), self.files)
        return params, slurm

    def test_shared_defaults(self):
        for task in ("pca", "kappa_scan", "train"):
            options = [] if task == "pca" else ["--latent-dim", "7"]
            params, slurm = self.job(task, *options, *self.files)
            self.assertNotIn("--interpolate-gap-frames", slurm[-1])
            self.assertEqual(params["min_segment_frames"], 25)
            self.assertEqual(params["interpolate_gap_frames"], 5)
            self.assertEqual(params["stride"], 1)
            self.assertTrue(params["single_precision"])
            self.assertEqual(params["latent_dim"], None if task == "pca" else 7)
            self.assertIsNone(params["fps"])
            self.assertIsNone(params["added_noise_level"])
        self.assertEqual(params["kappa"], 500000.)
        self.assertTrue(params["posterior_average"])
        self.assertEqual(params["apply_batch_size"], 16)

    def test_model_jobs_require_dimension_before_submission(self):
        for task in ("kappa_scan", "train"):
            self.job(task, *self.files, fails=True)
            self.job(task, "--latent-dim=0", *self.files, fails=True)

    def test_segment_overrides(self):
        for task in ("pca", "kappa_scan", "train"):
            params, _ = self.job(task, "--latent-dim=6", "--min-segment-frames=10", "--interpolate-gap-frames", "0",
                                 "--gap-factor=1.5", *self.files)
            self.assertEqual(params["min_segment_frames"], 10)
            self.assertEqual(params["interpolate_gap_frames"], 0)
            self.assertEqual(params["gap_factor"], 1.5)

    def test_pca_is_cpu_only(self):
        _, slurm = self.job("pca", *self.files)
        self.assertNotIn("--constraint", slurm)
        self.assertEqual(slurm[slurm.index("--memory") + 1], "80GB")
        self.job("pca", "--large-gpu", *self.files, fails=True)

    def test_gpu_constraints(self):
        large = {"H200", "H100", "A100-80GB"}
        for task in ("kappa_scan", "train"):
            _, slurm = self.job(task, "--latent-dim=6", *self.files)
            self.assertEqual(set(slurm[slurm.index("--constraint") + 1].split("|")),
                             large | {"A100-40GB", "L40S", "V100-32GB"})
            _, slurm = self.job(task, "--large-gpu", "--latent-dim=6", *self.files)
            self.assertEqual(set(slurm[slurm.index("--constraint") + 1].split("|")), large)

    def test_legacy_arguments_and_mixed_precision(self):
        params, _ = self.job("train", "--double-precision-ar", "--added-noise-level=.2",
                             "--apply-batch-size", "8", "--no-posterior-average", *self.files, "6", "5e5")
        self.assertEqual((params["latent_dim"], params["kappa"]), (6, 500000.))
        self.assertTrue(params["single_precision"] and params["double_precision_ar"])
        self.assertEqual(params["added_noise_level"], .2)
        self.assertFalse(params["posterior_average"])
        self.assertEqual(params["apply_batch_size"], 8)
        params, _ = self.job("kappa_scan", "--double-precision", *self.files, "7")
        self.assertEqual(params["latent_dim"], 7)
        self.assertFalse(params["single_precision"])

    def test_scan_range(self):
        flags = ["--kappa-min=1e2", "--kappa-max", "1e5", "--num-kappas=4"]
        args, _ = self.job("kappa_scan", "--latent-dim=6", *flags, *self.files)
        self.assertEqual((args["kappa_min"], args["kappa_max"], args["num_kappas"]), (100, 100000, 4))
        for task in ("pca", "train"):
            self.job(task, "--latent-dim=6", *flags, *self.files, fails=True)

    def test_overrides_and_validation(self):
        args, slurm = self.job("kappa_scan", "--large-gpu", "--ar-noise-level=.2", "--slds-noise-level", "0",
                               "--pca-noise-level=.01", "--kappa", "1e5", "--kappa=4e5", "--target-duration=.43",
                               "--error-slope", "-.5", "--confidence-threshold", ".4", "--latent-dim=6", "--", *self.files)
        self.assertEqual(args["kappas"], (100000, 400000))
        self.assertEqual((args["ar_noise_level"], args["slds_noise_level"], args["pca_noise_level"]), (.2, 0., .01))
        self.assertEqual(args["confidence_threshold"], .4)
        self.assertNotIn("L40S", slurm[slurm.index("--constraint") + 1])
        self.job("pca", "--ar-noise-level=.1", *self.files, fails=True)
        self.job("train", "--apply-batch-size=0", *self.files, fails=True)
        self.job("train", "--latent-dim=6", *self.files, "5", "500000", fails=True)
        self.job("kappa_scan", "--ar-noise-level", fails=True)
