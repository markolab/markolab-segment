"""Run sequential kappa scans on one GPU and record NaNs by candidate.

    python scripts/kpms-nan-grid.py --latent-dim 6 --kappa 100 --kappa 1000 FILE [FILE ...]

Repeat --noise, --scale or --precision to replace that axis. Other arguments
go to markolab-segment-kappa-scan, including --stride and --seed.
Without --kappa the normal ten candidates are used.
"""

import argparse
import csv
from itertools import product
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile


DEFAULT_NOISE_LEVELS = (0.001, 0.003, 0.01, 0.03, 0.05, 0.1)
PRECISIONS = {"single": "--single-precision", "mixed": "--double-precision-ar", "double": "--double-precision"}


def collect(directory, code):
    def rows(name):
        path = directory / name
        if path.exists():
            with path.open(newline="") as stream:
                yield from csv.DictReader(stream)

    peaks = {r["stage"]: r["process_peak_gib"] for r in rows("gpu_memory.csv")}
    results = list(rows("fit_status.csv"))
    if code or not results:
        results.append(dict(status="error", error=f"Scan exit {code}. See {directory.name}/scan.log"))
    for row in results:
        row["process_peak_gib"] = peaks.get(f"kappa-{row.get('kappa')}", "")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False, usage="%(prog)s [options] [scan options] FILE [FILE ...]")
    parser.add_argument("--latent-dim", type=int, required=True, help="Number of pose PCs chosen after PCA")
    parser.add_argument("--noise", type=float, action="append",
                        help=f"Added noise half-width (default {', '.join(map(str, DEFAULT_NOISE_LEVELS))})")
    parser.add_argument("--scale", type=float, action="append", help="Coordinate multiplier (default 1, 10, 100, 1000)")
    parser.add_argument("--precision", choices=PRECISIONS, action="append", help="Default all three modes")
    parser.add_argument("--max-frames", type=int, default=12_000,
                        help="First input frames across all files before trimming (default 12000, 0 for all)")
    parser.add_argument("--tmp-dir", type=Path, help="Parent of a fresh test directory (default system temp)")
    parser.add_argument("--keep-checkpoints", action="store_true", help="Retain large HDF5 files for replay")
    parser.add_argument("--dry-run", action="store_true", help="Print the scan commands without running them")
    args, scan = parser.parse_known_args()
    if not scan:
        parser.error("Provide the input Parquet file(s).")
    if args.latent_dim < 1:
        parser.error("--latent-dim must be positive.")
    if args.max_frames < 0:
        parser.error("--max-frames must be nonnegative.")
    if any(not math.isfinite(v) or v < 0 for v in args.noise or []):
        parser.error("Noise levels must be finite and nonnegative.")
    if any(not math.isfinite(v) or v <= 0 for v in args.scale or []):
        parser.error("Scales must be finite and positive.")
    reserved = {"--added-noise-level", "--coordinate-scale", "--runs-dir", "--output", *PRECISIONS.values()}
    for arg in scan:
        if arg.split("=")[0] in reserved:
            parser.error(f"The grid controls {arg}. Use --noise, --scale, --precision or --tmp-dir.")

    grid = list(product(args.noise or DEFAULT_NOISE_LEVELS, args.scale or [1, 10, 100, 1000],
                        args.precision or PRECISIONS))
    env = os.environ.copy()
    # Use this checkout's scan command even when the environment has an older install.
    src = Path(__file__).resolve().parents[1] / "src"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(src), env.get("PYTHONPATH"))))
    env.setdefault("JAX_PLATFORMS", "cuda")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if env["JAX_PLATFORMS"] == "cuda":
        env.pop("LD_LIBRARY_PATH", None)  # Match the PACE scan wrapper.
    if not args.dry_run:
        if args.tmp_dir:
            args.tmp_dir.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="kpms-nan-grid-", dir=args.tmp_dir)).resolve()
        print(f"Results in {root}", flush=True)
    failed = False
    for i, (noise, scale, precision) in enumerate(grid, 1):
        name = f"{i:02d}_noise-{noise:g}_scale-{scale:g}_{precision}"
        cmd = ["markolab-segment-kappa-scan", "--latent-dim", str(args.latent_dim),
               "--continue-on-nan", "--added-noise-level", str(noise),
               "--coordinate-scale", str(scale), PRECISIONS[precision], "--max-frames", str(args.max_frames), *scan]
        if args.dry_run:
            print(shlex.join(cmd))
            continue
        directory = root / name
        directory.mkdir()
        print(f"[{i}/{len(grid)}] {name}", flush=True)
        with tempfile.TemporaryDirectory(dir=directory) as scratch, (directory / "scan.log").open("w") as log:
            runs = directory if args.keep_checkpoints else Path(scratch)
            command = [cmd[0], "--runs-dir", str(runs), *cmd[1:]]
            print(shlex.join(command), file=log, flush=True)
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            # Keep the small scan outputs even when checkpoints live only for this trial.
            for path in runs.glob("*_kappa_scan/*"):
                if path.is_file():
                    shutil.copy2(path, directory)
        results = collect(directory, result.returncode)
        with (root / "results.csv").open("a", newline="") as stream:
            writer = csv.DictWriter(stream, ["trial", "added_noise_level", "coordinate_scale", "noise_input_units",
                                             "precision", "kappa", "ar_kappa", "max_frames", "training_frames", "status",
                                             "failed_stage", "error", "process_peak_gib"])
            if i == 1:
                writer.writeheader()
            for row in results:
                writer.writerow(dict(trial=name, added_noise_level=noise, coordinate_scale=scale,
                                     noise_input_units=noise / scale, precision=precision,
                                     max_frames=args.max_frames, **row))
        statuses = [r["status"] for r in results]
        print(f"  {statuses.count('passed')} passed, {statuses.count('sampler_nan')} NaN, "
              f"{statuses.count('error')} errors", flush=True)
        failed |= "error" in statuses
        if result.returncode == 2:  # Click rejected the shared arguments.
            print(f"Check the scan options in {directory / 'scan.log'}", flush=True)
            return 2
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
