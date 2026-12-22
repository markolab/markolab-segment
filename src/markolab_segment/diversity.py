"""Inspect saved Keypoint-MoSeq state sequences without importing JAX or loading poses."""

import json
import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .kpmoseq import _create_run_directory

logger = logging.getLogger(__name__)


def _occupancy(counts):
    total = counts.sum()
    if not np.isfinite(total) or total <= 0 or (counts < 0).any():
        raise ValueError("No valid state counts.")
    p = counts[counts > 0] / total
    return dict(frames=int(total), occupied=len(p), common=int((p >= .005).sum()),
                effective=float(np.exp(-np.dot(p, np.log(p)))), top5_fraction=float(np.sort(p)[-5:].sum()))


def _snapshot(group, mask):
    """Count valid z labels and accumulate a bout length histogram, one batch row at a time."""
    z = group["states/z"]
    ar = group["hypparams/ar_hypparams"]
    lags = int(ar["nlags"][()])
    if (mask.ndim != 2 or not 0 <= lags < mask.shape[1] or z.shape != (len(mask), mask.shape[1] - lags)
            or not np.issubdtype(z.dtype, np.integer)):
        raise ValueError(f"Incompatible state assignments, mask or AR lags at {group.name}.")
    counts = np.zeros(int(ar["num_states"][()]), dtype=np.int64)
    lengths = np.zeros(z.shape[1] + 1, dtype=np.int64)
    for i in range(len(z)):
        valid = mask[i, lags:] > 0
        row = z[i].astype(np.int64)
        labels = row[valid]
        if np.any(labels < 0) or np.any(labels >= len(counts)):
            raise ValueError(f"Invalid state ID at {group.name}, batch row {i}.")
        counts += np.bincount(labels, minlength=len(counts))
        # A gap splits even two bouts of the same state.
        row[~valid] = -1
        edges = np.r_[0, np.flatnonzero(np.diff(row)) + 1, len(row)]
        bouts = np.diff(edges)[valid[edges[:-1]]]
        lengths += np.bincount(bouts, minlength=len(lengths))
    stats = _occupancy(counts)
    n = lengths.sum()
    middle = np.searchsorted(lengths.cumsum(), [(n - 1) // 2, n // 2], side="right")
    kappa = group.get("hypparams/trans_hypparams/kappa")
    return dict(**stats, bouts=int(n), median_frames=float(middle.mean()),
                precision=group["states/x"].dtype.name if "states/x" in group else None,
                kappa=float(kappa[()]) if kappa is not None else None)


def _plot(table, ar_iters, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    fig = Figure(figsize=(11, 8), layout="constrained")
    axes = fig.subplots(3, 2, sharex=True).ravel()
    panels = [("occupied", "Occupied states"), ("common", "States covering ≥0.5% each"),
              ("effective", "Effective states"), ("top5_fraction", "Frames in the five most common states"),
              ("median_seconds", "Median bout length (s)") if "median_seconds" in table
              else ("median_frames", "Median bout length (frames)")]
    for ax, (column, title) in zip(axes, panels):
        for name, rows in table.groupby("model", sort=False):
            selected = rows.selected.iloc[0]
            ax.plot(rows.iteration, rows[column], marker=".", linewidth=2.5 if selected else 1.2,
                    zorder=3 if selected else 2,
                    label=name + (" (selected)" if selected else ""))
        if ar_iters is not None and table.iteration.max() > ar_iters:
            ax.axvline(ar_iters, color="0.4", linestyle="--", linewidth=1, label="End of AR")
        ax.set(title=title, ylim=(0, 1.03 if column == "top5_fraction" else ax.get_ylim()[1]))
        ax.grid(alpha=.2)
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[3].yaxis.set_major_formatter(PercentFormatter(1))
    axes[4].set_xlabel("Saved iteration")
    axes[3].tick_params(labelbottom=True)
    axes[5].axis("off")
    axes[5].legend(*axes[0].get_legend_handles_labels(), loc="center", frameon=False)
    fig.suptitle("Syllable diversity during fitting")
    fig.savefig(path, dpi=150)


def diagnose_diversity(run, *, runs_dir=None, model_fps=None, ar_iters=None):
    """Read one checkpoint or all model checkpoints directly below a run directory."""
    run = Path(run).resolve()
    if run.is_dir() and (run / "checkpoint.h5").is_file():
        run = run / "checkpoint.h5"
    if run.is_file():
        project, paths = run.parent, [run]
        if project.name.startswith(("model", "kappa-")):
            project = project.parent
    else:
        project, paths = run, sorted(run.glob("*/checkpoint.h5"))
    if not paths:
        raise ValueError(f"No checkpoint.h5 files found under {run}.")

    metrics_path = project / "fit_metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    if model_fps is None:
        model_fps = metrics.get("model_fps")
        recipe = project / "preprocessing.json"
        if model_fps is None and recipe.exists():
            options = json.loads(recipe.read_text())
            model_fps = options["fps"] / options.get("stride", 1)
    if model_fps is not None and (not np.isfinite(model_fps) or model_fps <= 0):
        raise ValueError("Model frame rate must be finite and positive.")
    if ar_iters is None:
        ar_iters = metrics.get("ar_iterations")
    selected = metrics.get("model_name")
    ensemble = project / "ensemble_models.csv"
    models = pd.read_csv(ensemble).set_index("model_name").to_dict("index") if ensemble.exists() else {}
    rows = []
    notes = []
    if run.is_dir():
        for name in models.keys() - {p.parent.name for p in paths}:
            notes.append(f"{name} has no checkpoint ({models[name].get('status', 'unknown')}).")
    for path in paths:
        name = path.parent.name
        info = models.get(name, {})
        winner = name == selected if selected else str(info.get("selected")).lower() == "true"
        seed = info.get("seed", metrics.get("selected_seed") if winner else None)
        logger.info("Reading snapshots from %s", path)
        start = len(rows)
        try:
            with h5py.File(path, "r") as h:
                snapshots, mask = h["model_snapshots"], h["data/mask"]
                if not len(snapshots):
                    raise ValueError("No saved snapshots.")
                for key in sorted(snapshots, key=int):
                    iteration = int(key)
                    stats = _snapshot(snapshots[key], mask)
                    if model_fps is not None:
                        stats.update(model_fps=model_fps, median_seconds=stats["median_frames"] / model_fps)
                    rows.append(dict(model=name, seed=seed, selected=winner,
                                     status=info.get("status", "unknown"), eml_score=info.get("eml_score"),
                                     iteration=iteration, **stats))
        except (KeyError, OSError, ValueError) as exc:
            for row in rows[start:]:
                row["status"] = "partial"
            notes.append(f"Could not finish reading {path}: {exc}")
    if not rows:
        raise ValueError("\n".join(notes))
    table = pd.DataFrame(rows)
    # Older scans save both kappa values but no AR iteration count.
    if ar_iters is None and table.kappa.notna().all():
        previous = table.groupby("model")[["iteration", "kappa"]].shift()
        changes = previous.kappa.notna() & (previous.kappa != table.kappa)
        boundaries = previous.loc[changes, "iteration"].unique()
        if len(boundaries) == 1:
            ar_iters = int(boundaries[0])
            notes.append(f"Inferred AR end at iteration {ar_iters} from the change in saved kappa.")
    table["stage"] = "unknown" if ar_iters is None else np.where(table.iteration <= ar_iters, "AR", "SLDS")
    last = table.groupby(["model", "stage"], sort=False).tail(1)
    columns = ["model", "selected", "status", "stage", "iteration", "precision", "occupied", "common", "effective",
               "top5_fraction", "median_seconds" if model_fps is not None else "median_frames"]
    lines = ["Keypoint-MoSeq syllable diversity", str(run), "", "Last saved snapshot per stage", "",
             last[columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"), ""]
    if ar_iters is None:
        lines.append("Stage unknown. Supply --ar-iters to mark the last AR iteration.")
    if model_fps is None:
        lines.append("Durations are in model frames. Supply --model-fps to convert to seconds.")
    stem = Path(metrics.get("syllables_output", "syllables.parquet")).stem
    frequencies = project / f"{stem}_frequencies.csv"
    if frequencies.exists() and (run.is_dir() or table.selected.any()):
        applied = _occupancy(pd.read_csv(frequencies).frames.to_numpy())
        lines.extend(["Hard labels across all recordings", str(frequencies),
                      "{frames:,} labeled source frames, {occupied} occupied states, {common} common, "
                      "{effective:.2f} effective. Top five cover {top5_fraction:.2%}.".format(**applied), ""])
    lines.extend(["Common states each occupy at least 0.5% of frames. Effective states = exp(Shannon entropy).",
                  "An effective count of 5 means the same entropy as five equally frequent states.",
                  "Training counts exclude AR history and padding. Gaps and batch boundaries split bouts.",
                  "Hard labels may cover more recordings or frames than training. They precede posterior averaging.",
                  *notes])
    out = _create_run_directory(project.parent, runs_dir, suffix="_diversity")
    table.to_csv(out / "snapshots.csv", index=False)
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    _plot(table, ar_iters, out / "diversity.png")
    for note in notes:
        logger.warning("%s", note)
    return out


if __name__ == "__main__":
    from .cli import diversity_cli

    diversity_cli()
