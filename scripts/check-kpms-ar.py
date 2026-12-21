"""Replay AR updates from a scan's initial checkpoint without writing to it."""

import argparse
from importlib.metadata import version

import h5py
import jax
import numpy as np
from jax_moseq.models import arhmm
from jax_moseq.utils import device_put_as_scalar


def check_params(params):
    valid = True
    for name in ("Ab", "Q", "pi", "betas"):
        values = np.asarray(params[name])
        bad = (~np.isfinite(values)).sum()
        if bad:
            print(f"{name}: {bad}/{values.size} nonfinite")
            valid = False
    return valid


def retry_ar(seed, model, mask):
    # Keep the failed update's key, trajectories and pre-update state assignments.
    jax.config.update("jax_enable_x64", True)
    ar = {k: v.astype(np.float64) if isinstance(v, jax.Array) else v
          for k, v in model["hypparams"]["ar_hypparams"].items()}
    ab, q = arhmm.resample_ar_params(
        seed, x=model["states"]["x"].astype(np.float64), z=model["states"]["z"],
        mask=mask.astype(np.float64), **ar,
    )
    print(f"Float64 AR retry: Ab finite={np.isfinite(ab).all()}, Q finite={np.isfinite(q).all()}")


def replay(path, updates):
    # AR-only fitting uses fixed PC trajectories. Skip observations and later snapshots.
    with h5py.File(path, "r") as h:
        start = h["model_snapshots/0"]
        x = start["states/x"][:]
        z = start["states/z"][:]
        # Mixed-precision fits save the original float32 mask alongside float64 AR states.
        mask = h["data/mask"][:].astype(x.dtype, copy=False)
        params = {k: start["params"][k][:] for k in ("Ab", "Q", "pi", "betas")}
        hyper = {k: {name: v[()] for name, v in start["hypparams"][k].items()}
                 for k in ("ar_hypparams", "trans_hypparams")}
        seed = start["seed"][:]
        if "metadata/arr0" in h:
            i, t, d = np.unravel_index(np.abs(x).argmax(), x.shape)
            clip = h["metadata/arr0"].asstr()[i]
            frame = h["metadata/arr1"][i, 0] + t
            print(f"Largest absolute latent coordinate: x[{d}]={x[i, t, d]:.6g} in {clip}, model frame {frame}")

    jax.config.update("jax_enable_x64", x.dtype == np.float64)
    print(f"jax-moseq {version('jax-moseq')}, JAX {jax.__version__}, {jax.devices()[0].device_kind}")
    print(f"x {x.shape} {x.dtype}, AR kappa {hyper['trans_hypparams']['kappa']}")
    for name, values in (("x", x), ("mask", mask)):
        if not np.isfinite(values).all():
            raise SystemExit(f"Nonfinite {name} in snapshot 0")
    if not check_params(params):
        raise SystemExit("Invalid parameters in snapshot 0")

    model = device_put_as_scalar(dict(seed=seed, states=dict(x=x, z=z), params=params, hypparams=hyper))
    data = {"mask": jax.device_put(mask)}
    for step in range(1, updates + 1):
        result = arhmm.resample_model(data, **model)
        print(f"AR update {step}", flush=True)
        if not check_params(result["params"]):
            if x.dtype == np.float32:
                retry_ar(result["seed"], model, data["mask"])
            raise SystemExit(f"Nonfinite parameters at AR update {step}")
        model = result
    print("All replayed AR updates were finite.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--updates", type=int, default=9, help="Updates including iteration zero")
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    replay(args.checkpoint, args.updates)
