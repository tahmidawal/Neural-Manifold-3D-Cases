"""Poisson-2D N=64 DeepONet baseline."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
BENCH = HERE.parents[3]
sys.path.insert(0, str(BENCH))

import torch
import jax
import jax.numpy as jnp

from lib.fom import make_poisson2d, time_poisson_fom
from lib.data import gen_poisson2d_train, gen_poisson2d_test
from lib.models import DeepONet
from lib.train import (
    train_don_poisson, eval_don_poisson, time_don_poisson,
    make_coord_grid, make_sensor_indices, count_params,
    write_results_tsv, Result,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    N = 64
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    OUTDIR = HERE.parent
    print(f"=== P2D DeepONet N={N} | device={DEVICE} | jax={jax.devices()} ===", flush=True)

    K_op, get_F, solve = make_poisson2d(N)
    n_train = 50 if args.dry_run else 700
    n_val = 10 if args.dry_run else 140
    print(f"Generating {n_train} train + {n_val} val samples (FOM)...", flush=True)
    (Ft, Ut), (Fv, Uv), _ = gen_poisson2d_train(N, get_F, solve,
                                                n_train=n_train, n_val=n_val)
    F_test, U_test = gen_poisson2d_test(get_F, solve)

    fom_inputs = [jnp.asarray(F_test[i]) for i in range(F_test.shape[0])]
    fom_seconds = time_poisson_fom(solve, fom_inputs)
    print(f"fom_seconds/case = {fom_seconds:.4f} s", flush=True)

    n_total = N * N
    n_sensors = min(500, n_total)
    sensor_idx = make_sensor_indices(n_total, n_sensors)
    coords = make_coord_grid(N, dim=2)

    model = DeepONet(n_sensors=n_sensors, coord_dim=2, p=128)
    n_params = count_params(model)
    print(f"DeepONet n_params={n_params:,}  n_sensors={n_sensors}", flush=True)

    epochs = 2 if args.dry_run else 200
    train_don_poisson(model, Ft, Ut, Fv, Uv, sensor_idx, coords,
                      epochs=epochs, batch_size=16, lr=1e-3, device=DEVICE,
                      dry_run=args.dry_run)
    val_rel_l2, _ = eval_don_poisson(model, F_test, U_test, sensor_idx, coords, device=DEVICE)
    inf_seconds = time_don_poisson(model, F_test, sensor_idx, coords, device=DEVICE)
    speedup = fom_seconds / max(inf_seconds, 1e-12)
    print(f"val_rel_l2={val_rel_l2:.3e}  inf={inf_seconds:.4e}s  speedup={speedup:.2f}x",
          flush=True)

    write_results_tsv(OUTDIR / "results.tsv",
        Result(model="DeepONet2d", N=N, val_rel_l2=val_rel_l2, speedup=speedup,
               fom_seconds=fom_seconds, inf_seconds=inf_seconds,
               n_params=n_params, status="ok",
               description=f"DeepONet n_sensors={n_sensors} p=128 epochs={epochs}"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
