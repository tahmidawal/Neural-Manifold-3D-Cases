"""Poisson-3D N=32 DeepONet baseline."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
BENCH = HERE.parents[3]
sys.path.insert(0, str(BENCH))

import torch
import jax
import jax.numpy as jnp

from lib.fom import make_poisson3d, time_poisson_fom
from lib.data import gen_poisson3d_train, gen_poisson3d_test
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

    N = 32
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    OUTDIR = HERE.parent
    print(f"=== P3D DeepONet N={N} | device={DEVICE} ===", flush=True)

    K_op, get_F, solve = make_poisson3d(N)
    n_train = 30 if args.dry_run else 500
    n_val = 10 if args.dry_run else 100
    (Ft, Ut), (Fv, Uv), _ = gen_poisson3d_train(N, get_F, solve,
                                                n_train=n_train, n_val=n_val)
    F_test, U_test = gen_poisson3d_test(get_F, solve)

    fom_inputs = [jnp.asarray(F_test[i]) for i in range(F_test.shape[0])]
    fom_seconds = time_poisson_fom(solve, fom_inputs)
    print(f"fom_seconds/case = {fom_seconds:.4f} s", flush=True)

    n_total = N ** 3
    n_sensors = 500
    sensor_idx = make_sensor_indices(n_total, n_sensors)
    coords = make_coord_grid(N, dim=3)

    model = DeepONet(n_sensors=n_sensors, coord_dim=3, p=128)
    n_params = count_params(model)
    print(f"DeepONet3d n_params={n_params:,}", flush=True)

    epochs = 2 if args.dry_run else 200
    train_don_poisson(model, Ft, Ut, Fv, Uv, sensor_idx, coords,
                      epochs=epochs, batch_size=8, lr=1e-3, device=DEVICE,
                      dry_run=args.dry_run)
    val_rel_l2, _ = eval_don_poisson(model, F_test, U_test, sensor_idx, coords, device=DEVICE)
    inf_seconds = time_don_poisson(model, F_test, sensor_idx, coords, device=DEVICE)
    speedup = fom_seconds / max(inf_seconds, 1e-12)
    print(f"val_rel_l2={val_rel_l2:.3e}  inf={inf_seconds:.4e}s  speedup={speedup:.2f}x",
          flush=True)

    write_results_tsv(OUTDIR / "results.tsv",
        Result(model="DeepONet3d", N=N, val_rel_l2=val_rel_l2, speedup=speedup,
               fom_seconds=fom_seconds, inf_seconds=inf_seconds,
               n_params=n_params, status="ok",
               description=f"DeepONet3d n_sensors={n_sensors} p=128 epochs={epochs}"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
