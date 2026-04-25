"""Heat-2D N=128 DeepONet baseline (autoregressive)."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
BENCH = HERE.parents[3]
sys.path.insert(0, str(BENCH))

import torch
import jax
import jax.numpy as jnp

from lib.fom import make_heat2d, time_heat_fom, N_STEPS_HEAT
from lib.data import load_heat_pkl, heat_test_cases, heat_train_pairs
from lib.models import DeepONet
from lib.train import (
    train_don_heat, eval_don_heat, time_don_heat,
    make_coord_grid, make_sensor_indices, count_params,
    write_results_tsv, Result,
)


PKL = "/cluster/tufts/paralab/tawal01/NMROM-Apr8/20260423-NEURIPS/Autoresearch/Heat-2D/N128/training_data_2d_128.pkl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    N = 128
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    OUTDIR = HERE.parent
    print(f"=== H2D DeepONet N={N} | device={DEVICE} ===", flush=True)

    d = load_heat_pkl(PKL)
    u0s, kappas, u_finals = heat_test_cases(d, n_cases=4)

    max_pairs = 2500 if args.dry_run else 25000
    X, K, Y = heat_train_pairs(d, max_pairs=max_pairs)

    _, _, rollout = make_heat2d(N)
    fom_seconds = time_heat_fom(rollout,
                                [jnp.asarray(u0s[i]) for i in range(u0s.shape[0])],
                                [float(k) for k in kappas])
    print(f"fom_seconds/case = {fom_seconds:.4f} s", flush=True)

    n_total = N * N
    n_sensors = 500
    sensor_idx = make_sensor_indices(n_total, n_sensors)
    coords = make_coord_grid(N, dim=2)

    model = DeepONet(n_sensors=n_sensors + 1, coord_dim=2, p=128)
    n_params = count_params(model)
    print(f"DeepONet n_params={n_params:,}", flush=True)

    epochs = 2 if args.dry_run else 40
    train_don_heat(model, X, K, Y, sensor_idx, coords, epochs=epochs,
                   batch_size=8, lr=1e-3, device=DEVICE, dry_run=args.dry_run)
    val_rel_l2, _ = eval_don_heat(model, u0s, kappas, u_finals,
                                  sensor_idx, coords, n_steps=N_STEPS_HEAT, device=DEVICE)
    inf_seconds = time_don_heat(model, u0s, kappas, sensor_idx, coords,
                                n_steps=N_STEPS_HEAT, device=DEVICE)
    speedup = fom_seconds / max(inf_seconds, 1e-12)
    print(f"val_rel_l2={val_rel_l2:.3e}  inf={inf_seconds:.4e}s  speedup={speedup:.2f}x",
          flush=True)

    write_results_tsv(OUTDIR / "results.tsv",
        Result(model="DeepONet2d", N=N, val_rel_l2=val_rel_l2, speedup=speedup,
               fom_seconds=fom_seconds, inf_seconds=inf_seconds,
               n_params=n_params, status="ok",
               description=f"DeepONet n_sensors={n_sensors}+kappa p=128 epochs={epochs} 50-step"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
