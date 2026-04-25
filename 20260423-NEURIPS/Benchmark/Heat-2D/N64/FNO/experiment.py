"""Heat-2D N=64 FNO baseline (autoregressive)."""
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
from lib.models import FNO2d
from lib.train import (
    train_fno_heat, eval_fno_heat, time_fno_heat,
    count_params, write_results_tsv, Result,
)


PKL = "/cluster/tufts/paralab/tawal01/NMROM-Apr8/Heat2D/data/training_data_2d_64.pkl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    N = 64
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    OUTDIR = HERE.parent
    print(f"=== H2D FNO N={N} | device={DEVICE} ===", flush=True)

    print(f"Loading {PKL}", flush=True)
    d = load_heat_pkl(PKL)
    u0s, kappas, u_finals = heat_test_cases(d, n_cases=4)

    max_pairs = 5000 if args.dry_run else 50000
    X, K, Y = heat_train_pairs(d, max_pairs=max_pairs)
    print(f"Train pairs: {X.shape}", flush=True)

    _, _, rollout = make_heat2d(N)
    fom_inputs_u = [jnp.asarray(u0s[i]) for i in range(u0s.shape[0])]
    fom_inputs_k = [float(k) for k in kappas]
    fom_seconds = time_heat_fom(rollout, fom_inputs_u, fom_inputs_k)
    print(f"fom_seconds/case = {fom_seconds:.4f} s", flush=True)

    model = FNO2d(modes1=12, modes2=12, width=32, in_channels=2)
    n_params = count_params(model)
    print(f"FNO2d n_params={n_params:,}", flush=True)

    epochs = 2 if args.dry_run else 50
    train_fno_heat(model, X, K, Y, epochs=epochs, batch_size=16, lr=1e-3,
                   device=DEVICE, dim=2, dry_run=args.dry_run)

    val_rel_l2, _ = eval_fno_heat(model, u0s, kappas, u_finals,
                                  n_steps=N_STEPS_HEAT, dim=2, device=DEVICE)
    inf_seconds = time_fno_heat(model, u0s, kappas,
                                n_steps=N_STEPS_HEAT, dim=2, device=DEVICE)
    speedup = fom_seconds / max(inf_seconds, 1e-12)
    print(f"val_rel_l2={val_rel_l2:.3e}  inf={inf_seconds:.4e}s  speedup={speedup:.2f}x",
          flush=True)

    write_results_tsv(OUTDIR / "results.tsv",
        Result(model="FNO2d", N=N, val_rel_l2=val_rel_l2, speedup=speedup,
               fom_seconds=fom_seconds, inf_seconds=inf_seconds,
               n_params=n_params, status="ok",
               description=f"FNO2d width=32 modes=12 epochs={epochs} 50-step rollout"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
