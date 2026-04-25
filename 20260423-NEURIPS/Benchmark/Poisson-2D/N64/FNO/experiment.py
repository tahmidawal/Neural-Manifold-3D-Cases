"""Poisson-2D N=64 FNO baseline."""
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
from lib.models import FNO2d
from lib.train import (
    train_fno_poisson, eval_fno_poisson, time_fno_poisson,
    count_params, write_results_tsv, Result,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    N = 64
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    OUTDIR = HERE.parent
    print(f"=== P2D FNO N={N} | device={DEVICE} | jax={jax.devices()} ===", flush=True)

    K_op, get_F, solve = make_poisson2d(N)
    n_train = 50 if args.dry_run else 700
    n_val = 10 if args.dry_run else 140
    print(f"Generating {n_train} train + {n_val} val samples (FOM)...", flush=True)
    (Ft, Ut), (Fv, Uv), _ = gen_poisson2d_train(N, get_F, solve,
                                                n_train=n_train, n_val=n_val)
    F_test, U_test = gen_poisson2d_test(get_F, solve)
    print(f"Train {Ft.shape}  Val {Fv.shape}  Test {F_test.shape}", flush=True)

    print("Timing FOM on test cases...", flush=True)
    fom_inputs = [jnp.asarray(F_test[i]) for i in range(F_test.shape[0])]
    fom_seconds = time_poisson_fom(solve, fom_inputs)
    print(f"  fom_seconds/case = {fom_seconds:.4f} s", flush=True)

    model = FNO2d(modes1=12, modes2=12, width=32, in_channels=1)
    n_params = count_params(model)
    print(f"FNO2d n_params={n_params:,}", flush=True)

    epochs = 2 if args.dry_run else 200
    train_fno_poisson(model, Ft, Ut, Fv, Uv, epochs=epochs,
                      batch_size=16, lr=1e-3, device=DEVICE, dim=2,
                      dry_run=args.dry_run)

    val_rel_l2, _ = eval_fno_poisson(model, F_test, U_test, dim=2, device=DEVICE)
    inf_seconds = time_fno_poisson(model, F_test, dim=2, device=DEVICE)
    speedup = fom_seconds / max(inf_seconds, 1e-12)
    print(f"val_rel_l2={val_rel_l2:.3e}  inf={inf_seconds:.4e}s  speedup={speedup:.2f}x",
          flush=True)

    write_results_tsv(OUTDIR / "results.tsv",
        Result(model="FNO2d", N=N, val_rel_l2=val_rel_l2, speedup=speedup,
               fom_seconds=fom_seconds, inf_seconds=inf_seconds,
               n_params=n_params, status="ok",
               description=f"FNO2d width=32 modes=12 4-layer epochs={epochs}"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
