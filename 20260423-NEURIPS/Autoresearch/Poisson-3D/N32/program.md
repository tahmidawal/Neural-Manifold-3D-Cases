# program.md — Poisson-3D N=32 Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Build the full Pareto frontier at N=32 for the Poisson-3D NM-ROM.
The paper needs to show across resolutions (N=32, 64, 128):
1. **Accuracy flat with N** — rel-L2 stays ~5-10e-3 regardless of grid size
2. **Speedup increases with N** — EQ cost is O(k*n_eq), N-independent; FOM scales O(N^3)

Your job is N=32. Anchor both ends of the Pareto curve, then fill the middle.

## Validated baseline at N=32

- Baseline: rel_l2=1.11e-2, speedup=84x (k=16, rank=512, max_iters=25, n_eq=2000)
- This is the EQ-sparse GN solver — it works and gives ~84x speedup at N=32.

Targets:
- Accuracy end: val_rel_l2 < 5e-3
- Speedup end:  speedup > 200x (reduce max_iters + k_dim)

## NNLS timeout warning

EQ NNLS (building the quadrature weights) should complete in **under 10 minutes** at N=32.
If the job has been running for >20–25 minutes and is still in the NNLS step, something
is wrong — cancel the job, check the log, and investigate before resubmitting.
Normal causes: too many EQ candidate points, degenerate G matrix, memory pressure.

## Critical EQ notes — read carefully

The EQ solver requires **min_eq_points=2000** and **n_eq_snaps=200** to work.
With fewer points (e.g. 300), the GN converges to a local minimum and gives ~19% error.
Do NOT reduce min_eq_points below 1000.

The NNLS runs on interior nodes only — this is already implemented, do not change.

## Experiment order — ANCHOR FIRST

**Run 1 — High-accuracy anchor**: k_dim=24, rank=512, max_iters=25, n_eq_snaps=200, min_eq_points=2000, num_epochs=100000
**Run 2 — High-speedup anchor**: k_dim=8, rank=128, max_iters=3, n_eq_snaps=200, min_eq_points=2000, num_epochs=60000
**Run 3 — Middle**: k_dim=16, rank=256, max_iters=10, num_epochs=80000
**Run 4+ — Bisect Pareto gap**: vary k_dim ∈ {8,12,16,24}, max_iters ∈ {3,5,8,12,25}

Keep any run that Pareto-improves (better accuracy OR better speedup without hurting the other).

## What you can modify in experiment.py

Only the hyperparameter block at the top of `run_and_benchmark()`:
- k_dim, rank, hidden_dim
- num_epochs, batch_size, peak_lr
- max_iters, gn_tol
- n_eq_snaps, min_eq_points (keep min_eq_points ≥ 1000)

**Do NOT change N=32.**

## AE reuse — skip retraining when possible

The autoencoder (ViT encoder + CP decoder) takes ~3hrs to train. If the next run
only changes max_iters, gn_tol, or min_eq_points (i.e. same k_dim, rank, num_epochs),
**do NOT retrain — load the checkpoint from the previous run's outdir instead.**
Only retrain when k_dim, rank, hidden_dim, or num_epochs change.

## GPU fallback

A100s are preferred but not always available. Rules:
- **Full training run** (AE retrain): requires A100 (`--constraint=a100`).
- **EQ-only / benchmark-only** (checkpoint loaded, just rebuild EQ weights + benchmark):
  can use a cheaper GPU (V100, P100) — replace `--constraint=a100` with `--constraint=v100`
  or remove it entirely. Do NOT use CPU — NNLS is fast but JAX benchmark needs a GPU.
  Restore A100 constraint afterward for the next training run.

## The experiment loop

LOOP FOREVER:
1. Read `git log --oneline -5` and last ~10 rows of `results.tsv`
2. Form hypothesis → commit message
3. Edit `experiment.py`, commit (reuse AE if only GN params changed)
4. `sbatch submit.sh` → job id (drop A100 constraint if EQ-only)
5. Poll `squeue -j <jobid>` every 5 min
6. Grep summary block from `slurm-<jobid>.out`
7. Append row to `results.tsv`
8. Keep if Pareto-improves; discard + `git reset --hard HEAD~1` otherwise

## SLURM conventions

Job prefix: `p3d_N32`. Walltime: 4 hours. Memory: 48G.

## Results TSV schema

```
commit\tval_rel_l2\tspeedup\tmemory_gb\tstatus\tdescription
```

## Halt conditions

- >50 SLURM submissions
- >150 GB in parent directory
- 3 consecutive same-error crashes
