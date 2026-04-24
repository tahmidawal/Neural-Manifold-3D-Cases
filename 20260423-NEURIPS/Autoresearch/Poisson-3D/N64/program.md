# program.md — Poisson-3D N=64 Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Build the full Pareto frontier at N=64 for the Poisson-3D NM-ROM.
The paper needs to show:
1. **Accuracy flat with N** — rel-L2 at N=64 should match N=32 (~5-10e-3)
2. **Speedup increases with N** — at N=64, FOM is ~8x slower than N=32; EQ ROM cost is N-independent → speedup ~8x higher than N=32 (~500-700x)

## Validated baseline at N=32 (for reference)

- N=32 baseline: rel_l2=1.11e-2, speedup=84x (k=16, rank=512, max_iters=25, n_eq=2000)
- N=64 baseline being established now — expect ~500x speedup if EQ cost stays constant

## Critical EQ notes — read carefully

The EQ solver requires **min_eq_points=2000** and **n_eq_snaps=200** minimum.
With fewer points the GN converges to a local minimum (~19% error). Do NOT reduce below 1000.
The NNLS runs on interior nodes only — this is already implemented, do not change.

Targets:
- Accuracy end: val_rel_l2 < 5e-3
- Speedup end:  speedup > 500x (FOM is 8x more expensive than N=32, EQ cost unchanged)

## Experiment order — ANCHOR FIRST

**Run 1 — High-accuracy anchor**: k_dim=24, rank=512, max_iters=25, n_eq_snaps=200, min_eq_points=2000, num_epochs=100000
**Run 2 — High-speedup anchor**: k_dim=8, rank=128, max_iters=3, n_eq_snaps=200, min_eq_points=2000, num_epochs=60000
**Run 3 — Middle**: k_dim=16, rank=256, max_iters=10, num_epochs=80000
**Run 4+ — Bisect Pareto gap**: vary k_dim ∈ {8,12,16,24}, max_iters ∈ {3,5,8,12,25}

## What you can modify

Only the hyperparameter block in `run_and_benchmark()`. **Do NOT change N=64**.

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

## NNLS timeout warning

EQ NNLS (building the quadrature weights) should complete in **under 15 minutes** at N=64.
If the job has been running for >20–25 minutes and is still in the NNLS step, something
is wrong — cancel the job, check the log, and investigate before resubmitting.
Normal causes: too many EQ candidate points, degenerate G matrix, memory pressure.

## The experiment loop

LOOP FOREVER:
1. Read `git log --oneline -5` and last ~10 rows of `results.tsv`
2. Form hypothesis → commit message
3. Edit `experiment.py`, commit
4. `sbatch submit.sh` → job id
5. Poll `squeue -j <jobid>` every 5 min
6. Grep summary block from `slurm-<jobid>.out`
7. Append row to `results.tsv`
8. Keep if Pareto-improves; discard + `git reset --hard HEAD~1` otherwise

## SLURM conventions

Job prefix: `p3d_N64`. Walltime: 4 hours. Memory: 48G.

## Results TSV schema

```
commit\tval_rel_l2\tspeedup\tmemory_gb\tstatus\tdescription
```

## Halt conditions

- >50 SLURM submissions
- >150 GB in parent directory
- 3 consecutive same-error crashes
