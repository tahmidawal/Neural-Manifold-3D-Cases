# program.md — Heat-3D N=32 Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Build the full Pareto frontier at N=32 for the Heat-3D NM-ROM.
The paper needs to show:
1. **Accuracy improves with N** — the manifold stabilizes at higher resolution
2. **Speedup increases with N** — EQ cost is O(k*n_eq) per timestep, N-independent; FOM scales O(N^3)

## Validated baseline at N=32

- Baseline: rel_l2=1.03e-1, speedup=8.23x (k=24, rank=512, max_iters=10, n_eq_samples=32)
- gn_iters_mean=10.00 — GN hits max_iters every timestep; accuracy dominated by stiff low-κ cases

## Known accuracy bottleneck — critical

Low diffusivity cases (κ~0.01–0.015) cause 15–34% error even though moderate-κ cases (κ~0.1–0.5)
are already at 1–5% error. The training data is log-uniform on κ∈[0.01, 0.5], but the manifold
is much harder to cover at the stiff end.

**Primary lever for accuracy: increase k_dim.** Higher k_dim (40+) captures more of the manifold
curvature at low κ. Secondary: more epochs.

**Primary lever for speedup: reduce max_iters.** Each GN step costs ~O(k*n_eq) per timestep.
With max_iters=3 and n_eq_samples=16, expect speedup >20x.

Targets:
- Accuracy end: val_rel_l2 < 5e-2 (avg over all 10 benchmark κ values)
- Speedup end:  speedup > 20x

## Experiment order — ANCHOR FIRST

**Run 1 — High-accuracy anchor**: k_dim=40, rank=512, max_iters=15, n_eq_samples=32, num_epochs=60000
**Run 2 — High-speedup anchor**: k_dim=16, rank=256, max_iters=3, n_eq_samples=16, num_epochs=40000
**Run 3 — Middle**: k_dim=24, rank=512, max_iters=8, n_eq_samples=32, num_epochs=50000
**Run 4+ — Bisect**: vary k_dim ∈ {16,24,32,40}, max_iters ∈ {3,5,8,12,15}, n_eq_samples ∈ {16,32}

## NNLS timeout warning

EQ NNLS (building the quadrature weights) should complete in **under 10 minutes** at N=32.
If the job has been running for >20–25 minutes and is still in the NNLS step, something
is wrong — cancel the job, check the log, and investigate before resubmitting.
Normal causes: too many EQ candidate points, degenerate G matrix, memory pressure.

## Critical notes

- EQ MUST stay on (eq_mode='nnls') — full-mesh diverges (rel_l2=1.7e+12)
- Do NOT change N=32.
- Memory: 48G is sufficient (6.9GB pickle).
- If low-κ cases still dominate after k_dim=40, try increasing n_eq_samples to 64.

## AE reuse — skip retraining when possible

The autoencoder (ViT encoder + CP decoder) takes ~2-3hrs to train. If the next run
only changes max_iters, gn_tol, or n_eq_samples (i.e. same k_dim, rank, num_epochs),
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

Job prefix: `h3d_N32`. Walltime: 4 hours. Memory: 48G.

## Results TSV schema

```
commit\tval_rel_l2\tspeedup\tmemory_gb\tstatus\tdescription
```

## Halt conditions

- >50 SLURM submissions
- >150 GB in parent directory
- 3 consecutive same-error crashes
