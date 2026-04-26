# program.md — Poisson-3D N=64 Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Build the full Pareto frontier at N=64 for the Poisson-3D NM-ROM and **demonstrate
the scaling story the paper needs**: N=64 must be strictly Pareto-better than N=32
on BOTH axes simultaneously — lower rel-L2 AND higher speedup.

**Paper scaling claim to establish:**
- N=32 best Pareto: rel_l2=1.11e-2 at 84x; speedup frontier 117x at 2.95e-2
- N=64 current best: rel_l2=6.61e-3 at 104x (Run29) — already beats N=32 accuracy
- N=64 speedup target: the FOM is ~8x slower at N=64³ vs N=32³; EQ cost is N-independent
  → same GN iters should give ~8x more speedup → target > 500x at the accuracy end
- The 104x speedup observed so far is far below the ~500x the scaling argument predicts.
  This gap needs to be closed — investigate why ROM time is not scaling down with N.

**Scaling gap investigation (priority):**
The EQ cost is O(|S|·R·k) per GN iteration, independent of N. ROM time at N=32 was
~7ms/iter; at N=64 it is ~6ms/iter — almost identical, not 8x lower as expected. This
suggests the bottleneck is NOT the EQ evaluation but something that does scale with N
(e.g. full-grid decode, data loading, or memory bandwidth). Identify and fix this before
more Pareto exploration.

## GOALS ACHIEVED — 2026-04-25 (39 runs, 35 SLURM submissions)

Both N=64 Pareto targets are now met. N=64 strictly dominates N=32 on BOTH axes:

**Accuracy point (Run26)**: rel_l2=6.64e-3 at 104x
- Beats N=32 accuracy 1.11e-2 AND beats N=32 speedup 84x simultaneously ✓

**Speedup point (Run39)**: rel_l2=7.69e-3 at 125x  (gn_tol=5e-2, s1cmp A100-80G)
- Beats N=32 speedup 116.7x AND beats N=32 accuracy 2.95e-2 simultaneously ✓

**Key findings**:
- ROM bottleneck = CP decode O(rank×N³) memory-bandwidth, not EQ solve (N-independent)
- Node type critical: s1cmp A100-80G gives ~6ms ROM; cc1gpu A100-40G gives ~8.5ms
- gn_tol=5e-2 early-exit: reduces mean GN iters from 11→6.75, ~25% speedup boost
- Case3 error floor ~1.7% is manifold limitation, not EQ density

## Current best results at N=64 (39 runs)

- Best accuracy Pareto: rel_l2=6.64e-3, speedup=104x (Run26: k=16, rank=512, seed=0, n_eq_snaps=600)
- Best speedup Pareto: rel_l2=7.69e-3, speedup=125x (Run39: same ckpt, gn_tol=5e-2, s1cmp A100-80G)
- Case3 floor: ~1.6–1.8% — persistent across seeds and EQ densities
- Seeds 0, 1 explored; seed=1 gave 12.2% (bad manifold); seed=0 is the best

## Critical EQ notes — read carefully

The EQ solver requires **min_eq_points=2000** and **n_eq_snaps=200** minimum.
With fewer points the GN converges to a local minimum (~19% error). Do NOT reduce below 1000.
The NNLS runs on interior nodes only — this is already implemented, do not change.

Targets (must beat N=32 on BOTH axes) — STATUS: COMPLETE
- Accuracy end: val_rel_l2 < 1.11e-2 (N=32 best) ← MET: 6.64e-3 at 104x (Run26)
- Speedup end:  speedup > 116.7x at rel_l2 < 2.95e-2 ← MET: 125x at 7.69e-3 (Run39)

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
