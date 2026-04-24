# program.md — Heat-3D N=128 Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Build the full Pareto frontier at N=128 for the Heat-3D NM-ROM.
At N=128, FOM is ~64x more expensive than N=32 — speedup should be dramatically higher.

## Validated baselines at lower N (for reference)

- N=32 baseline: rel_l2=1.03e-1, speedup=8.23x (k=24, rank=512, max_iters=10)
- N=64 baseline: rel_l2=1.27e-1, speedup=9.26x (k=24, rank=512, max_iters=10)
- N=128 target: speedup >40x (FOM much more expensive, EQ per-step cost grows slowly)

## Known accuracy bottleneck — critical

Low diffusivity cases (κ~0.01–0.015) cause 27–34% error across all resolutions.
Training κ is log-uniform on [0.01, 0.5] — the stiff end is hard to learn.

**Primary lever for accuracy: increase k_dim to 32+.** Start with k_dim=32 (not 40 — N=128
model is larger and memory-constrained on the GPU).
**Speedup lever: reduce max_iters** — try max_iters=3 for high-speedup anchor.

Memory: 160G (88GB pickle). Already set in submit.sh.
N=128 training uses all 500 trajectories from the shared pickle.

Targets:
- Accuracy end: val_rel_l2 < 8e-2
- Speedup end:  speedup > 40x

## Experiment order — ANCHOR FIRST

**Run 1 — High-accuracy anchor**: k_dim=32, rank=512, max_iters=12, n_eq_samples=32, num_epochs=60000
**Run 2 — High-speedup anchor**: k_dim=16, rank=256, max_iters=3, n_eq_samples=16, num_epochs=40000
**Run 3 — Middle**: k_dim=24, rank=512, max_iters=8, n_eq_samples=32, num_epochs=50000
**Run 4+ — Bisect**: vary k_dim ∈ {16,24,32}, max_iters ∈ {3,5,8,12}

## AE reuse — skip retraining when possible

The autoencoder (ViT encoder + CP decoder) takes ~3hrs to train at N=128. If the next run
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

## NNLS timeout warning

EQ NNLS (building the quadrature weights) should complete in **under 20 minutes** at N=128.
If the job has been running for >25 minutes and is still in the NNLS step, something
is wrong — cancel the job, check the log, and investigate before resubmitting.
Normal causes: too many EQ candidate points, degenerate G matrix, memory pressure.

## Critical notes

- EQ MUST stay on (eq_mode='nnls') — full-mesh diverges.
- Memory: 160G. Already set in submit.sh.
- Do NOT change N=128.
- OOM history: patch_size=4 at N=128 → 32k tokens → 17GB attention OOM. Use patch_size=16 (512 tokens). Already fixed.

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

Job prefix: `h3d_N128`. Walltime: 4 hours. Memory: 160G.

## Results TSV schema

```
commit\tval_rel_l2\tspeedup\tmemory_gb\tstatus\tdescription
```

## Halt conditions

- >50 SLURM submissions
- >150 GB in parent directory
- 3 consecutive same-error crashes
