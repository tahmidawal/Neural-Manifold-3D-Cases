# program.md — Poisson-3D N=64 Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Build the full Pareto frontier at N=64 for the Poisson-3D NM-ROM.
The paper needs to show:
1. **Accuracy flat with N** — rel-L2 at N=64 should match N=32 (~6e-3)
2. **Speedup increases with N** — at N=64, FOM is ~8x slower than at N=32, but EQ ROM cost is the same → speedup should be ~8x higher than N=32

## Prior best at N=64

From prior sweeps (VJP+CG solver):
- Best accuracy: rel_l2=6.05e-3, speedup=53.51x (k=16, rank=512, max_iters=10)
- Best speedup:  rel_l2=8.99e-2, speedup=121.11x (k=16, max_iters=4)

Targets (EQ solver should dramatically improve speedup):
- Accuracy end: val_rel_l2 < 5e-3
- Speedup end:  speedup > 400x (FOM is 8x more expensive than N=32, EQ cost unchanged)

## Experiment order — ANCHOR FIRST

**Run 1 — High-accuracy anchor**: k_dim=24, rank=512, max_iters=10, n_eq_snaps=80, min_eq_points=400
**Run 2 — High-speedup anchor**: k_dim=8, rank=128, max_iters=2, n_eq_snaps=80, min_eq_points=200
**Run 3 — Middle**: k_dim=16, rank=256, max_iters=6
**Run 4+ — Bisect Pareto gap**: vary k_dim ∈ {4,8,16,24,32}, max_iters ∈ {2,4,6,8,10}

## What you can modify

Only the hyperparameter block in `run_and_benchmark()`. **Do NOT change N=64**.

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
