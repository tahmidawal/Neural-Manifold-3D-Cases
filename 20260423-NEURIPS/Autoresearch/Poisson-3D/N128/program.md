# program.md — Poisson-3D N=128 Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Build the full Pareto frontier at N=128 for the Poisson-3D NM-ROM.
The paper needs to show:
1. **Accuracy flat with N** — rel-L2 at N=128 should match N=32/64 (~6-10e-3)
2. **Speedup increases with N** — at N=128, FOM is ~64x slower than N=32 → speedup should be dramatically higher

## Prior best at N=128

From prior sweeps (VJP+CG solver):
- Best accuracy: rel_l2=1.05e-2, speedup=35.15x (k=16, rank=512, max_iters=8)
- Best speedup:  rel_l2=3.43e-2, speedup=67.43x (k=16, max_iters=4)

Targets (EQ solver should dramatically improve speedup):
- Accuracy end: val_rel_l2 < 1e-2
- Speedup end:  speedup > 1000x (FOM scales O(N^3), EQ cost is N-independent)

## Experiment order — ANCHOR FIRST

**Run 1 — High-accuracy anchor**: k_dim=16, rank=512, max_iters=10, n_eq_snaps=80, min_eq_points=500
**Run 2 — High-speedup anchor**: k_dim=8, rank=128, max_iters=2, n_eq_snaps=80, min_eq_points=300
**Run 3 — Middle**: k_dim=12, rank=256, max_iters=6
**Run 4+ — Bisect Pareto gap**: vary k_dim ∈ {4,8,12,16,24}, max_iters ∈ {2,4,6,8,10}

## What you can modify

Only the hyperparameter block in `run_and_benchmark()`. **Do NOT change N=128**.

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

Job prefix: `p3d_N128`. Walltime: 4 hours. Memory: 96G.

## Results TSV schema

```
commit\tval_rel_l2\tspeedup\tmemory_gb\tstatus\tdescription
```

## Halt conditions

- >50 SLURM submissions
- >150 GB in parent directory
- 3 consecutive same-error crashes
