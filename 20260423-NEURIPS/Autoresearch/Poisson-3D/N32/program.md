# program.md — Poisson-3D N=32 Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Build the full Pareto frontier at N=32 for the Poisson-3D NM-ROM.
The paper needs to show two things across resolutions (N=32, 64, 128):
1. **Accuracy is flat or improves with N** — rel-L2 stays ~6e-3 regardless of grid size
2. **Speedup increases with N** — because EQ cost is O(k*n_eq), N-independent, while FOM scales O(N^3)

Your job is N=32. Anchor both ends of the Pareto curve, then fill the middle.

## Prior best at N=32

From prior sweeps (VJP+CG solver, now replaced by EQ):
- Best accuracy: rel_l2=6.24e-3, speedup=82.55x (k=16, rank=256, max_iters=8)
- Best speedup:  rel_l2=1.16e-1, speedup=141.99x (k=16, max_iters=4)

Targets (EQ solver should improve speedup while matching accuracy):
- Accuracy end: val_rel_l2 < 5e-3
- Speedup end:  speedup > 150x (EQ removes N^3 bottleneck)

## Experiment order — ANCHOR FIRST

**Run 1 — High-accuracy anchor**: k_dim=24, rank=512, max_iters=10, n_eq_snaps=80, min_eq_points=400
**Run 2 — High-speedup anchor**: k_dim=8, rank=128, max_iters=2, n_eq_snaps=80, min_eq_points=200
**Run 3 — Middle**: k_dim=16, rank=256, max_iters=6
**Run 4+ — Bisect Pareto gap**: vary k_dim ∈ {4,8,16,24,32}, max_iters ∈ {2,4,6,8,10}

Keep any run that Pareto-improves (better accuracy OR better speedup without hurting the other).

## What you can modify in experiment.py

Only the hyperparameter block at the top of `run_and_benchmark()`:
- k_dim, rank, hidden_dim
- num_epochs, batch_size, peak_lr
- max_iters, gn_tol
- n_eq_snaps, min_eq_points

**Do NOT change N=32** — this subfolder is N=32 only.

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

Job prefix: `p3d_N32`. Walltime: 4 hours. Memory: 48G.

## Results TSV schema

```
commit\tval_rel_l2\tspeedup\tmemory_gb\tstatus\tdescription
```

## Halt conditions

- >50 SLURM submissions
- >150 GB in parent directory
- 3 consecutive same-error crashes
