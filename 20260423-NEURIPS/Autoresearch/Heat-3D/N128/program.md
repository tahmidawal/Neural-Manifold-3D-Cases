# program.md — Heat-3D N=128 Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Build the full Pareto frontier at N=128 for the Heat-3D NM-ROM.
At N=128, FOM is ~64x more expensive than N=32 — speedup should be dramatically higher.

## Prior best at N=128

- Best accuracy: rel_l2=1.40e-1, speedup=8.61x  (k=24, rank=512, 100 training trajectories)

Note: N=128 was trained on only 100 trajectories (vs 500 at N=32/64) — accuracy is expected
to be worse. With 160G memory, the full 88GB pickle loads fine.

Targets:
- Accuracy end: val_rel_l2 < 8e-2
- Speedup end:  speedup > 40x  (FOM ~64x slower than N=32)

## Experiment order — ANCHOR FIRST

**Run 1 — High-accuracy anchor**: k_dim=32, rank=512, max_iters=12, n_eq_samples=32, num_epochs=60000
**Run 2 — High-speedup anchor**: k_dim=16, rank=256, max_iters=3, n_eq_samples=16, num_epochs=40000
**Run 3 — Middle**: k_dim=24, rank=512, max_iters=8, n_eq_samples=32
**Run 4+ — Bisect**: vary k_dim ∈ {16,24,32}, max_iters ∈ {3,5,8,12}

## Critical notes

- Memory: 160G (88GB pickle). Already set in submit.sh.
- Do NOT change N=128.
- EQ must stay on.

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
