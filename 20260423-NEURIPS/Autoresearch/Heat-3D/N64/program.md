# program.md — Heat-3D N=64 Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Build the full Pareto frontier at N=64 for the Heat-3D NM-ROM.
The paper needs to show speedup increasing with N and accuracy staying flat or improving.

## Prior best at N=64

- Best accuracy: rel_l2=9.02e-2, speedup=8.34x  (k=24, rank=512, n_eq=768)
- Recent run:    rel_l2=1.27e-1,  speedup=10.6x  (k=24, epochs=40k — accuracy hurt by kappa distribution)

Note: the 1.27e-1 result had poor accuracy on extreme kappa values (kappa~0.01).
If you see similar pattern, consider widening the training kappa range or increasing k_dim.

Targets:
- Accuracy end: val_rel_l2 < 5e-2
- Speedup end:  speedup > 20x  (FOM is 8x slower than N=32, EQ cost unchanged)

## Experiment order — ANCHOR FIRST

**Run 1 — High-accuracy anchor**: k_dim=40, rank=512, max_iters=15, n_eq_samples=32, num_epochs=80000
**Run 2 — High-speedup anchor**: k_dim=16, rank=256, max_iters=3, n_eq_samples=16, num_epochs=40000
**Run 3 — Middle**: k_dim=24, rank=512, max_iters=8, n_eq_samples=32, num_epochs=60000
**Run 4+ — Bisect**: vary k_dim ∈ {16,24,32,40}, max_iters ∈ {3,5,8,12,15}

## Critical notes

- EQ MUST stay on — full-mesh diverges (rel_l2=1.7e+12)
- Memory: 160G needed (55GB pickle). Already set in submit.sh.
- Do NOT change N=64.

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

Job prefix: `h3d_N64`. Walltime: 4 hours. Memory: 160G.

## Results TSV schema

```
commit\tval_rel_l2\tspeedup\tmemory_gb\tstatus\tdescription
```

## Halt conditions

- >50 SLURM submissions
- >150 GB in parent directory
- 3 consecutive same-error crashes
