# program.md — Heat-3D N=32 Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Build the full Pareto frontier at N=32 for the Heat-3D NM-ROM.
The paper needs to show:
1. **Accuracy improves with N** — Heat-3D is harder than Poisson (time-varying), but the manifold structure stabilizes at higher N
2. **Speedup increases with N** — EQ cost is O(k*n_eq) per timestep, N-independent; FOM scales O(N^3)

Your job is N=32. Anchor both ends of the Pareto curve.

## Prior best at N=32

- Best accuracy: rel_l2=8.29e-2, speedup=8.62x  (k=40, rank=512, n_eq=320)
- Best speedup:  rel_l2=1.52e-1, speedup=8.11x   (k=24, eqs4 — limited speedup range)

Note: prior speedup range was narrow (5-10x) because EQ was limiting. With the current
implementation, vary max_iters aggressively to spread the Pareto curve.

Targets:
- Accuracy end: val_rel_l2 < 5e-2
- Speedup end:  speedup > 15x  (fewer GN iterations + smaller EQ)

## Experiment order — ANCHOR FIRST

**Run 1 — High-accuracy anchor**: k_dim=40, rank=512, max_iters=15, n_eq_samples=32, num_epochs=60000
**Run 2 — High-speedup anchor**: k_dim=16, rank=256, max_iters=3, n_eq_samples=16, num_epochs=40000
**Run 3 — Middle**: k_dim=24, rank=512, max_iters=8, n_eq_samples=32
**Run 4+ — Bisect**: vary k_dim ∈ {16,24,32,40}, max_iters ∈ {3,5,8,12,15}, n_eq_samples ∈ {16,32,64}

EQ is critical — do NOT set eq_mode='full', it diverges (rel_l2=1.7e12).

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

Job prefix: `h3d_N32`. Walltime: 4 hours. Memory: 48G.

## Results TSV schema

```
commit\tval_rel_l2\tspeedup\tmemory_gb\tstatus\tdescription
```

## Halt conditions

- >50 SLURM submissions
- >150 GB in parent directory
- 3 consecutive same-error crashes
