# program.md — Heat-2D N=64 Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Build the full Pareto frontier at N=64 for the Heat-2D NM-ROM, then push for accuracy
and speedup improvements. This is the 2D parabolic case (50-step implicit Euler).

## Validated baseline at N=64

- Baseline: rel_l2=8.21e-3, speedup=5.10x (k=48, rank=256, dense-GN, max_iters=20)
- Dense GN (no EQ) — EQ was too sparse in prior attempts (only 24/4096 nonzero weights)

## Known crash history — do NOT repeat

1. **Crash 1**: SLURM ran from spool dir — fixed in submit.sh, do not touch submit.sh.
2. **Crash 2**: `jax.jacfwd` recompiled every GN step because `u_prev`/`kappa` were
   closed-over. Fix: pass them as explicit args to JIT functions. ALREADY FIXED in experiment.py.
3. **Crash 3**: EQ NNLS returned only 24/4096 nonzero weights → degenerate GN.
   Fix: if adding EQ, use n_eq_samples≥32 AND min_eq_points≥300.

## Primary levers

- **Accuracy**: increase k_dim (try 64, 96); more epochs (try 80k); larger hidden_dim
- **Speedup**: reduce max_iters (try 5, 8); add EQ-sparse GN (carefully — see crash 3)
- **Both**: the EQ V_eq trick (precompute W_x[:,ix]*W_y[:,iy] at EQ node coords) makes
  Jacobian evaluation O(k*rank*n_eq) instead of O(k*rank*N²)

Targets:
- Accuracy end: val_rel_l2 < 3e-3
- Speedup end:  speedup > 15x

## Experiment order — ANCHOR FIRST

**Run 1 — High-accuracy anchor**: k_dim=64, rank=256, max_iters=20, num_epochs=80000
**Run 2 — High-speedup anchor**: k_dim=16, rank=128, max_iters=5, num_epochs=40000
**Run 3 — Add EQ**: k_dim=48, rank=256, eq_mode='nnls', n_eq_samples=32, min_eq_points=300
**Run 4+ — Bisect**: vary k_dim ∈ {16,32,48,64}, max_iters ∈ {5,8,12,20}

## Critical notes

- Do NOT modify fixed.py, run.py, or submit.sh.
- Do NOT evaluate on training data.
- N=64 only in this directory — do not change N.
- Log every run including crashes.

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

Job prefix: `h2d_`. Walltime: 2 hours. Memory: 32G.

## Results TSV schema

```
commit\tval_rel_l2\tspeedup\tmemory_gb\tstatus\tdescription
```

## Halt conditions

- >40 SLURM submissions
- >80 GB in this directory
- 3 consecutive same-error crashes
