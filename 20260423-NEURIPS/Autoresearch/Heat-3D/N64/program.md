# program.md — Heat-3D N=64 Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Build the full Pareto frontier at N=64 for the Heat-3D NM-ROM **and demonstrate the
scaling story the paper needs**: N=64 must be strictly Pareto-better than N=32 on BOTH
axes simultaneously — i.e., lower rel-L2 AND higher speedup than the best N=32 results.

**Paper scaling claim to establish:**
- N=32 best: rel_l2=9.29e-2, speedup=8.53x (Run10); speedup frontier 10.4x at 17.8% (Run12)
- N=64 must beat BOTH: rel_l2 < 9e-2 AND speedup > 10.4x — ideally rel_l2 < 5e-2, speedup > 15x

The FOM is ~8x slower at N=64³ vs N=32³; the EQ cost is N-independent. So the same
number of GN iterations should give ~8x more speedup at N=64 than N=32, with equal or
better accuracy (more DOF → richer training data → better manifold).

## Validated baseline at N=64

- Baseline: rel_l2=1.27e-1, speedup=9.26x (k=24, rank=512, max_iters=10, n_eq_samples=32, epochs=40k)
- Training val was 2.42e-2 — the generalization gap is from extreme low-κ benchmark cases

## CRITICAL — OOM crash fix (read before any run)

The previous job (36711389) crashed with OOM (275 GB allocation) at line ~929 in
experiment.py: `J_D = jax.jacfwd(cd)(z_next)` inside `get_integrand` computes the
full N³×k Jacobian for EQ construction, which is 64³×40 × 4 bytes ≈ 275 GB.

**Fix before the first run**: in the EQ construction block (the `else` branch after
`eq_mode == 'full'`), replace the full-grid `jax.jacfwd(cd)(z_next)` with V_eq-sparse
evaluation. The correct pattern is already implemented in the warm-start benchmark loop
(lines ~940-986): precompute `V_eq[r,i] = W_x[r,ix[i]]*W_y[r,iy[i]]*W_z[r,iz[i]]`
at EQ candidate node coordinates, then `J_row = Jh @ V_eq` where `Jh` is the small
rank-code Jacobian. Apply this same pattern to `get_integrand`. Without this fix,
every run at N=64 will OOM.

## Known accuracy bottleneck — critical

Low diffusivity cases (κ~0.01–0.015) cause 27–30% error; moderate-κ cases give 2–12% error.
Training κ is log-uniform on [0.01, 0.5] — the stiff end is hard to learn.

**Primary lever for accuracy: increase k_dim to 40+.** This was not yet tried at N=64.
**Secondary: more epochs** — 40k was the baseline; try 80k for the accuracy anchor.
**Speedup lever: reduce max_iters** — currently 10, try 3 for the speedup anchor.

Targets (must beat N=32 on BOTH axes):
- Accuracy end: val_rel_l2 < 5e-2  (N=32 best: 9.29e-2)
- Speedup end:  speedup > 15x      (N=32 best: 10.4x)

## Experiment order — ANCHOR FIRST

**Run 1 — High-accuracy anchor**: k_dim=40, rank=512, max_iters=15, n_eq_samples=32, num_epochs=80000
**Run 2 — High-speedup anchor**: k_dim=16, rank=256, max_iters=3, n_eq_samples=16, num_epochs=40000
**Run 3 — Middle**: k_dim=24, rank=512, max_iters=8, n_eq_samples=32, num_epochs=60000
**Run 4+ — Bisect**: vary k_dim ∈ {16,24,32,40}, max_iters ∈ {3,5,8,12,15}

## NNLS timeout warning

EQ NNLS (building the quadrature weights) should complete in **under 15 minutes** at N=64.
If the job has been running for >20–25 minutes and is still in the NNLS step, something
is wrong — cancel the job, check the log, and investigate before resubmitting.
Normal causes: too many EQ candidate points, degenerate G matrix, memory pressure.

## Critical notes

- EQ MUST stay on (eq_mode='nnls') — full-mesh diverges (rel_l2=1.7e+12)
- Memory: 160G needed (55GB pickle). Already set in submit.sh.
- Do NOT change N=64.
- If low-κ accuracy is still poor at k_dim=40, try n_eq_samples=64.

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

Job prefix: `h3d_N64`. Walltime: 4 hours. Memory: 160G.

## Results TSV schema

```
commit\tval_rel_l2\tspeedup\tmemory_gb\tstatus\tdescription
```

## Halt conditions

- >50 SLURM submissions
- >150 GB in parent directory
- 3 consecutive same-error crashes
