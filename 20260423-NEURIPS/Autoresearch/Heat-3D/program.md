# program.md — Heat-3D Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Push the Heat-3D NM-ROM to its best possible (accuracy, speedup) Pareto frontier.
Focus resolutions: N ∈ {32, 64, 128}.

Current best results (from prior sweeps — your starting point):
- N=32: rel_l2=8.29e-02, speedup=8.62x
- N=64: rel_l2=9.02e-02, speedup=8.34x
- N=128: rel_l2=1.40e-01, speedup=8.61x

Targets:
- Accuracy: `val_rel_l2 < 5e-2` at N=32/64, `< 8e-2` at N=128
- Speedup: `> 10x` at all resolutions

## Paper context

Heat-3D is the transient parabolic case. Unlike Poisson (cold-start), Heat uses
warm-starting from the previous timestep — z_init at step t+1 comes from z_final at
step t. This already gives good GN convergence. The bottleneck is different:

1. **EQ is critical here** — the full-mesh run gives rel_l2 = 1.7e+12 (diverges).
   The EQ sparse evaluation must stay.
2. **V_eq is already implemented correctly** in this script — the CP basis is evaluated
   only at EQ node coordinates via `V_eq[r,i] = W_x[r,ix]*W_y[r,iy]*W_z[r,iz]`.
   This is the right architecture.
3. **Main lever is model quality**: k_dim, rank, and training epochs control how well
   the decoder represents the heat manifold. The manifold has larger Kolmogorov width
   than Poisson (time-dependent + mixed kappa), so larger k may help.
4. **Scale factor s**: The joint (z, s) formulation where s is a per-trajectory scale
   factor is already implemented. This helps with varying-amplitude ICs.

Known good configs (from prior sweeps):
- N=32: k=40, rank=512, n_eq=320 (from eqs32) → rel_l2=8.29e-2
- N=64: k=24, rank=512, n_eq=768 (from eqs32) → rel_l2=9.02e-2
- Best accuracy ever at N=64: k=8, n_eq=64 → rel_l2=9.59e-2 but speedup=9.59x

## Anti-cheating rules

1. FOM is 50-step implicit Euler with JAX CG, tol=1e-6. Do not change this.
2. Evaluate on 10 held-out val trajectories (LHS-sampled, seed 9999).
3. Do not evaluate on training trajectories.
4. EQ must be NNLS-based (no full-mesh evaluation — it diverges).
5. Report median speedup over all 10 trajectories.
6. Log all runs including crashes.

## What you can modify

Only `experiment.py` (the `run_and_benchmark()` function and everything it calls):
- Decoder architecture
- Encoder architecture
- Training: epochs, LR, batch size, optimizer
- GN solver: max_iters, tolerance, damping
- EQ construction: n_eq_samples, min_eq_points
- Number of timesteps (must stay 50 — changing this is cheating)
- Scale factor formulation

## What you cannot modify

- `run.py`, `submit.sh`, FOM solver, val trajectory seeds

## Suggested experiment order

**Phase 1 — Beat the baseline:**
1. Baseline at N=64 (fastest to run, known ground truth)
2. Increase k_dim from 24 to 32 or 40 — the heat manifold likely needs more modes
3. Increase training epochs from current to 150k — more training may help with
   the time-varying manifold
4. Try amplitude normalization: `scale = max(|u|) + eps`; divide by scale before
   encoding, multiply after decoding. This normalizes the IC amplitude variation.

**Phase 2 — Architecture improvements:**
5. Deeper MLP in LinearCPDecoder (3 layers instead of 2)
6. Larger hidden_dim (512 instead of 256)
7. More EQ samples (n_eq_samples=32 or 64) to get a better NNLS basis
8. Try separate encoders for IC vs kappa parameter

**Phase 3 — Resolution sweep:**
9. N=32 and N=128 with best config from Phase 1-2
10. Vary k_dim ∈ {8, 16, 24, 32, 40} for Pareto spread
11. Vary max_iters ∈ {4, 6, 10, 15} for speedup-accuracy tradeoff

## The experiment loop

LOOP FOREVER:
1. Read `git log --oneline -5` and last ~10 rows of `results.tsv`
2. Form hypothesis → commit message
3. Edit `experiment.py`, commit
4. `sbatch submit.sh` → job id
5. Poll `squeue -j <jobid>` every 5 min
6. Grep summary block from `slurm-<jobid>.out`
7. Append row to `results.tsv`
8. Keep if Pareto-improves (better accuracy OR better speedup without hurting the other);
   discard + `git reset --hard HEAD~1` otherwise

## SLURM conventions

Job prefix: `h3d_`. Walltime: 4 hours. Memory: 48G.
Scancel if still running after 4.5 hours.

## Results TSV schema

```
commit\tval_rel_l2\tspeedup\tmemory_gb\tstatus\tdescription
```

## Budget

~50 experiments. ~4 hours each. 150 GB disk ceiling.

## Halt conditions

- >50 SLURM submissions
- >150 GB in this directory
- 3 consecutive same-error crashes
- `run.py` or `submit.sh` modified

## First action

Read this file. Then read `experiment.py` and `run.py`. Then `sbatch submit.sh`.
Never run Python on the login node. You are autonomous.
