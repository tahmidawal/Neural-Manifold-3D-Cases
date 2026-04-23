# program.md — Poisson-3D Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Push the Poisson-3D NM-ROM to its best possible (accuracy, speedup) Pareto frontier.
Focus resolutions: N ∈ {32, 64, 128}. N=256 is a stretch goal.

Targets:
- Accuracy: `val_rel_l2 < 5e-3` at N=32/64, `< 1e-2` at N=128
- Speedup: `> 80x` at N=32, `> 50x` at N=64, `> 30x` at N=128

## Paper context

Same paper as Poisson-2D. The 3D case uses matrix-free CG in the GN inner loop
(VJP + CG) rather than explicit EQ jacfwd. Key known issue: speedup drops as N
grows (82x→53x→35x→12x) because the VJP+CG inner loop operates on the full N³
field. The fix is to port the EQ V_eq trick: precompute the CP basis at EQ node
coordinates and replace the full-grid VJP with an EQ-sparse explicit Jacobian.

**Critical data note:** Only `_cg` training data variants are valid for the paper.
Training data generated with analytical sin solution (non-`_cg` variants) gives
artificially low rel_l2 because the FOM and training distribution are inconsistent.
Always use or generate CG-solved training data.

## Anti-cheating rules

1. FOM is JAX CG on full N³ mesh, tol=1e-6. Do not change this.
2. Use 4 fixed test cases (same parameter range as training, different seeds).
3. Training snapshots must be CG-solved (not analytical sin solution).
4. No encoder knowledge of (k1,k2,k3) parameters at inference — only F_test.
5. Log all runs including crashes.

## What you can modify

Only `experiment.py`:
- The `run_and_benchmark()` function
- Decoder architecture (LinearCPDecoder or improvements)
- Encoder (ViT)
- Training schedule
- GN inner solver (currently VJP+CG — can switch to EQ-sparse explicit Jacobian)
- EQ construction
- GN initialization (z=0 → encoder(F_test))

## What you cannot modify

- `run.py`, `submit.sh`, FOM solver, test cases

## Suggested experiment order

**Phase 1 — Fix known issues:**
1. Baseline at N=32 (fast, ~30 min training)
2. Encoder-init: `z_init = encoder(F_test)` instead of zeros
3. EQ port: replace VJP+CG inner loop with explicit EQ-sparse Jacobian using V_eq.
   The CP decoder output at EQ nodes: `u_eq[i] = sum_r h[r]*W_x[r,ix[i]]*W_y[r,iy[i]]*W_z[r,iz[i]]`
   Precompute `V_eq[r,i] = W_x[r,ix[i]]*W_y[r,iy[i]]*W_z[r,iz[i]]`.
   Then jacfwd over z → h(z) → V_eq.T @ h is O(k × R × n_eq) not O(k × R × N³).

**Phase 2 — Resolution sweep:**
4. N=32, 64, 128 with the best architecture from Phase 1
5. Vary k_dim ∈ {4, 8, 16, 24} for Pareto spread
6. Vary max_iters ∈ {1, 2, 4, 8} — with encoder init, fewer may suffice

**Phase 3 — Push limits:**
7. Larger k=32 at N=32/64 if memory allows
8. Amplitude normalization in autoencoder
9. N=256 if N=128 looks strong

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

Job prefix: `p3d_`. Walltime: 4 hours. Memory: 48G.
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
