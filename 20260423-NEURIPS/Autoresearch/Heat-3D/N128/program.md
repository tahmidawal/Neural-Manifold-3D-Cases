# program.md — Heat-3D N=128 Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Run the experiment loop **until N=128 strictly Pareto-beats N=64** on BOTH the
accuracy axis AND the speedup axis. The targets can be met in **separate runs**
(one run for accuracy, one for speedup) — they do NOT have to be in the same row.
Keep iterating until the Stop condition (see end of this file) is met.

**Paper scaling claim to establish:**
- N=64 best speedup: 18.35x at val=9.11e-2 (k=40 ckpt + n_eq_samples=64)
- N=64 best accuracy: val=7.68e-2 at 8.66x (k=40, 100k epochs, fresh-train)
- **Required pass**: val < 7e-2 AND speedup > 20x (across separate runs).
- **Stretch goal** (only if user asks): val < 5e-2 AND speedup > 40x.

The FOM at N=128³ is ~8x slower than N=64³, while the EQ per-step cost grows slowly with N.
So the same number of GN iterations should give ~8x more speedup than at N=64.

## Validated baseline at N=128

- Baseline: rel_l2=2.146e-1, speedup=8.89x (k=24, rank=256, max_iters=10, n_eq_samples=32, 40k epochs)
- Last 40k-epoch run was hitting val ~6.5e-2 at epoch 40k — training cut off by 4hr walltime.

## CRITICAL — these fixes are already applied (do not undo)

The following structural fixes are already in `experiment.py` and `patch_nnls.py`. They
were learned the hard way at N=64 and are MANDATORY at N=128 (which is 8x bigger).

### Fix 1 — CP-structured Jacobian (avoids OOM)

The naive `jax.jacfwd(cd)(z_next)` in EQ construction would build a full
(N³, k) = (2.1M, k) Jacobian per pair — 200 MB × n_eq_samples × peak XLA copies → 10s of GB.
At N=128 this also triggers a multi-hour XLA fusion compile that hangs.

**Fix in place:** EQ block exploits decoder structure. The CP decoder is
`u(z) = mask * (h(z) @ V_full + b) + u_g` where `V_full[r, n] = W_x[r,ix(n)]*W_y[r,iy(n)]*W_z[r,iz(n)]`.
The Jacobian factors as `J_int = Jh @ V_int` where `Jh = ∂h/∂z` is the tiny `(rank, k)`
MLP Jacobian and `V_int` is the `(rank, N_int)` CP basis at interior nodes. **Never call
`jax.jacfwd` on a function whose output is N³ at this resolution.**

### Fix 2 — JAX-eager EQ encode (avoids JIT-compile hang)

At N=128, every NEW `jax.jit` for an N³-output function takes 10–60+ minutes to compile,
or hangs entirely. The EQ phase encodes `n_eq_samples` snapshots one-by-one — each is a
new shape from the model's batched val-loss vmap, so JIT recompiles each time.

**Fix in place:** EQ encode runs inside `with jax.disable_jit():` — eager GPU dispatch
takes seconds per snapshot. Decoder MLP Jacobian uses an analytic numpy chain rule
(no JAX, no JIT). Residuals computed with manual numpy stencil. G matrix built via a
single batched BLAS matmul. **Do not re-JIT the EQ block.**

### Fix 3 — NNLS maxiter cap (avoids 8M-iteration hang)

`scipy.optimize.nnls` defaults `maxiter = 4 * ncols`. At N=128 with eq_mode='nnls',
G shape is `(k * n_eq_samples, N_int)` ≈ `(k*32, 2.07M)`. Default maxiter = 8.4M → hangs.

**Fix in place:** `patch_nnls.py` monkey-patches `scipy.optimize.nnls` to cap maxiter at
`3 * nrows` (typically `3 * k * n_eq_samples` ≈ 2304 for k=24, n_eq=32). Loaded automatically
via submit.sh. **NNLS at N=128 should finish in 5–25 minutes; if it has been running
>40 minutes, cancel and investigate.**

### Fix 4 — Checkpoint reuse (saves 3+ hours per run)

`experiment.py` now checks for `outdir/checkpoint_vitcp.pkl` at training time. If present,
training is skipped and params are loaded directly. This means:
- **Same `outdir` + same architecture (k, rank, hidden, patch, embed) ⇒ training skipped.**
- **Change architecture or want a fresh model ⇒ change `outdir` to a new path** (e.g.
  `/.../runs/N128_run3`) so the checkpoint check fails and training starts fresh.
- For runs that only change ROM-time knobs (`max_iters`, `gn_tol`, `n_eq_samples`), keep
  `outdir` the same and skip the 3hr training.

## Known accuracy bottleneck — critical

Low diffusivity cases (κ~0.01–0.015) cause 17–30% error at N=64 and likely at N=128 too.
Training κ is log-uniform on [0.01, 0.5] — the stiff end is hard to learn.

**Primary lever for accuracy: increase k_dim.** N=64 sweet spot was k=40. At N=128 try
k=32 first (memory-safe), then k=40 if memory permits. Bump `num_epochs` to 60k–80k.

**Speedup lever: more EQ coverage.** N=64 went from 11.56x → 18.35x by doubling
`n_eq_samples` from 32 to 64 (same checkpoint, EQ-only re-run). Same trick should work
at N=128 — once you have a good checkpoint, re-run with n_eq_samples=64 and reuse it.

**Speedup lever: smaller k + fewer max_iters** — for the speedup anchor.

Targets (must beat N=64 on BOTH axes, can be in separate runs):
- Accuracy end: val_rel_l2 < 7e-2  (N=64 best: 7.68e-2)
- Speedup end:  speedup > 20x      (N=64 best: 18.35x); ideally > 40x

## Experiment order — ANCHOR FIRST

**Run 1 — High-accuracy anchor**: k_dim=32, rank=512, max_iters=12, n_eq_samples=32, num_epochs=80000
**Run 2 — Speedup boost on Run 1 ckpt**: SAME outdir, n_eq_samples=64 (no retrain — just rebuild EQ + benchmark)
**Run 3 — High-speedup anchor (fresh)**: k_dim=16, rank=256, max_iters=3, n_eq_samples=16, num_epochs=40000, NEW outdir
**Run 4+ — Bisect**: vary k_dim ∈ {16,24,32}, max_iters ∈ {3,5,8,12}

If Run 1's training gets close to the 8hr walltime without converging, cancel near the
walltime, save the checkpoint manually, and resume in Run 2. Or restart with `num_epochs=60000`.

## NNLS timeout warning

EQ NNLS should complete in **under 25 minutes** at N=128. If running >40 minutes in the
NNLS step, cancel and investigate. Normal causes: too many EQ candidate points, degenerate
G matrix, memory pressure.

## Critical notes

- EQ MUST stay on (eq_mode='nnls') — full-mesh diverges.
- Memory: 160G needed (88GB pickle). Already set in submit.sh.
- Do NOT change N=128. Do NOT change `patch_size=16` (smaller patches → 32k tokens → attention OOM).
- If low-κ accuracy is poor at k_dim=32, try n_eq_samples=64 OR k_dim=40 (with new outdir).

## GPU fallback

A100s are preferred but not always available. Rules:
- **Full training run** (no checkpoint exists): requires A100 (`--constraint=a100`).
- **EQ-only / benchmark-only** (checkpoint loaded, just rebuild EQ weights + benchmark):
  can use a cheaper GPU (V100, P100). Drop `--constraint=a100` and `--gres=gpu:a100:1`,
  replace with `--gres=gpu:1`. Restore for the next training run.

**Node-dependent timing warning (learned at N=64):**
Speedup is sensitive to which node you land on. On `s1cmp005` (A100-80G) the FOM is fast
(~50s) but the JAX ROM is slow (~12s) → low speedup ratio. On `p1cmp073` (P100) FOM is
slow (~166s) and ROM is also slower-but-proportional (~8s) → high speedup ratio. For the
fairest speedup numbers, prefer P100 nodes or exclude `s1cmp005`/`cc1gpu004` via:
`#SBATCH --exclude=s1cmp005,cc1gpu004`.

## The experiment loop

LOOP UNTIL THE PARETO GOAL IS MET (see "Stop condition" below):
1. Read `git log --oneline -5` and last ~10 rows of `results.tsv`
2. Check stop condition (below) — if met, STOP and report final summary; otherwise continue
3. Form hypothesis → commit message
4. Edit `experiment.py` hyperparameter block ONLY (lines ~675–694), commit
5. `sbatch submit.sh` → job id (drop A100 constraint if EQ-only run with same outdir)
6. Monitor with `squeue -j <jobid>` and `tail slurm-<jobid>.out`
7. Grep summary block from `slurm-<jobid>.out` after job done
8. Append row to `results.tsv` (force-add: `git add -f results.tsv` — file is .gitignored)
9. Keep if Pareto-improves; discard + `git reset --hard HEAD~1` otherwise
10. Go to 1

## Stop condition — when to declare success

The N=128 Pareto goal is met when BOTH of the following are true across the
accumulated runs in `results.tsv` (NOT necessarily in the same row — separate
runs for the accuracy anchor and the speedup anchor are acceptable, just like
at N=64):

- **Accuracy axis**: at least one `keep`-status row has `val_rel_l2 < 7e-2`
  (beats N=64's best 7.68e-2 by a clear margin).
- **Speedup axis**: at least one `keep`-status row has `speedup > 20x`
  (beats N=64's best 18.35x by a clear margin).

When both are met, STOP the loop, write a final commit summarizing the two
champion rows (one for accuracy, one for speedup — possibly the same row if
you got lucky), and report the result. **Do not keep iterating past success
unless the user explicitly asks you to push for the stretch goal**
(val < 5e-2 AND speedup > 40x).

If after ~10 runs you have not met either target, re-read the "Known accuracy
bottleneck" section and consider larger k_dim (40), more epochs (100k), or
different EQ coverage. If after ~20 runs you have met one target but not the
other, focus all remaining runs on the unmet axis.

If you're stuck — same-error crashes, NNLS hangs, OOM — pause and report to
the user before burning more runs.

## SLURM conventions

Job prefix: `h3d_N128`. Walltime: 8 hours (set in submit.sh — needed for 80k epochs at N=128).
Memory: 160G. Submit from this directory: `sbatch submit.sh` writes `slurm-<jobid>.{out,err}`
to this directory.

## Results TSV schema

```
commit\tval_rel_l2\tspeedup\tmemory_gb\tstatus\tdescription
```

`results.tsv` is .gitignored — use `git add -f results.tsv` to commit it.

## Halt conditions

- >50 SLURM submissions
- >150 GB in parent directory
- 3 consecutive same-error crashes
