# program.md — Poisson-3D N=128 Autoresearch

You are an autonomous research agent. Read this file end-to-end before doing anything.

## Goal

Build the full Pareto frontier at N=128 for the Poisson-3D NM-ROM and demonstrate
that N=128 strictly Pareto-dominates N=64 on **at least two independent points**:

1. **Accuracy point**: one run where both rel_l2 < N=64 best AND speedup > N=64 best at that accuracy
2. **Speedup point**: one run where both speedup > N=64 best AND rel_l2 < N=64 best at that speedup

These do NOT need to be the same run — two separate Pareto-improving points is fine.

**N=64 Pareto frontier to beat (both targets must be beaten):**
- N=64 accuracy anchor: rel_l2=6.64e-3, speedup=104x (Run26: k=16, rank=512, seed=0, max_iters=11, gn_tol=1e-4)
- N=64 speedup anchor: rel_l2=7.69e-3, speedup=125x (Run39: same ckpt, gn_tol=5e-2, max_iters=11)

**Targets:**
- Accuracy end: val_rel_l2 < 6.64e-3 AND speedup > 104x
- Speedup end:  speedup > 125x AND val_rel_l2 < 7.69e-3

## Current best results at N=128 (4 runs so far)

- Baseline (job 36706858): rel_l2=1.45e-2, speedup=89x
  - k=16, rank=512, max_iters=25, n_eq_snaps=200, seed=default, on cc1gpu A100-40G
  - gn_iters_mean=25.00 (hit max every case) — GN NOT converged, case3=3.1%
  - ROM=10ms, FOM=0.89s → 89x
  - AE val loss: 5.63e-3 (good manifold quality)
  - Node: cc1gpu (A100-40G), expect ~10ms ROM (vs s1cmp A100-80G ~7ms estimate)

The baseline accuracy 1.45e-2 is WORSE than N=64 (6.64e-3) because GN hit max_iters=25.
The AE itself is good (val=5.63e-3). The problem is GN convergence — need more iterations
or better EQ coverage. Do NOT retrain from scratch until you have exhausted EQ-only tuning.

## Critical lessons from N=64 (39 runs, 35 SLURM jobs) — read carefully

These are ordered by impact. Apply them before designing any run.

### 1. Node type is the single biggest speedup lever

**What happened at N=64:** The same checkpoint gave 73x on cc1gpu (A100-40G) vs 104x on
s1cmp (A100-80G) — a 40% gap from node type alone. Runs 36, 37 were wasted on cc1gpu;
Run26 on s1cmp gave the final best.

**At N=128:** ROM is ~10ms on cc1gpu A100-40G. On s1cmp A100-80G it will likely be ~7ms.
FOM=0.89s → speedup 89x → 127x just from switching nodes.

**Action:** Set `--constraint=a100-80G` in submit.sh for ALL benchmark runs. Never report
a final speedup number from a cc1gpu node. The baseline 89x was on cc1gpu — it is
pessimistic.

### 2. gn_tol early-exit is a free speedup boost (~20-30%)

**What happened at N=64:** gn_tol=1e-2 reduced mean GN iters from 25 → 8.75 → +12% speedup
(Run37: 83x vs Run36: 73x). gn_tol=5e-2 further reduced to 6.75 iters → median 125x vs 111x.
Accuracy stayed safe because easy cases were already converged at early exit.

**At N=128:** Baseline has gn_iters_mean=25 (maxed). Loosening gn_tol to 5e-2 won't help
much until GN is actually converging — first fix convergence (more iters or more EQ snaps),
then loosen tol. Once cases converge in <25 iters, apply gn_tol=5e-2.

### 3. EQ snapshot count drives accuracy — more is better up to ~600

**What happened at N=64:** n_eq_snaps=200 → rel_l2=7.4e-3; snaps=400 → 7.26e-3;
snaps=500 → 6.88e-3; snaps=600 → 6.64e-3. Plateau hit around 600.

**At N=128:** Start with n_eq_snaps=200 (baseline). Push to 400, 600 to reduce case3 error.
Dataset has 400 training snapshots — n_eq_snaps cannot exceed 400.

### 4. max_iters threshold: need enough iters for hardest case to converge

**What happened at N=64:** max_iters < 11 caused case2/3/4 divergence catastrophically
(5 iters → case3=57%, 8 iters → case2=23.6%). max_iters=11 was the sweet spot.

**At N=128:** Baseline with max_iters=25 still didn't converge (gn_iters_mean=25.00).
This means the hardest case needs MORE than 25 iters, OR EQ quality is too low for
fast convergence. Try both: increase max_iters to 35-50, AND increase n_eq_snaps.

### 5. rank=512 is the minimum — lower rank kills GN convergence

**What happened at N=64:** rank=256 → case3=3.3%, avg=1.18e-2 (Run29).
rank=1024 → case3=2.83%, avg=10.6% (Run22, Jacobian disruption).
rank=512 is the only stable value.

**At N=128:** Keep rank=512. Do NOT experiment with rank until after baseline is solid.

### 6. Architecture changes hurt more than they help

**What happened at N=64:**
- k=20 (Run14): case1 blew up 27.2%, GN diverges
- hidden_dim=512 (Run21): catastrophic 37%/26% (GN Jacobian disrupted by wider MLP)
- rank=1024 (Run22): catastrophic (Jacobian disrupted by larger CP tensor)
- num_enc_layers=6 (Run20): degraded to 8.35e-3 from 6.88e-3
- embed_dim=128 (Run25): case3=2.45%, avg=9.75%
- 150k epochs (Run8): hurt vs 100k (overfitting or LR schedule mismatch)

**At N=128:** Do NOT change hidden_dim, num_enc_layers, embed_dim, or rank from defaults
(rank=512, hidden_dim=256, num_enc_layers=4, embed_dim=64). Only vary k_dim once
baseline is solid.

### 7. seed matters for manifold quality

**What happened at N=64:** Default seed gave case3 floor ~1.77%; seed=0 gave 1.67% (Run26).
seed=1 gave catastrophic case3=30% (Run28).

**At N=128:** First get a working baseline, then try seed=0. Avoid seed=1. The baseline
job 36706858 ran on s1cmp005 — check if it used the default seed.

### 8. The CP decode bottleneck limits maximum speedup

**What happened at N=64:** ROM is split ~50/50 between EQ solve (O(|S|·R·k)) and
decode_full (O(rank×N³)). At N=64: eq~2.5ms, dec~2.2ms per GN iter. With 6.75 mean iters:
ROM ≈ 6.75 × 4.7ms ≈ 32ms total... wait — actual ROM was 4.7ms total. That means JAX
while_loop amortizes: the 6.75ms is the total ROM time, not per-iter.

At N=128: ROM is 10ms (baseline, 25 iters). Decode is O(rank×128³) = 8x more expensive
than N=64 decode. FOM is O(N³) = 8x more → speedup ratio should be preserved.
FOM at N=128 = 0.89s. If ROM at N=128 with proper convergence (e.g., 11 iters) is ~7ms
on s1cmp, speedup = 0.89/0.007 ≈ 127x. That already exceeds N=64's 125x.

**The key insight**: At N=128, FOM scales as N³ (~8x from N=64), but ROM also scales
as N³ through decode — the ratio stays roughly constant. The gain over N=64 comes from:
(a) FOM/ROM ratio being slightly better on s1cmp (larger L2 cache at N=128 helps FOM more),
(b) AE quality — if manifold is better, fewer GN iters needed.

### 9. Per-case timing diagnostics are essential

**What happened at N=64:** Added per-case timing (eq_t, dec_t) in Run29+ revealed that
EQ solve and decode each contribute ~half of ROM time. This prevented wrong hypotheses
about where to optimize.

**At N=128:** The experiment.py should already have per-case timing. Confirm the output
shows `(eq=Xs dec=Ys)` per case. If not, add it before submitting.

### 10. k=8 rank=128 is a dead end for speedup at N=64 (and likely N=128)

**What happened at N=64:** k=8 rank=128 gave ROM ~7ms per iter (same as k=16 rank=512!).
The decode cost is O(rank×N³) — at k=8 rank=128, the GN solve is cheaper but decode
is only 4x cheaper (128 vs 512). Result: overall ROM barely faster, accuracy much worse.

**At N=128:** Same logic applies. k=8 rank=128 is unlikely to help. Focus on k=16 rank=512
with tuned gn_tol and max_iters.

## Experiment plan

### Phase 1 — Fix GN convergence (EQ-only, reuse baseline checkpoint)

The baseline AE val=5.63e-3 is excellent. The GN is hitting max_iters=25 — fix that first.

**Run 1**: k=16, rank=512, max_iters=50, n_eq_snaps=200, gn_tol=1e-4, EQ-only, a100-80G
- Reuse baseline checkpoint (job 36706858 outdir)
- Hypothesis: 25 iters is simply not enough; 50 gives GN room to converge
- Watch: does gn_iters_mean drop below 50? If yes, what's case3 error?

**Run 2**: k=16, rank=512, max_iters=50, n_eq_snaps=400, gn_tol=1e-4, EQ-only, a100-80G
- Reuse baseline checkpoint
- Hypothesis: more EQ coverage reduces GN steps needed (same as N=64: 600 snaps helped)
- Note: N=128 dataset has 400 training snapshots → max n_eq_snaps=400

### Phase 2 — Apply gn_tol early-exit once GN converges

Once Phase 1 establishes a run where gn_iters_mean < max_iters:

**Run 3**: same as best Phase 1 config but gn_tol=5e-2
- Hypothesis: easy cases exit early (as at N=64), boosting speedup ~20-30%
- Target: if Phase 1 gives ~127x on s1cmp, Phase 2 should give ~150x+

### Phase 3 — Node + seed tuning

**Run 4**: best Phase 2 config, seed=0, a100-80G
- At N=64, seed=0 gave +0.2% accuracy (case3: 1.77% → 1.67%)

### Phase 4 — Push accuracy with more snaps (if still above target)

**Run 5+**: n_eq_snaps=400 + seed=0 + gn_tol=5e-2
- Combine all gains: node, gn_tol, snaps, seed

## What you can modify

Only the hyperparameter block in `run_and_benchmark()`. **Do NOT change N=128**.
**Do NOT change patch_size below 16** — patch_size=8 gives 4096 tokens → OOM on A100.

## AE reuse — skip retraining when possible

The autoencoder at N=128 takes ~4hrs to train (38 min/epoch × not many epochs, but
actually ~3.8hrs for 60k epochs per job 36706858 on cc1gpu — even longer on s1cmp).
If the next run only changes max_iters, gn_tol, n_eq_snaps, or min_eq_points,
**do NOT retrain — load the checkpoint from the baseline outdir instead.**
Only retrain when k_dim, rank, hidden_dim, num_epochs, or seed change.

Baseline checkpoint location: check the baseline outdir in experiment.py.

## Node constraint — CRITICAL

Always use `--constraint=a100-80G` in submit.sh for benchmark runs.
The baseline 89x was on cc1gpu A100-40G — that is a pessimistic number.
s1cmp A100-80G nodes give ~30-40% lower ROM time → higher speedup.

For full AE retraining: `--constraint=a100-80G` is still preferred.
Exception: if all s1cmp nodes are busy, `--constraint=a100` is acceptable for
training-only jobs (accuracy won't change), but always re-benchmark on s1cmp.

## GPU fallback

- **Full training run** (AE retrain): requires A100-80G (`--constraint=a100-80G`).
- **EQ-only / benchmark-only**: also use a100-80G for valid speedup numbers.
  Do NOT use P100 or V100 for final benchmark numbers — they are 3-5x slower.

## NNLS timeout warning

EQ NNLS should complete in **under 25 minutes** at N=128 with n_eq_snaps=400.
If running >30 minutes in NNLS, cancel and investigate.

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
