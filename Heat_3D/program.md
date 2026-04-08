# autoresearch — Heat 3D Autoencoder (Gaussian IC)

Autonomous research loop to improve the autoencoder for the 3D Heat equation —
minimize validation loss (target ≤ 1e-3).

---

## Scientific Goal

Reconstruct solutions of the parameterized 3D Heat equation:

    ∂u/∂t = κ ∇²u    on [0,1]³,    u=0 on ∂Ω

Initial conditions are sums of 1–3 Gaussian blobs with random centres, widths,
amplitudes, and diffusivity κ.  Grid: 32³ = 32 768 DOF.  Δt = 0.005, 50 time
steps → T = 0.25 s.

Dataset: 200 training trajectories × 51 snapshots = 10 200 snapshots, plus 20
validation trajectories × 51 = 1 020 snapshots.

**Data is already generated** and lives in
`/cluster/tufts/paralab/tawal01/NMROM/autoresearch-Heat3D/Heat_3D/data/`.
Do NOT regenerate it — just use it as-is.

### Pipeline

**Stage 1 — Autoencoder** (`train_heat_ae.py`) ← **this is the focus**:
- `Conv3DEncoder`: 3 strided conv layers (32→64→128) + multi-head attention pooling → latent z ∈ ℝ^k_dim
- `SeparableDecoder`: MLP → rank-256 CP factored field
- CoordConv input, noise augmentation, spatial augmentation (flips + rotations)
- Saves checkpoint to `checkpoint.pkl`

**Stage 2 — NM-ROM solver** (`nm_rom_heat.py`) — **out of scope for now**

### Key hyperparameters (current baseline)

- `k_dim = 32` (latent dimension)
- `RANK = 256` (CP rank)
- `conv_features = (32, 64, 128)` — encoder widths
- `hidden_dims = (256, 512, 512)` — decoder MLP
- `NUM_EPOCHS = 20 000`, `BATCH_SIZE = 64`
- LR: warmup-cosine 0 → 1e-3 → 1e-5, warmup 500 steps
- `NOISE_STD = 0.03` — noise on normalised input
- Weight decay: 1e-3
- Early-stopping patience: 8 (checked every `LOG_EVERY = 1000` epochs)

---

## Cluster environment

- **Working directory**: `/cluster/tufts/paralab/tawal01/NMROM/autoresearch-Heat3D/Heat_3D/`
- **Virtual environment**: `source /cluster/tufts/paralab/tawal01/activate_pytorch310.sh`
  This loads `module load python/3.10.4` and sets
  `PYTHONPATH=/cluster/tufts/paralab/tawal01/python310_libs/lib/python3.10/site-packages:$PYTHONPATH`
- **Additional modules** (loaded automatically by `run_inr.slurm`):
  `module load python/3.10.4 cuda/12.2 cudnn/8.9.7-12.x`
- **GPU node in use**: `s1cmp005` (SLURM job 36004095 — already allocated)
- **Current branch**: `master` (create `autoresearch/<tag>` for experiments)

---

## In-scope files (you modify ONLY this one)

- `train_heat_ae.py` — autoencoder architecture, training hyperparameters, loss, augmentation

## Fixed (do NOT modify)

- `generate_heat_data.py` — data generation (already run; data lives in `data/`)
- `nm_rom_heat.py` — NM-ROM solver (out of scope for this loop)
- `run_inr.slurm` — launcher script
- `program.md` — this file

---

## Running an experiment

```bash
cd /cluster/tufts/paralab/tawal01/NMROM/autoresearch-Heat3D/Heat_3D

# Use the already-allocated GPU node:
bash run_inr.slurm --gpu 36004095 > run.log 2>&1
```

The `--gpu 36004095` flag tells the launcher to SSH directly to `s1cmp005` (the already-allocated GPU).
If that job dies, it will automatically submit a new SLURM job instead.

**Timeout**: A typical training run takes ~3–4 minutes on A100.
If a run exceeds 15 minutes, kill it and treat as crash.

---

## Detecting completion vs crash

```bash
grep "=== Training complete ===" training.log   # must exist
```
If missing → crash. Run `tail -50 training.log` (or `run.log`) to read the error.

## Extracting results

```bash
# Primary metric
grep "Best val loss" training.log

# Supporting metrics
grep "Mean reconstruction error\|Max  reconstruction error" training.log

# Last-epoch train loss
grep "Epoch 20000\|Epoch.*train" training.log | tail -1
```

Parse examples:
- `Best val loss: 1.6955e-02`
- `Mean reconstruction error: 7.1892e-02`

---

## Metrics

| Metric | Source | Goal |
|--------|--------|------|
| `val_loss` | `training.log` → "Best val loss" | **MINIMIZE** — target ≤ 1e-3 |
| `train_loss` | `training.log` → last logged epoch | Informational |
| `mean_recon_err` | `training.log` → "Mean reconstruction error" | Informational |
| `max_recon_err` | `training.log` → "Max reconstruction error" | Informational |

---

## Logging results

Log to `results.tsv` (tab-separated). Do NOT commit this file.

Header:
```
commit	val_loss	train_loss	mean_recon_err	status	description
```

Example:
```
commit	val_loss	train_loss	mean_recon_err	status	description
a1b2c3d	1.70e-02	1.17e-02	7.19e-02	keep	baseline
b2c3d4e	8.50e-03	5.20e-03	3.10e-02	keep	increase rank to 512
c3d4e5f	2.10e-02	1.80e-02	8.50e-02	discard	reduce k_dim to 8
d4e5f6g	0.00e+00	0.00e+00	0.00e+00	crash	double hidden_dims (OOM)
```

---

## Baseline (already established — do NOT re-run)

```
commit	val_loss	train_loss	mean_recon_err	status	description
(HEAD)	1.70e-02	1.17e-02	7.19e-02	keep	baseline
```

Add this to `results.tsv` as your first entry, then start experimenting.

---

## Research directions (roughly ordered by expected impact)

### High impact — try first
1. **Increase `NUM_EPOCHS`** (20 000 → 50 000 or 100 000): Loss was still decreasing at epoch 20 000 — the model has not converged. Adjust early-stop patience accordingly.
2. **Tune learning rate** — try higher peak (3e-3) or slower cosine decay. Try longer warmup (1000–2000 steps).
3. **Reduce `NOISE_STD`** (0.03 → 0.01 or 0): The noise may be too aggressive for a small dataset, hurting final precision.
4. **Increase `LOG_EVERY` frequency or reduce patience window**: Currently patience=8 with LOG_EVERY=1000 means early-stop after 8 000 epochs of no improvement — with more epochs this may need tuning (e.g. LOG_EVERY=500, patience=15).

### Medium impact
5. **Increase model capacity**: Larger `hidden_dims` (e.g. 512, 1024), more `conv_features` (e.g. 64, 128, 256), higher `RANK` (512).
6. **Increase `k_dim`** (32 → 48 or 64): More latent capacity for complex multi-Gaussian fields.
7. **Multi-scale / spectral loss**: Add frequency-domain penalty to help reconstruct sharp features.
8. **Reduce weight decay** (1e-3 → 1e-4): May be over-regularising.
9. **Increase `BATCH_SIZE`** (64 → 128 or 256): Smoother gradients, if memory allows.
10. **Remove or reduce augmentation**: Flips/rotations may confuse the CoordConv channels — test without augmentation.

### Exploratory
11. **Different activation**: Replace `leaky_relu`/`swish` with SiLU, GELU, or Mish.
12. **Residual connections in decoder MLP**.
13. **Progressive training**: Start with lower resolution, fine-tune at 32³.
14. **Combined aggressive**: NUM_EPOCHS=100k, k_dim=48, rank=512, NOISE_STD=0.01, hidden_dims=(512, 1024).

---

## Git workflow

After each experiment:
```bash
# If keeping:
git add Heat_3D/train_heat_ae.py
git commit -m "short description"

# If discarding:
git reset --hard HEAD
```

**NEVER commit**: `results.tsv`, `*.log`, `checkpoint.pkl`, `plots/`, `data/`

---

## Decision rule

After extracting metrics, decide:
1. If `val_loss < best_val_loss_so_far` → **KEEP** (primary goal: minimize val_loss)
2. If `val_loss >= best_val_loss_so_far` → **DISCARD** (no improvement)
3. If run crashed (missing `=== Training complete ===`) → **DISCARD** as crash

Track `best_val_loss_so_far` yourself — it starts at **1.70e-02** (the baseline).

**Simplicity criterion**: All else being equal, simpler is better. A tiny val_loss improvement that adds ugly complexity is not worth it. Removing code and getting equal results is a win.

---

## Failure modes to watch for

- **Missing `=== Training complete ===`**: training crashed (NaN loss, OOM, import error)
- **val_loss > 0.5**: wildly bad — something is broken, discard
- **val_loss not improving for many experiments**: rethink approach — try more radical changes
- **Run hangs > 15 min**: kill, treat as crash, discard

---

## The experiment loop

LOOP FOREVER (until human interrupts):

1. Check `git log --oneline -5` and `cat results.tsv` to know current state and best val_loss
2. Pick the most promising untried idea from Research Directions (start from top)
3. Modify `train_heat_ae.py`
4. `git add Heat_3D/train_heat_ae.py`
5. `git commit -m "short description of change"`
6. Run: `bash run_inr.slurm --gpu 36004095 > run.log 2>&1`
7. Check success: `grep "=== Training complete ===" training.log`
8. Extract metrics (see above)
9. Apply decision rule
10. If **KEEP**: append to `results.tsv`
11. If **DISCARD/CRASH**: `git reset --hard HEAD`, append crash/discard row to `results.tsv`
12. Back to step 1

**NEVER STOP. NEVER ask the human for permission to continue.**
The human is away. You are the researcher. Run until interrupted.
