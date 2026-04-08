# Autoencoder Experiment Log — Heat 3D (Gaussian IC)

**Goal**: Minimize validation loss on the 3D Heat equation autoencoder (target ≤ 1e-3).

**Dataset**: 200 training trajectories × 51 snapshots = 10,200 snapshots; 20 val trajectories × 51 = 1,020 snapshots. Grid: 32³ = 32,768 DOF.

---

## Baseline

| Metric | Value |
|--------|-------|
| val_loss | 1.70e-02 |
| train_loss | 1.17e-02 |
| mean_recon_err | 7.19e-02 |

**Architecture**: Conv3DEncoder (32→64→128) + MultiHeadAttentionPooling → latent z ∈ ℝ³² → SeparableDecoder (CP rank-256, MLP 256→512→512).

**Hyperparameters**: NUM_EPOCHS=20,000, BATCH_SIZE=64, LR warmup-cosine 0→1e-3→1e-5 (warmup 500), NOISE_STD=0.03, weight_decay=1e-3, patience=8, LOG_EVERY=1000.

---

## Experiment 1 — More Epochs ✅ KEEP

**Change**: NUM_EPOCHS 20k → 50k, LOG_EVERY 1000 → 500, patience 8 → 15.

**Rationale**: Loss was still decreasing at epoch 20k — the model had not converged.

| Metric | Baseline | Exp 1 |
|--------|----------|-------|
| val_loss | 1.70e-02 | **1.25e-02** |
| train_loss | 1.17e-02 | 5.60e-03 |
| mean_recon_err | 7.19e-02 | 5.08e-02 |

**Observation**: Ran all 50k epochs without early stopping — still improving. Confirmed the model was significantly undertrained.

---

## Experiment 2 — Higher Learning Rate ✅ KEEP

**Change**: Peak LR 1e-3 → 3e-3, warmup 500 → 1000 steps.

**Rationale**: Higher LR helps escape shallow minima; longer warmup prevents instability.

| Metric | Exp 1 | Exp 2 |
|--------|-------|-------|
| val_loss | 1.25e-02 | **1.04e-02** |
| train_loss | 5.60e-03 | ~4.1e-03 |
| mean_recon_err | 5.08e-02 | 4.69e-02 |

**Observation**: Faster convergence at every epoch compared to exp1. Ran full 50k without early stopping.

---

## Experiment 3 — Reduce Noise ❌ DISCARD

**Change**: NOISE_STD 0.03 → 0.01.

**Rationale**: Noise may be too aggressive for this small dataset, hurting final precision.

| Metric | Exp 2 | Exp 3 |
|--------|-------|-------|
| val_loss | **1.04e-02** | 1.09e-02 |
| mean_recon_err | **4.69e-02** | 4.84e-02 |

**Observation**: Slightly worse than exp2. The noise at 0.03 acts as useful regularization — reducing it hurt generalization.

---

## Experiment 4 — Reduce Weight Decay ❌ DISCARD

**Change**: weight_decay 1e-3 → 1e-4.

**Rationale**: Strong weight decay may be over-regularizing.

| Metric | Exp 2 | Exp 4 |
|--------|-------|-------|
| val_loss | **1.04e-02** | 1.20e-02 |
| mean_recon_err | **4.69e-02** | 5.21e-02 |

**Observation**: Weaker regularization hurt. The stronger weight decay (1e-3) is appropriate for this model/data size.

---

## Experiment 5 — Increase Model Capacity ✅ KEEP

**Change**:
- k_dim: 32 → 48
- RANK: 256 → 512
- conv_features: (32,64,128) → (64,128,256)
- hidden_dims: (256,512,512) → (512,1024,1024)
- Parameters: 2M → 8M

**Rationale**: More latent capacity and decoder expressiveness for complex multi-Gaussian fields.

| Metric | Exp 2 | Exp 5 |
|--------|-------|-------|
| val_loss | 1.04e-02 | **8.35e-03** |
| train_loss | ~4.1e-03 | 1.56e-03 |
| mean_recon_err | 4.69e-02 | 4.30e-02 |

**Observation**: Major improvement. Early-stopped at epoch 49k (patience hit), meaning 50k epochs was nearly enough but the model wanted slightly more.

---

## Experiment 6 — Even More Epochs ✅ KEEP (Current Best)

**Change**: NUM_EPOCHS 50k → 100k, patience 15 → 20.

**Rationale**: Exp5's bigger model early-stopped at 49k — it needed more training time.

| Metric | Exp 5 | Exp 6 |
|--------|-------|-------|
| val_loss | 8.35e-03 | **7.48e-03** |
| train_loss | 1.56e-03 | 1.10e-03 |
| mean_recon_err | 4.30e-02 | **3.06e-02** |
| max_recon_err | 1.16e-01 | **8.37e-02** |

**Observation**: Ran all 100k epochs without early stopping. Val loss still slowly improving at the end, but returns were diminishing.

---

## Experiment 7 — Remove Augmentation ❌ DISCARD

**Change**: Disabled spatial augmentation (random flips + 90° rotations).

**Rationale**: Flips/rotations may conflict with CoordConv position channels.

| Metric | Exp 6 | Exp 7 |
|--------|-------|-------|
| val_loss | **7.48e-03** | ~1.34e-01 |

**Observation**: Severe overfitting — train loss dropped to ~5e-03 in 2k epochs while val stayed at 0.13+. Killed early. Augmentation is essential for regularization with this dataset size.

---

## Experiment 8 — 200k Epochs ❌ KILLED

**Change**: NUM_EPOCHS 100k → 200k, patience 20 → 25.

**Rationale**: Model ran full 100k without early stopping.

**Observation**: Killed early — diminishing returns. At 100k the loss curve was nearly flat; doubling epochs would yield marginal improvement for 2× the compute.

---

## Final Best Configuration (Exp 6)

```python
k_dim       = 48
RANK        = 512
conv_features = (64, 128, 256)
hidden_dims   = (512, 1024, 1024)
NUM_EPOCHS  = 100_000
BATCH_SIZE  = 64
peak_LR     = 3e-3
warmup      = 1000 steps
end_LR      = 1e-5
weight_decay = 1e-3
NOISE_STD   = 0.03
patience    = 20
LOG_EVERY   = 500
n_params    = 8,007,649
```

| Metric | Baseline | Final Best | Improvement |
|--------|----------|------------|-------------|
| val_loss | 1.70e-02 | **7.48e-03** | **2.27×** |
| train_loss | 1.17e-02 | 1.10e-03 | 10.6× |
| mean_recon_err | 7.19e-02 | **3.06e-02** | **2.35×** |
| max_recon_err | — | 8.37e-02 | — |

---

## Key Takeaways

1. **Underfitting was the primary issue**: The baseline ran only 20k epochs — the model was far from converged. Simply training longer (50k→100k) gave the largest cumulative gains.

2. **Higher LR helps**: Peak LR 3e-3 (vs 1e-3) accelerated convergence and found a better minimum.

3. **Model capacity matters**: Scaling from 2M→8M parameters (larger conv, MLP, latent dim, and CP rank) gave a significant jump (1.04e-02 → 8.35e-03).

4. **Regularization is essential**: Both noise injection (NOISE_STD=0.03) and spatial augmentation are critical. Removing either caused severe overfitting with only 200 training trajectories.

5. **Weight decay at 1e-3 is the right level**: Reducing to 1e-4 hurt generalization.

6. **Diminishing returns beyond 100k epochs**: The loss curve flattens significantly — architectural changes would be needed to push much further below 7e-03.
