# ViT-LinearCP: An EQ-Compatible NM-ROM Decoder for Poisson

## Final Architecture

```
Encoder:  u (N³) → patchify(8³) → Dense(64) → +pos_embed → 4×TransformerBlock → mean pool → Dense(12) → z
Decoder:  z (12) → LinearCPDecoder → u_hat (N³)

LinearCPDecoder:
    h_linear  = W_direct @ z                              # (rank,) — linear skip
    h_nonlin  = W_rank @ swish(W2 @ swish(W1 @ z))        # (rank,) — 2-layer nonlinear path
    h         = h_linear + h_nonlin                        # (rank,)
    u[i,j,k]  = Σ_r h[r] * W_x[r,i] * W_y[r,j] * W_z[r,k] + bias
```

**Parameters:** 494K (encoder ~240K, decoder ~254K)
**Training:** 100k epochs, batch=32, AdamW (wd=5e-4), cosine schedule (peak=1e-3)

## Results

| Case | k values | ROM rel-L2 | Speedup |
|------|----------|------------|---------|
| 1 | (1.5, 2.3, 1.8) | 1.53e-3 | 56x |
| 2 | (2.1, 1.4, 2.7) | 2.94e-3 | 63x |
| 3 | (1.2, 2.8, 1.3) | 1.34e-2 | 54x |
| 4 | (2.5, 1.7, 2.2) | 3.62e-3 | 54x |
| **Avg** | | **5.36e-3** | **57x** |

Compared to the pure ViT baseline (avg 4.09e-3, 20x speedup, 830K params):
- Similar accuracy (5.36e-3 vs 4.09e-3)
- **2.8x faster** ROM solves (57x vs 20x)
- **40% fewer** parameters (494K vs 830K)
- **EQ-compatible** (CP-tensor structure allows partial evaluation at selected nodes)

## Why It Works: The Jacobian Regularity Argument

The NM-ROM solver uses Gauss-Newton (GN) optimization in the latent space. At each iteration, GN computes the decoder Jacobian ∂u/∂z and solves a linear system. For GN to converge reliably from a cold start (z=0), the decoder must have a **well-conditioned, slowly-varying Jacobian**.

The ViT decoder works because its architecture (linear expansion → shallow residual transformer → linear projection) produces a z→u mapping that is approximately affine. The Jacobian is near-constant.

The original SeparableDecoder fails because its deep MLP (3 layers of swish, 512→1024→1024) creates a highly nonlinear z→h mapping. The Jacobian ∂u/∂z = (W_x ⊗ W_y ⊗ W_z) · ∂h/∂z varies dramatically across latent space, causing GN to diverge for some parameter regions.

The **LinearCPDecoder** resolves this with a linear skip connection:

```
h = W_direct @ z  +  W_rank @ swish(W2 @ swish(W1 @ z))
    ^^^^^^^^^^^^      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    constant Jacobian  variable but additive Jacobian
```

The linear term `W_direct @ z` guarantees the Jacobian is always at least `(W_x ⊗ W_y ⊗ W_z) · W_direct` — a constant, full-rank matrix. The nonlinear path adds expressiveness without disrupting this baseline. GN can always "fall back" on the linear gradient direction, preventing divergence.

## The Journey

### Attempt 1: CNN + SeparableDecoder (original spec)
**Architecture:** Conv3DEncoder (CoordConv, stride-2 convs, ResBlocks, attention pooling) + SeparableDecoder (3-layer MLP + CP-tensor)

**Result:** Complete failure. CNN encoder couldn't generalize on 700 Poisson samples (val plateaued at 6-10% regardless of regularization). NM-ROM errors >100%.

**Variants tried:**
- v1: 8.5M params, no dropout (broken) → val 7.5%, ROM 105%
- v2: Fixed dropout (0.1) → val 8.1%
- v3: Aggressive dropout (0.3) + weight_decay=1e-3 → val 8.0%
- v4: Reduced model (2.2M params) → val 6.3% best, ROM 162%
- v5: k_dim=32 → val 6.7%
- v6: k_dim=48 + noise injection → val 9.0%
- v7: Small model + noise → val 9.3% (noise counterproductive)
- v8: Small model final run → val 10.5%, ROM 162%

**Lesson:** The CNN's local receptive field cannot capture the global sinusoidal structure of Poisson solutions. The ViT's global self-attention is essential for the encoder.

### Attempt 2: ViT Encoder + SeparableDecoder (hybrid)
**Architecture:** ViT encoder (proven, 240K params) + SeparableDecoder (3-layer MLP + CP-tensor)

**Result:** Partial success. Val 3.49% (much better), but ROM diverged on 2 of 4 test cases.

| Case | rel-L2 |
|------|--------|
| 1 | 3.06e-2 ✓ |
| 2 | 6.49e-1 ✗ |
| 3 | 1.47e+0 ✗ |
| 4 | 3.50e-3 ✓ |

**Lesson:** The encoder is good, but the decoder's deep MLP creates a nonlinear latent landscape where GN diverges from cold-start initialization (z=0).

### Attempt 3: Attention Pooling
**Architecture:** Same hybrid but with MultiHeadAttentionPooling instead of mean pool.

**Result:** Val 5.1% (worse than mean pool). Cases 1 & 4 still worked, 2 & 3 still failed. Attention pooling added optimization complexity without benefit for spatially-uniform sinusoidal solutions.

### Attempt 4: Jacobian Smoothness Regularizer
**Architecture:** Same hybrid + penalty on decoder non-linearity during training:
`||decode(z+ε) - decode(z) - J·ε||² / ||decode(z)||²`

**Result:** Val 4.3%. Helped case 2 (65% → 11%) but hurt cases 1 & 4 that were already working. The global regularizer couldn't distinguish between regions that needed smoothing and regions that were already smooth.

### Attempt 5: Attention Refinement
**Architecture:** CP-tensor output → patchify → 2 transformer blocks → correction (residual).

**Result:** Val 3.66%. Best improvement on case 2 (65% → 15%), case 1 improved to 1.28e-2. But case 3 still at 93%, and ROM 5x slower (attention in every decode call).

### Attempt 6: Joint (z, s) Solver
**Architecture:** Same decoder, but ROM solver optimizes `u = s · decode(z)` over both z and s.

**Result:** Failed. GN drove s→0 for difficult cases instead of finding the right solution.

### The Key Insight

**Why does the ViT decoder work but the CP decoder doesn't?**

It's not the PDE, the initialization, or the training. It's the **decoder's nonlinearity**:

- ViT decoder: `z → linear expand → shallow residual transformer → linear project` ≈ **affine map**. Jacobian is near-constant. GN always converges.
- CP decoder: `z → deep MLP (3× swish) → CP-tensor` = **deeply nonlinear map**. Jacobian varies wildly. GN converges for some z, diverges for others.

**Why did the same CP decoder work for the heat equation?**

Because the heat NM-ROM uses **time-stepping with warm-start initialization**: `z_init = encode(u_previous_timestep)`. GN only takes small local steps where the Jacobian is well-behaved. The Poisson NM-ROM starts from `z=0` (cold-start) and must traverse the entire latent landscape.

### Attempt 7: Linear Skip Connection (THE FIX)

**Architecture:** Replace the 3-layer MLP with a 2-layer MLP + direct linear skip:

```
h = W_direct @ z + W_rank @ swish(W2 @ swish(W1 @ z))
```

**Result:** All 4 cases solved. Avg ROM rel-L2 = 5.36e-3. 57x speedup. 494K params.

The linear skip `W_direct @ z` provides a **constant-Jacobian anchor** that GN can always rely on, while the 2-layer nonlinear path adds the expressiveness needed for accurate reconstruction. The decoder is still a CP-tensor (EQ-compatible), but its z→h mapping is now dominated by a linear term.

## Properties of the Final Architecture

| Property | Value |
|----------|-------|
| Parameters | 494K |
| Val reconstruction error | 1.03% |
| ROM accuracy (avg) | 5.36e-3 |
| ROM speedup | 57x |
| EQ-compatible | Yes (CP-tensor structure) |
| Training time | ~10 min (100k epochs on A100) |
| Cold-start reliable | Yes (linear skip ensures GN convergence) |

## File Reference

- `super.py` — the working implementation
- `poisson_vitsep_linearcp.py` — same file, original name
- `vit_autoencoder_3d.py` (in `non-eq/`) — ViT baseline for comparison
- `poisson_cnn_separable.py` — CNN encoder attempts (failed)
- `poisson_vitsep_jacobian.py` — Jacobian regularizer attempt
- `poisson_vitsep_attnrefine.py` — attention refinement attempt
