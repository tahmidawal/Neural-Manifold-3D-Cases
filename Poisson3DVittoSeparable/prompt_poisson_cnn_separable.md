# Prompt: 3D Poisson NM-ROM with CNN + Attention Pooling + Separable Decoder

## Goal

Create a **single-file** NM-ROM solver for the **3D Poisson equation** using the **CNN + Multi-Head Attention Pooling encoder + Separable (CP-tensor) decoder** architecture — the same autoencoder architecture currently used for the heat equation in `Poisson3DVittoSeparable/heatcase/`, but adapted to the steady-state Poisson problem.

This replaces the existing ViT-based autoencoder in `Poisson3DVittoSeparable/vit_autoencoder_3d.py` with a faster, more parameter-efficient architecture.

---

## Context & Reference Files

All files live under `/cluster/tufts/paralab/tawal01/NMROM-Apr8/Poisson3DVittoSeparable/`.

| File | Role |
|---|---|
| `vit_autoencoder_3d.py` | **Current** Poisson NM-ROM using ViT encoder + ViT decoder. This is the file whose *physics & NM-ROM logic* you should replicate, but with the new autoencoder. |
| `heatcase/train_heat_ae.py` | **Reference** for the CNN+AttentionPooling+SeparableDecoder autoencoder architecture. Copy the model definitions from here. |
| `heatcase/nm_rom_heat_v2.py` | **Reference** for how the separable decoder is exploited in the hyper-reduced NM-ROM solver (EQ phase, V_eq precomputation, LM-GN with explicit CP structure). The Poisson case is simpler (no time-stepping, no amplitude scale `s`). |

---

## Architecture to Use (from `heatcase/train_heat_ae.py`)

### Encoder: `Conv3DEncoder`
- Input: `(N, N, N, 4)` — 1 channel for the solution field + 3 channels for CoordConv grid `(x_norm, y_norm, z_norm)` each in `[-1, 1]`.
- 3 stages of: `Conv3D(3×3×3, stride=2)` → `GroupNorm(8)` → `LeakyReLU(0.2)` → `ResBlock3D` → `Dropout`
  - Feature channels: `(64, 128, 256)` (use these, matching the heat case)
  - After 3 stride-2 convolutions on a 32³ grid: spatial dims become 4×4×4
- `MultiHeadAttentionPooling(latent_dim, n_heads=4)`:
  - Flattens spatial dims to tokens `(T, C)`
  - Projects tokens to `(T, latent_dim)` via Dense
  - 4 learnable query vectors `(4, latent_dim)` attend over tokens via softmax
  - Concatenated heads `(4 * latent_dim,)` → Dense → `(latent_dim,)` output
- Output: `z` of shape `(latent_dim,)` — the latent code

### Decoder: `SeparableDecoder` (CP-tensor / separable structure)
- Input: `z` of shape `(latent_dim,)`
- MLP body: `z → Dense(512) → swish → Dense(1024) → swish → Dense(1024) → swish → h`, then a **skip connection** adds `z_proj(z)` to `h`, and `to_rank(h + z_proj(z)) → (rank,)` coefficients
  - Hidden dims: `(512, 1024, 1024)` — matching heat case
- Separable reconstruction: three learnable 1D weight matrices `W_x, W_y, W_z` each of shape `(rank, N)`, plus a scalar bias
  - `u_3d[i,j,k] = sum_r h[r] * W_x[r,i] * W_y[r,j] * W_z[r,k] + bias`
  - In einsum: `u_3d = einsum('r,ri,rj,rk->ijk', h, W_x, W_y, W_z) + bias`
  - Flatten to `(N³,)`
- Output: `u_hat` of shape `(N³,)` — the reconstructed solution field

### Full Autoencoder: `ScalableAutoencoder`
**Important difference from the heat case**: The Poisson problem does **NOT** need amplitude normalisation (`normalise` / scale tracking). The Poisson solutions don't have the exponential decay issue that heat solutions have. The encoder-decoder should work directly on the raw solution fields:
- `encode(u_flat)` → `z` (no scale)
- `decode(z)` → `u_hat` (no scale multiplication)
- `__call__(u_flat)` → `decode(encode(u_flat))`

However, you **should still use CoordConv input** (concatenate the normalised coordinate grid as extra channels) since it helps the CNN understand spatial structure.

### Hyperparameters
- `latent_dim (k_dim) = 12` — same as the current ViT version
- `rank = 1024`
- `grid_size = N = 32`
- `conv_features = (64, 128, 256)`
- `hidden_dims = (512, 1024, 1024)`
- `n_heads = 4` for attention pooling

---

## Physics: 3D Poisson Equation (from `vit_autoencoder_3d.py`)

This is a **steady-state** (elliptic) problem, NOT time-dependent like heat.

### Domain & Discretisation
- Unit cube `[0,1]³`, uniform grid `N=32` per side, `dx = 1/(N-1)`
- Dirichlet BCs: `u = 0` on all 6 faces

### Parametric Source Term
- `F(x,y,z; k1,k2,k3) = 10 * sin(k1·π·x) * sin(k2·π·y) * sin(k3·π·z)`
- Parameters `(k1, k2, k3)` sampled continuously from `[1.0, 3.0]³`
- Zero on boundary faces

### Analytical Solution (for validation)
- `u_exact = 10 / ((k1² + k2² + k3²)·π²) * sin(k1·π·x) * sin(k2·π·y) * sin(k3·π·z)`

### FEM Operator (matrix-free)
- 7-point finite-difference Laplacian `K_op_3d` with Dirichlet BCs enforced by identity rows
- Full-order solve: CG on `K_op_3d(u) = F`

### Boundary Mask
- `mask[i] = 0` on boundary nodes, `1` on interior
- `u_g = 0` (zero Dirichlet)
- Constrained decode: `u = mask * decode(z) + u_g`

---

## Training Data Generation (from `vit_autoencoder_3d.py`)

- `N_train = 700`, `N_val = 140`
- Sample `(k1, k2, k3) ~ Uniform[1.0, 3.0]³` using `np.random.RandomState(42)`
- Solve each with CG (`full_order_fem_solver`) to get snapshots
- Cache to `dataset.npz` (check if exists, load if shapes match). **Note:** the existing `vit_autoencoder_3d.py` already generates this file in the same directory with identical physics — intentionally reuse it if it exists.
- `U_train: (700, 32768)`, `U_val: (140, 32768)`

---

## Training Loop

### Loss
- **Relative L2** loss: `mean over batch of ||u_true - u_pred|| / ||u_true||`
- No amplitude normalisation needed (unlike heat case)
- No noise injection needed (Poisson solutions are smooth, no augmentation symmetry to exploit)

### Optimiser & Schedule
- `optax.adamw` with `weight_decay=5e-4`
- `warmup_cosine_decay_schedule`: `init=0, peak=1e-3, warmup=500 steps, decay_steps=NUM_EPOCHS, end=1e-6`
- `BATCH_SIZE = 32`
- `NUM_EPOCHS = 500_000`
- `LOG_EVERY = 2_000`

### Checkpoint
- Hash model config to create a fingerprint-based checkpoint filename
- Support `--use-checkpoint` and `--skip-checkpoint` CLI flags
- Save/load with pickle

---

## NM-ROM Solver (from `vit_autoencoder_3d.py`, adapted)

The NM-ROM solver for Poisson is **simpler** than for heat because:
1. It's a single solve (no time-stepping)
2. No amplitude scale `s` to track
3. Standard Gauss-Newton in latent space

### Solver: `make_rom_solver`

Given trained `(model, params)`, the NM-ROM solves the Poisson equation in the `k_dim`-dimensional latent space:

```python
def make_rom_solver(model, params, K_operator, mask_vec, u_g_vec, max_iters=10, tol=1e-6):
    def constrained_decode(z):
        u_hat = model.apply({'params': params}, z, method=model.decode)
        return mask_vec * u_hat + u_g_vec

    @jax.jit
    def rom_solve(z_init, F_vec):
        def body_fn(state):
            z, _, i = state
            u_pred, vjp_fn = jax.vjp(constrained_decode, z)
            R = K_operator(u_pred) - F_vec          # residual
            r_red = vjp_fn(R)[0]                     # reduced residual (k,)

            def gn_op(dz):                           # J^T K J action
                _, J_dz = jax.jvp(constrained_decode, (z,), (dz,))
                K_J_dz = K_operator(J_dz)
                return vjp_fn(K_J_dz)[0]

            delta_z, _ = jax_linalg.cg(gn_op, -r_red, tol=1e-3)
            z_new = z + delta_z
            res_norm = jnp.linalg.norm(r_red)
            return z_new, res_norm, i + 1

        def cond_fn(state):
            _, res_norm, i = state
            return (res_norm > tol) & (i < max_iters)

        # Initial residual
        u0 = constrained_decode(z_init)
        R0 = K_operator(u0) - F_vec
        _, vjp0 = jax.vjp(constrained_decode, z_init)
        r_red0 = vjp0(R0)[0]
        res0 = jnp.linalg.norm(r_red0)

        z_final, _, _ = jax.lax.while_loop(cond_fn, body_fn, (z_init, res0, 0))
        return z_final, constrained_decode(z_final)

    return rom_solve
```

This is **identical** to `vit_autoencoder_3d.py` lines 267-306. The only change is the underlying autoencoder model — the NM-ROM solver is model-agnostic (it only calls `encode` and `decode` through `model.apply`).

---

## Benchmark (from `vit_autoencoder_3d.py`)

### Test Cases
```python
TEST_CASES = [
    (1.5, 2.3, 1.8),
    (2.1, 1.4, 2.7),
    (1.2, 2.8, 1.3),
    (2.5, 1.7, 2.2),
]
```

### For each test case:
1. Compute `F_test = get_F_3d(k1, k2, k3)`
2. Solve FOM: `jax_linalg.cg(K_op_3d, F_test)` — time it
3. Solve ROM: `rom_solve(jnp.zeros(k_dim), F_test)` — time it (zero init, no cheating)
4. Compute relative L2 error vs FOM
5. Print: FOM time, ROM time, speedup, rel-L2 error
6. Print averages

### Warmup
- Run one FOM + ROM solve before timing to JIT-compile

### Plot
- Midplane (z=mid) slice comparison: FOM vs ROM vs |Error| for the last test case
- Save to `plots/cnn_sep_results.png`

---

## Output File Structure

Create a **single file**: `Poisson3DVittoSeparable/poisson_cnn_separable.py`

The file should be structured as:
1. **Imports & logging** (TeeLogger to `cnn_sep_training.log`)
2. **Domain setup** (grid, `K_op_3d`, `get_F_3d`, `get_analytical_3d`, mask)
3. **CoordConv grid** (`COORD_GRID` and `make_coordconv_input`)
4. **Model definitions** (copy `ResBlock3D`, `MultiHeadAttentionPooling`, `Conv3DEncoder`, `SeparableDecoder` from heat case, then define `ScalableAutoencoder` **without** amplitude normalisation)
5. **Training data** generation (CG solves, cache to `dataset.npz`)
6. **Model init** & parameter count
7. **Training loop** (with checkpoint support)
8. **NM-ROM solver** (`make_rom_solver` — identical to ViT version)
9. **Benchmark** on 4 unseen test cases
10. **Plots**

---

## Key Differences from the Heat Case to Watch Out For

| Aspect | Heat (`heatcase/`) | Poisson (what you're building) |
|---|---|---|
| PDE type | Time-dependent (parabolic) | Steady-state (elliptic) |
| Operator | Backward Euler: `u + dt*κ*K(u)` | Just Laplacian: `K(u) = F` |
| Parameters | `κ` (diffusivity) + Gaussian IC params | `(k1, k2, k3)` frequency triple |
| Training data | Trajectories (multiple time steps per param) | Single snapshot per param set |
| Amplitude normalisation | YES — `normalise(u)` + explicit scale `s` | NO — solutions are well-scaled |
| NM-ROM solver | LM-GN with joint `(z, s)`, EQ hyper-reduction, time-stepping loop | Simple Gauss-Newton in `z` only, single solve, no EQ needed |
| Augmentation | Spatial flips/rotations (Gaussian symmetry) + noise | Not needed (sinusoidal data, no spatial symmetry to exploit) |
| Loss | Relative L2 on normalised fields | Relative L2 on raw fields |

---

## Framework & Dependencies

- **JAX** + **Flax (linen)** + **optax** — all already installed
- Use `jax.scipy.sparse.linalg.cg` for CG solves
- `matplotlib` for plotting (with `Agg` backend)
- Standard libs: `numpy`, `time`, `sys`, `hashlib`, `pickle`, `pathlib`
- **No PyTorch, no TensorFlow** — pure JAX/Flax

---

## Summary of What to Do

1. Take the **physics, data generation, NM-ROM solver, and benchmarking** from `vit_autoencoder_3d.py`
2. Replace the **ViT3DAutoencoder** with the **CNN + AttentionPooling + SeparableDecoder** architecture from `heatcase/train_heat_ae.py`
3. Remove amplitude normalisation (not needed for Poisson)
4. Add the CoordConv input preprocessing
5. Keep everything else (training loop structure, checkpoint logic, ROM solver, test cases, plotting) the same
6. Output: a single self-contained file `poisson_cnn_separable.py`
