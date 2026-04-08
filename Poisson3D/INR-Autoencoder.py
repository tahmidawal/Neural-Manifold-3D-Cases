"""
train_autoencoder.py  (fixed version)
-------------------------------------
ScalableAutoencoder for 3D Poisson — pure sin basis functions.

Fixes over original:
  1. Training data: sin(k1πx)sin(k2πy)sin(k3πz) — already in [-1,1], no normalization needed
  2. GroupNorm instead of BatchNorm (BatchNorm + vmap = broken)
  3. ResBlocks in encoder for better gradient flow
  4. CoordConv input: concatenate (x,y,z) coordinates to the field
  5. Multi-head attention pooling
  6. Decoder skip connection (z_proj)
  7. Dropout in encoder
  8. Relative L2 loss (not raw MSE)
  9. AdamW with weight decay
  10. Noise injection on input
  11. Data augmentation: flips + 90° rotations (exact symmetries of sin products)
  12. Early stopping on validation loss
  13. Mini-batch training
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
import numpy as np
import matplotlib.pyplot as plt
import pickle
import time
import sys
from pathlib import Path
from typing import Sequence

# ─────────────────────────────────────────
# 0. Paths & Logging
# ─────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent.resolve()
OUT = SCRIPT_DIR / 'plots'
OUT.mkdir(parents=True, exist_ok=True)

LOG_FILE = SCRIPT_DIR / 'training.log'
class TeeLogger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w')
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    def flush(self):
        self.terminal.flush()
        self.log.flush()
sys.stdout = TeeLogger(LOG_FILE)

# ─────────────────────────────────────────
# 1. Grid
# ─────────────────────────────────────────
N         = 32
num_nodes = N ** 3
L         = 1.0
dx        = L / (N - 1)

x_sp = jnp.linspace(0, L, N)
y_sp = jnp.linspace(0, L, N)
z_sp = jnp.linspace(0, L, N)
X, Y, Z = jnp.meshgrid(x_sp, y_sp, z_sp, indexing='ij')

# CoordConv grid: normalized to [-1, 1]
COORD_GRID = jnp.stack([
    2.0 * X / L - 1.0,
    2.0 * Y / L - 1.0,
    2.0 * Z / L - 1.0,
], axis=-1)  # (N, N, N, 3)

def get_sin_basis(k1, k2, k3):
    """Pure sin product: sin(k1*pi*x) * sin(k2*pi*y) * sin(k3*pi*z).
    Already in [-1, 1] for any integer k."""
    return (jnp.sin(k1 * jnp.pi * X)
          * jnp.sin(k2 * jnp.pi * Y)
          * jnp.sin(k3 * jnp.pi * Z)).flatten()

# Boundary mask
mask_3d = jnp.ones((N, N, N))
mask_3d = mask_3d.at[0,:,:].set(0.).at[-1,:,:].set(0.)
mask_3d = mask_3d.at[:,0,:].set(0.).at[:,-1,:].set(0.)
mask_3d = mask_3d.at[:,:,0].set(0.).at[:,:,-1].set(0.)
mask = mask_3d.flatten()

print(f"Grid: {N}³ = {num_nodes:,} nodes")

# ─────────────────────────────────────────
# 2. Model Definition
# ─────────────────────────────────────────
AMP_EPS = 1e-6

def normalise(u_flat):
    """Per-sample normalization to [-1, 1]."""
    scale = jnp.max(jnp.abs(u_flat)) + AMP_EPS
    return u_flat / scale, scale

def make_coordconv_input(u_flat):
    """Concatenate field with coordinate grid → (N, N, N, 4)."""
    u_3d = u_flat.reshape(N, N, N)
    return jnp.concatenate([u_3d[..., None], COORD_GRID], axis=-1)


class ResBlock3D(nn.Module):
    out_feats:  int
    num_groups: int = 8
    @nn.compact
    def __call__(self, x, training: bool = False):
        h = nn.GroupNorm(num_groups=self.num_groups)(x)
        h = nn.leaky_relu(h, negative_slope=0.2)
        h = nn.Conv(self.out_feats, (3,3,3), strides=(1,1,1), padding='SAME')(h)
        h = nn.GroupNorm(num_groups=self.num_groups)(h)
        h = nn.leaky_relu(h, negative_slope=0.2)
        h = nn.Conv(self.out_feats, (3,3,3), strides=(1,1,1), padding='SAME')(h)
        if x.shape[-1] != self.out_feats:
            x = nn.Conv(self.out_feats, (1,1,1))(x)
        return x + h


class MultiHeadAttentionPooling(nn.Module):
    latent_dim: int
    n_heads:    int = 4

    @nn.compact
    def __call__(self, feat_map):
        C      = feat_map.shape[-1]
        tokens = feat_map.reshape(-1, C)                    # (T, C)
        tokens = nn.Dense(self.latent_dim)(tokens)          # (T, D)
        queries = self.param('queries',
                             nn.initializers.normal(0.02),
                             (self.n_heads, self.latent_dim))
        scale   = jnp.sqrt(jnp.float32(self.latent_dim))
        scores  = jnp.einsum('hd,td->ht', queries, tokens) / scale
        weights = jax.nn.softmax(scores, axis=-1)
        heads   = jnp.einsum('ht,td->hd', weights, tokens)
        return nn.Dense(self.latent_dim)(heads.flatten())


class Conv3DEncoder(nn.Module):
    latent_dim:   int
    features:     Sequence[int] = (32, 64, 128)
    pool_size:    int = 4
    dropout_rate: float = 0.1
    num_groups:   int = 8
    n_heads:      int = 4

    @nn.compact
    def __call__(self, x, training: bool = False):
        h = x  # (N, N, N, 4) — CoordConv input
        for feat in self.features:
            h = nn.Conv(feat, (3,3,3), strides=(2,2,2), padding='SAME')(h)
            h = nn.GroupNorm(num_groups=self.num_groups)(h)
            h = nn.leaky_relu(h, negative_slope=0.2)
            h = ResBlock3D(feat, num_groups=self.num_groups)(h, training)
            h = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(h)
        H, W, D, C = h.shape
        if H != self.pool_size:
            h = jax.image.resize(h,
                                 (self.pool_size, self.pool_size,
                                  self.pool_size, C),
                                 method='linear')
        return MultiHeadAttentionPooling(self.latent_dim, n_heads=self.n_heads)(h)


class SeparableDecoder(nn.Module):
    latent_dim:  int
    rank:        int = 256
    grid_size:   int = 32
    hidden_dims: Sequence[int] = (256, 512)

    def setup(self):
        self.hidden_layers = [nn.Dense(d) for d in self.hidden_dims]
        self.to_rank       = nn.Dense(self.rank)
        self.z_proj        = nn.Dense(self.hidden_dims[-1])  # skip connection
        init = nn.initializers.normal(0.01)
        Ng   = self.grid_size
        self.W_x  = self.param('W_x',  init, (self.rank, Ng))
        self.W_y  = self.param('W_y',  init, (self.rank, Ng))
        self.W_z  = self.param('W_z',  init, (self.rank, Ng))
        self.bias = self.param('bias', nn.initializers.zeros, ())

    def _mlp_body(self, z):
        h = z
        for layer in self.hidden_layers:
            h = nn.swish(layer(h))
        return self.to_rank(h + self.z_proj(z))  # skip connection from z

    def __call__(self, z):
        h    = self._mlp_body(z)
        u_3d = jnp.einsum('r,ri,rj,rk->ijk', h, self.W_x, self.W_y, self.W_z)
        return u_3d.flatten() + self.bias

    def decode_at_flat_indices(self, z, flat_indices):
        h  = self._mlp_body(z)
        Ng = self.grid_size
        ix = flat_indices // (Ng * Ng)
        iy = (flat_indices // Ng) % Ng
        iz = flat_indices % Ng
        factors = self.W_x[:, ix] * self.W_y[:, iy] * self.W_z[:, iz]
        return h @ factors + self.bias


class ScalableAutoencoder(nn.Module):
    latent_dim:    int
    rank:          int = 256
    grid_size:     int = 32
    conv_features: Sequence[int] = (32, 64, 128)
    hidden_dims:   Sequence[int] = (256, 512)

    def setup(self):
        self.encoder = Conv3DEncoder(latent_dim=self.latent_dim,
                                     features=self.conv_features)
        self.decoder = SeparableDecoder(latent_dim=self.latent_dim,
                                        rank=self.rank,
                                        grid_size=self.grid_size,
                                        hidden_dims=self.hidden_dims)

    def encode(self, u_flat, training=False):
        u_norm, scale = normalise(u_flat)
        z = self.encoder(make_coordconv_input(u_norm), training=training)
        return z, scale

    def decode(self, z, scale):
        return self.decoder(z) * scale

    def decode_normalised(self, z):
        return self.decoder(z)

    def __call__(self, u_flat, training=False):
        z, scale = self.encode(u_flat, training=training)
        return self.decode(z, scale)

# ─────────────────────────────────────────
# 3. Generate Training Data — Pure sin basis
# ─────────────────────────────────────────
print("\n── Generating Snapshots (pure sin basis) ───")

# All 125 integer k values in {1..5}³
all_ks = [(k1,k2,k3) for k1 in range(1,6) for k2 in range(1,6) for k3 in range(1,6)]

# Random 100/25 train/val split
_rng = np.random.RandomState(42)
_perm = _rng.permutation(len(all_ks))
train_ks = [all_ks[i] for i in _perm[:100]]
val_ks   = [all_ks[i] for i in _perm[100:]]

U_train = jnp.stack([get_sin_basis(*k) for k in train_ks])
U_val   = jnp.stack([get_sin_basis(*k) for k in val_ks])

print(f"  Training:   {U_train.shape}  ({len(train_ks)} snapshots)")
print(f"  Validation: {U_val.shape}  ({len(val_ks)} snapshots)")
print(f"  Amplitude range: [{float(U_train.min()):.3f}, {float(U_train.max()):.3f}]")

# ─────────────────────────────────────────
# 4. Standalone encoder/decoder modules (for train_step)
# ─────────────────────────────────────────
k_dim = 20
RANK  = 256

model = ScalableAutoencoder(
    latent_dim    = k_dim,
    rank          = RANK,
    grid_size     = N,
    conv_features = (32, 64, 128),
    hidden_dims   = (256, 512),
)

encoder_module = Conv3DEncoder(latent_dim=k_dim, features=(32, 64, 128), n_heads=4)
decoder_module = SeparableDecoder(latent_dim=k_dim, rank=RANK, grid_size=N,
                                   hidden_dims=(256, 512))

key       = jax.random.PRNGKey(0)
variables = model.init(
    {'params': key, 'dropout': jax.random.PRNGKey(1)},
    U_train[0], training=True
)
params   = variables['params']
n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
print(f"\n── Model: {n_params:,} parameters  (latent_dim={k_dim}, rank={RANK}) ──")

# ─────────────────────────────────────────
# 5. Loss & Augmentation
# ─────────────────────────────────────────
REL_EPS   = 1e-6
NOISE_STD = 0.02

def augment_3d(u_flat, key):
    """Random flips + 90° rotations — exact symmetries for sin products on [0,L]³."""
    u_3d = u_flat.reshape(N, N, N)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)

    # Random flips
    u_3d = jax.lax.cond(jax.random.uniform(k1) > 0.5,
                        lambda x: jnp.flip(x, axis=0), lambda x: x, u_3d)
    u_3d = jax.lax.cond(jax.random.uniform(k2) > 0.5,
                        lambda x: jnp.flip(x, axis=1), lambda x: x, u_3d)
    u_3d = jax.lax.cond(jax.random.uniform(k3) > 0.5,
                        lambda x: jnp.flip(x, axis=2), lambda x: x, u_3d)

    # Random 90° rotations
    def rot_xy_0(x): return x
    def rot_xy_1(x): return jnp.rot90(x, k=1, axes=(0, 1))
    def rot_xy_2(x): return jnp.rot90(x, k=2, axes=(0, 1))
    def rot_xy_3(x): return jnp.rot90(x, k=3, axes=(0, 1))
    def rot_xz_0(x): return x
    def rot_xz_1(x): return jnp.rot90(x, k=1, axes=(0, 2))
    def rot_xz_2(x): return jnp.rot90(x, k=2, axes=(0, 2))
    def rot_xz_3(x): return jnp.rot90(x, k=3, axes=(0, 2))
    def rot_yz_0(x): return x
    def rot_yz_1(x): return jnp.rot90(x, k=1, axes=(1, 2))
    def rot_yz_2(x): return jnp.rot90(x, k=2, axes=(1, 2))
    def rot_yz_3(x): return jnp.rot90(x, k=3, axes=(1, 2))

    u_3d = jax.lax.switch(jax.random.randint(k4, (), 0, 4),
                           [rot_xy_0, rot_xy_1, rot_xy_2, rot_xy_3], u_3d)
    u_3d = jax.lax.switch(jax.random.randint(k5, (), 0, 4),
                           [rot_xz_0, rot_xz_1, rot_xz_2, rot_xz_3], u_3d)
    u_3d = jax.lax.switch(jax.random.randint(k6, (), 0, 4),
                           [rot_yz_0, rot_yz_1, rot_yz_2, rot_yz_3], u_3d)
    return u_3d.flatten()

def per_sample_loss(u_true, u_pred):
    """Relative L2² loss per sample."""
    diff    = u_true - u_pred
    norm_sq = jnp.dot(u_true, u_true) + REL_EPS
    return jnp.dot(diff, diff) / norm_sq

# ─────────────────────────────────────────
# 6. Optimizer & Training
# ─────────────────────────────────────────
BATCH_SIZE = 64
NUM_EPOCHS = 50_000
LOG_EVERY  = 500

schedule = optax.warmup_cosine_decay_schedule(
    init_value=0., peak_value=2e-3,
    warmup_steps=1000, decay_steps=NUM_EPOCHS, end_value=1e-5
)
tx        = optax.adamw(learning_rate=schedule, weight_decay=1e-3)
opt_state = tx.init(params)
key       = jax.random.PRNGKey(2)


@jax.jit
def train_step(params, opt_state, batch, key):
    drop_key, noise_key, aug_key = jax.random.split(key, 3)

    def loss_fn(p):
        def forward_one(u, nkey):
            aug_k, noise_k = jax.random.split(nkey)

            # 1. Spatial augmentation
            u_aug = augment_3d(u, aug_k)

            # 2. Per-sample normalise
            u_norm, scale = normalise(u_aug)

            # 3. Noise injection on normalised field
            noise   = NOISE_STD * jax.random.normal(noise_k, u_norm.shape)
            u_noisy = u_norm + noise

            # 4. Encode noisy normalised field
            coord_in = make_coordconv_input(u_noisy)
            z = encoder_module.apply(
                {'params': p['encoder']}, coord_in, training=True,
                rngs={'dropout': drop_key}
            )

            # 5. Decode and restore scale — target is the augmented (clean) field
            u_pred = decoder_module.apply({'params': p['decoder']}, z) * scale
            return u_pred, u_aug

        sample_keys = jax.random.split(noise_key, batch.shape[0])
        preds, targets = jax.vmap(forward_one)(batch, sample_keys)
        losses = jax.vmap(per_sample_loss)(targets, preds)
        return jnp.mean(losses)

    loss, grads         = jax.value_and_grad(loss_fn)(params)
    updates, new_opt_st = tx.update(grads, opt_state, params)
    new_params          = optax.apply_updates(params, updates)
    return new_params, new_opt_st, loss


@jax.jit
def eval_step(params, batch):
    """Clean evaluation — no noise, no dropout, no augmentation."""
    preds  = jax.vmap(
        lambda u: model.apply({'params': params}, u, training=False)
    )(batch)
    losses = jax.vmap(per_sample_loss)(batch, preds)
    return jnp.mean(losses)


def relative_l2(u_pred, u_true):
    return float(jnp.linalg.norm(u_pred - u_true) / jnp.linalg.norm(u_true))

# ─────────────────────────────────────────
# 7. Training Loop
# ─────────────────────────────────────────
print(f"\n── Training ({NUM_EPOCHS} epochs, batch={BATCH_SIZE}) ──")
print(f"   Noise: std={NOISE_STD} on normalised input")
print(f"   Augmentation: flips + 90° rotations")
print(f"   Weight decay: 1e-3, LR: warmup-cosine 0→2e-3→1e-5")
print(f"   Val evaluated on {len(U_val)} snapshots every {LOG_EVERY} epochs")

n_train        = len(U_train)
train_losses   = []
val_losses     = []
best_val       = float('inf')
best_params    = params
patience       = 20
patience_count = 0
t0             = time.perf_counter()

for epoch in range(NUM_EPOCHS + 1):
    key, subkey = jax.random.split(key)
    idx = jax.random.choice(subkey, n_train, shape=(BATCH_SIZE,), replace=False)
    params, opt_state, loss = train_step(params, opt_state, U_train[idx], subkey)

    if epoch % LOG_EVERY == 0:
        v_loss = float(eval_step(params, U_val))
        train_losses.append((epoch, float(loss)))
        val_losses.append((epoch, v_loss))
        print(f"  Epoch {epoch:5d} | train {float(loss):.4e} | "
              f"val {v_loss:.4e} | {time.perf_counter()-t0:.0f}s")

        if v_loss < best_val:
            best_val       = v_loss
            best_params    = params
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"\n  Early stop at epoch {epoch}  (best val={best_val:.4e})")
                break

params = best_params
print(f"\n  Best val loss: {best_val:.4e}")
print(f"  Total training time: {time.perf_counter()-t0:.0f}s")

# ─────────────────────────────────────────
# 8. Reconstruction Quality
# ─────────────────────────────────────────
print("\n── Reconstruction Errors ─────────────────────────────")

def reconstruct(u):
    return model.apply({'params': params}, u, training=False)

# Training set
train_errs = []
for i in range(len(train_ks)):
    u_rec = reconstruct(U_train[i])
    train_errs.append(relative_l2(u_rec, U_train[i]))

# Validation set
val_errs = []
print(f"\n  {'Case':<14} {'Rel L2':>12}")
print("  " + "─" * 28)
for i, (k1,k2,k3) in enumerate(val_ks):
    u_rec = reconstruct(U_val[i])
    e = relative_l2(u_rec, U_val[i])
    val_errs.append(e)
    print(f"  ({k1},{k2},{k3}){'':<7} {e:>12.4e}")

print(f"\n  Mean train reconstruction: {np.mean(train_errs):.4e}")
print(f"  Mean val   reconstruction: {np.mean(val_errs):.4e}")

# ─────────────────────────────────────────
# 9. Loss Curves
# ─────────────────────────────────────────
ep_t, lo_t = zip(*train_losses)
ep_v, lo_v = zip(*val_losses)

fig, ax = plt.subplots(figsize=(9, 4))
ax.semilogy(ep_t, lo_t, label='Train', color='#1f77b4', lw=2)
ax.semilogy(ep_v, lo_v, label='Val',   color='#ff7f0e', lw=2, ls='--')
ax.set_xlabel('Epoch'); ax.set_ylabel('Relative L2 Loss (log)')
ax.set_title('Poisson AE — Training Curve')
ax.legend(); ax.grid(True, which='both', ls='--', alpha=0.4)
plt.tight_layout()
plt.savefig(OUT / 'loss_curve.png', dpi=150); plt.close()
print(f"  Saved: {OUT / 'loss_curve.png'}")

# ─────────────────────────────────────────
# 10. Midplane Slices
# ─────────────────────────────────────────
test_show = [(1,2,3), (3,3,3), (4,1,2)]
mid = N // 2

for k1,k2,k3 in test_show:
    u_true = get_sin_basis(k1, k2, k3)
    u_rec  = reconstruct(u_true)

    u_t3d = np.array(u_true).reshape(N,N,N)
    u_r3d = np.array(u_rec ).reshape(N,N,N)
    sl = slice(None), slice(None), mid

    vmin = min(u_t3d[sl].min(), u_r3d[sl].min())
    vmax = max(u_t3d[sl].max(), u_r3d[sl].max())
    kw = dict(origin='lower', aspect='auto', cmap='viridis',
              vmin=vmin, vmax=vmax, extent=[0,L,0,L])

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, data, title in zip(axes[:2],
                                [u_t3d[sl], u_r3d[sl]],
                                ['True', 'Reconstructed']):
        im = ax.imshow(data.T, **kw)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('x'); ax.set_ylabel('y')
        plt.colorbar(im, ax=ax, shrink=0.8)

    err = np.abs(u_r3d[sl] - u_t3d[sl])
    im  = axes[2].imshow(err.T, origin='lower', aspect='auto',
                          cmap='hot', extent=[0,L,0,L])
    axes[2].set_title('|Rec - True|', fontsize=11)
    axes[2].set_xlabel('x'); axes[2].set_ylabel('y')
    plt.colorbar(im, ax=axes[2], shrink=0.8)

    fig.suptitle(f'Midplane z={mid*dx:.2f} | k=({k1},{k2},{k3}) | '
                 f'Rel-L2={relative_l2(u_rec, u_true):.3e}', fontsize=12)
    plt.tight_layout()
    fpath = OUT / f'slice_k{k1}{k2}{k3}.png'
    plt.savefig(fpath, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Saved: {fpath}")

# ─────────────────────────────────────────
# 11. Latent Interpolation Check
# ─────────────────────────────────────────
print("\n── Latent Interpolation Check ────────────────────────")
def encode_only(u):
    z, _ = model.apply({'params': params}, u, training=False, method=model.encode)
    return z

z_a = encode_only(U_train[0])
z_b = encode_only(U_train[min(63, len(train_ks)-1)])

alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
fig, axes = plt.subplots(1, len(alphas), figsize=(16, 3))
for ax, alpha in zip(axes, alphas):
    z_interp = (1 - alpha) * z_a + alpha * z_b
    # Decode normalised (scale=1 since sin basis is already [-1,1])
    u_interp = np.array(model.apply(
        {'params': params}, z_interp, 1.0, method=model.decode
    )).reshape(N, N, N)
    im = ax.imshow(u_interp[:,:,mid].T, origin='lower',
                   cmap='viridis', aspect='auto')
    ax.set_title(f'α={alpha:.2f}', fontsize=10)
    ax.axis('off')
    plt.colorbar(im, ax=ax, shrink=0.8)

fig.suptitle('Latent Interpolation  |  z-midplane', fontsize=12)
plt.tight_layout()
plt.savefig(OUT / 'latent_interpolation.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {OUT / 'latent_interpolation.png'}")

# ─────────────────────────────────────────
# 12. Final Summary
# ─────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  ScalableAutoencoder — Training Summary")
print(f"{'='*55}")
print(f"  Grid:                   {N}³ = {num_nodes:,} DOF")
print(f"  Latent dim:             {k_dim}")
print(f"  CP rank:                {RANK}")
print(f"  Model params:           {n_params:,}")
print(f"  Mean train rec error:   {np.mean(train_errs):.4e}")
print(f"  Mean val   rec error:   {np.mean(val_errs):.4e}")
print(f"  Best val loss:          {best_val:.4e}")
print(f"  Plots saved to:         {OUT}/")
print(f"{'='*55}")

# ─────────────────────────────────────────
# 13. Export Checkpoint
# ─────────────────────────────────────────
ckpt = {
    'params': params,
    'model_cfg': dict(
        latent_dim    = k_dim,
        rank          = RANK,
        grid_size     = N,
        conv_features = (32, 64, 128),
        hidden_dims   = (256, 512),
    ),
    'normalization': {
        'type': 'per_sample_max_abs',
        'description': 'Divide input by max|u|+eps before encoding, multiply output after decoding',
    }
}
CKPT_PATH = SCRIPT_DIR / 'checkpoint.pkl'
with open(CKPT_PATH, 'wb') as f:
    pickle.dump(ckpt, f)
print(f"\n  Checkpoint saved: {CKPT_PATH}")
print("\n=== AE TRAINING COMPLETE ===")
