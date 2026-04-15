"""
train_heat_vitcp.py
-------------------
Heat 3D autoencoder using the Poisson-3D ViT-LinearCP architecture.

Encoder  : 3D patch ViT (patch_size=8 → 4^3=64 tokens, embed=64, 4 blocks, mean pool)
Decoder  : LinearCPDecoder — linear skip (W_direct z) + shallow MLP (W1, W2)
           + CP-tensor output u[i,j,k] = sum_r h[r] W_x[r,i] W_y[r,j] W_z[r,k]

Wraps the raw autoencoder in Heat's normalise(u) + amplitude-scale convention
so the existing NM-ROM joint (z, s) solver works unchanged.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
import time
import sys
from pathlib import Path
from typing import Sequence

# ─────────────────────────────────────────
# 0. Config
# ─────────────────────────────────────────
N = 64
SCRIPT_DIR = Path(__file__).parent.resolve()
DATA_FILE  = SCRIPT_DIR / 'data' / f'training_data_{N}.pkl'
CKPT_PATH  = SCRIPT_DIR / 'checkpoint_vitcp.pkl'
PLOT_DIR   = SCRIPT_DIR / 'plots'
PLOT_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = SCRIPT_DIR / 'training_vitcp.log'
class TeeLogger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.filename = str(filename)
        self.log      = open(self.filename, 'w')
    def _reopen(self):
        try:
            self.log.close()
        except Exception:
            pass
        self.log = open(self.filename, 'a')
    def write(self, message):
        self.terminal.write(message)
        try:
            self.log.write(message); self.log.flush()
        except OSError:
            try:
                self._reopen(); self.log.write(message); self.log.flush()
            except Exception:
                pass
    def flush(self):
        self.terminal.flush()
        try: self.log.flush()
        except OSError: pass
sys.stdout = TeeLogger(LOG_FILE)

# ─────────────────────────────────────────
# 1. Grid
# ─────────────────────────────────────────
num_nodes = N ** 3
L         = 1.0
dx        = L / (N - 1)
dt        = 0.005
NUM_STEPS = 50

mask_3d = jnp.ones((N,N,N))
mask_3d = mask_3d.at[0,:,:].set(0.).at[-1,:,:].set(0.)
mask_3d = mask_3d.at[:,0,:].set(0.).at[:,-1,:].set(0.)
mask_3d = mask_3d.at[:,:,0].set(0.).at[:,:,-1].set(0.)
mask    = mask_3d.flatten()

print(f"Grid: {N}^3 = {num_nodes:,} nodes  |  dt={dt}")
print(f"JAX devices: {jax.devices()}")

# ─────────────────────────────────────────
# 2. Load Data
# ─────────────────────────────────────────
print(f"\nLoading data from {DATA_FILE}")
with open(DATA_FILE, 'rb') as f:
    data = pickle.load(f)

cfg_data = data.get('grid_config', {})
if cfg_data:
    assert cfg_data['N']  == N
    assert cfg_data['dt'] == dt
    assert cfg_data['NUM_STEPS'] == NUM_STEPS

U_train       = np.asarray(data['U_train'])   # keep on CPU for N=64 (too big for GPU)
U_val         = np.asarray(data['U_val'])
all_snapshots = [np.asarray(s) for s in data['all_snapshots']]
val_snapshots = [np.asarray(s) for s in data['val_snapshots']]
train_params  = data['train_params']
val_params    = data['val_params']
traj_kappas   = data['traj_kappas']
val_kappas    = data['val_kappas']
traj_starts   = data['traj_starts']
N_TRAIN = len(train_params)
N_VAL   = len(val_params)
print(f"   Train: {U_train.shape}  |  Val: {U_val.shape}")

# ─────────────────────────────────────────
# 3. Heat amplitude normalisation helpers
# ─────────────────────────────────────────
AMP_EPS = 1e-6

def normalise(u_flat):
    scale = jnp.max(jnp.abs(u_flat)) + AMP_EPS
    return u_flat / scale, scale

# ─────────────────────────────────────────
# 4. Model — ViT encoder + LinearCP decoder (Poisson arch)
# ─────────────────────────────────────────
class TransformerBlock(nn.Module):
    embed_dim: int
    num_heads: int
    mlp_ratio: float = 4.0
    @nn.compact
    def __call__(self, x):
        h = nn.LayerNorm()(x)
        h = nn.MultiHeadDotProductAttention(num_heads=self.num_heads)(h, h)
        x = x + h
        h = nn.LayerNorm()(x)
        h = nn.Dense(int(self.embed_dim * self.mlp_ratio))(h)
        h = nn.gelu(h)
        h = nn.Dense(self.embed_dim)(h)
        x = x + h
        return x


class ViTEncoder(nn.Module):
    latent_dim:     int
    grid_n:         int
    patch_size:     int = 8
    embed_dim:      int = 64
    num_heads:      int = 4
    num_enc_layers: int = 4

    def setup(self):
        n_per_side = self.grid_n // self.patch_size
        self._n_per_side  = n_per_side
        self._num_patches = n_per_side ** 3
        self._patch_dim   = self.patch_size ** 3
        self.patch_embed = nn.Dense(self.embed_dim)
        self.enc_pos = self.param(
            'enc_pos', nn.initializers.normal(stddev=0.02),
            (self._num_patches, self.embed_dim)
        )
        self.enc_blocks = [
            TransformerBlock(self.embed_dim, self.num_heads)
            for _ in range(self.num_enc_layers)
        ]
        self.enc_norm = nn.LayerNorm()
        self.enc_proj = nn.Dense(self.latent_dim)

    def _patchify(self, u_flat):
        n = self._n_per_side
        p = self.patch_size
        return (u_flat
                .reshape(n, p, n, p, n, p)
                .transpose(0, 2, 4, 1, 3, 5)
                .reshape(self._num_patches, self._patch_dim))

    def __call__(self, u_flat):
        x = self._patchify(u_flat)
        x = self.patch_embed(x) + self.enc_pos
        for block in self.enc_blocks:
            x = block(x)
        x = self.enc_norm(x)
        z = x.mean(axis=0)
        return self.enc_proj(z)


class LinearCPDecoder(nn.Module):
    latent_dim: int
    rank:       int = 512
    grid_size:  int = 32
    hidden_dim: int = 256

    def setup(self):
        self.W1       = nn.Dense(self.hidden_dim)
        self.W2       = nn.Dense(self.hidden_dim)
        self.W_rank   = nn.Dense(self.rank)
        self.W_direct = nn.Dense(self.rank)
        init = nn.initializers.normal(0.01)
        Ng   = self.grid_size
        self.W_x  = self.param('W_x',  init, (self.rank, Ng))
        self.W_y  = self.param('W_y',  init, (self.rank, Ng))
        self.W_z  = self.param('W_z',  init, (self.rank, Ng))
        self.bias = self.param('bias', nn.initializers.zeros, ())

    def __call__(self, z):
        h_nl = nn.swish(self.W1(z))
        h_nl = nn.swish(self.W2(h_nl))
        h_nl = self.W_rank(h_nl)
        h_lin = self.W_direct(z)
        h = h_lin + h_nl
        u_3d = jnp.einsum('r,ri,rj,rk->ijk', h, self.W_x, self.W_y, self.W_z)
        return u_3d.flatten() + self.bias


class ViTCPAutoencoder(nn.Module):
    latent_dim:     int
    grid_size:      int = 32
    patch_size:     int = 8
    embed_dim:      int = 64
    num_heads:      int = 4
    num_enc_layers: int = 4
    rank:           int = 512
    hidden_dim:     int = 256

    def setup(self):
        self.encoder = ViTEncoder(
            latent_dim=self.latent_dim,
            grid_n=self.grid_size,
            patch_size=self.patch_size,
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            num_enc_layers=self.num_enc_layers,
        )
        self.decoder = LinearCPDecoder(
            latent_dim=self.latent_dim,
            rank=self.rank,
            grid_size=self.grid_size,
            hidden_dim=self.hidden_dim,
        )

    def encode(self, u_flat, training: bool = False):
        u_norm, scale = normalise(u_flat)
        z = self.encoder(u_norm)
        return z, scale

    def decode(self, z, scale):
        return self.decoder(z) * scale

    def decode_normalised(self, z):
        return self.decoder(z)

    def __call__(self, u_flat, training: bool = False):
        z, scale = self.encode(u_flat, training=training)
        return self.decode(z, scale)


# ─────────────────────────────────────────
# 5. Model Init
# ─────────────────────────────────────────
k_dim      = 40       # ACC A2: 32->40 richer latent at 64^3
RANK       = 768    # ACC A3: 512->768 richer CP decoder
HIDDEN_DIM = 256
PATCH      = 8
EMBED      = 96     # P1.4: encoder width 64->96
HEADS      = 4
ENC_LAYERS = 6      # P1.4: encoder depth 4->6

model = ViTCPAutoencoder(
    latent_dim     = k_dim,
    grid_size      = N,
    patch_size     = PATCH,
    embed_dim      = EMBED,
    num_heads      = HEADS,
    num_enc_layers = ENC_LAYERS,
    rank           = RANK,
    hidden_dim     = HIDDEN_DIM,
)

key = jax.random.PRNGKey(0)
variables = model.init(key, U_train[0], training=False)
params = variables['params']
n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
print(f"\nModel: {n_params:,} parameters  "
      f"(k={k_dim}, rank={RANK}, hidden={HIDDEN_DIM}, patch={PATCH}, D={EMBED})")

# ─────────────────────────────────────────
# 6. Loss & training step
# ─────────────────────────────────────────
REL_EPS = 1e-6

def per_sample_loss(u_true, u_pred):
    diff    = u_true - u_pred
    norm_sq = jnp.dot(u_true, u_true) + REL_EPS
    return jnp.dot(diff, diff) / norm_sq

BATCH_SIZE = 32        # 64^3 memory-safer
NUM_EPOCHS = 60_000    # ACC A1: 40k->60k longer training
LOG_EVERY  = 500

schedule = optax.warmup_cosine_decay_schedule(
    init_value=0., peak_value=2e-3,            # P1.8/P4.17: higher peak LR
    warmup_steps=2000, decay_steps=NUM_EPOCHS, # P4.17: longer warmup
    end_value=1e-6
)
tx = optax.adamw(learning_rate=schedule, weight_decay=5e-4)
opt_state = tx.init(params)

# P1.7: cube-symmetry augmentation (exact symmetries of multi-Gaussian IC + heat op)
def augment_3d(u_flat, key):
    u3 = u_flat.reshape(N, N, N)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    u3 = jax.lax.cond(jax.random.uniform(k1) > 0.5,
                      lambda x: jnp.flip(x, axis=0), lambda x: x, u3)
    u3 = jax.lax.cond(jax.random.uniform(k2) > 0.5,
                      lambda x: jnp.flip(x, axis=1), lambda x: x, u3)
    u3 = jax.lax.cond(jax.random.uniform(k3) > 0.5,
                      lambda x: jnp.flip(x, axis=2), lambda x: x, u3)
    def _rot(axes):
        return [lambda x: x,
                lambda x, a=axes: jnp.rot90(x, k=1, axes=a),
                lambda x, a=axes: jnp.rot90(x, k=2, axes=a),
                lambda x, a=axes: jnp.rot90(x, k=3, axes=a)]
    u3 = jax.lax.switch(jax.random.randint(k4, (), 0, 4), _rot((0,1)), u3)
    u3 = jax.lax.switch(jax.random.randint(k5, (), 0, 4), _rot((0,2)), u3)
    u3 = jax.lax.switch(jax.random.randint(k6, (), 0, 4), _rot((1,2)), u3)
    return u3.flatten()

@jax.jit
def train_step(p, opt_st, batch, key):
    aug_keys = jax.random.split(key, batch.shape[0])
    batch_aug = jax.vmap(augment_3d)(batch, aug_keys)
    def loss_fn(w):
        preds = jax.vmap(lambda u: model.apply({'params': w}, u, training=False))(batch_aug)
        losses = jax.vmap(per_sample_loss)(batch_aug, preds)
        return jnp.mean(losses)
    loss, grads = jax.value_and_grad(loss_fn)(p)
    updates, new_opt = tx.update(grads, opt_st, p)
    return optax.apply_updates(p, updates), new_opt, loss

@jax.jit
def eval_step(p, batch):
    preds = jax.vmap(lambda u: model.apply({'params': p}, u, training=False))(batch)
    return jnp.mean(jax.vmap(per_sample_loss)(batch, preds))

# ─────────────────────────────────────────
# 7. Training Loop
# ─────────────────────────────────────────
print(f"\nTraining ViT-LinearCP ({NUM_EPOCHS} epochs, batch={BATCH_SIZE})")
n_train = len(U_train)
train_losses = []
val_losses   = []
best_val     = float('inf')
best_params  = params
t0 = time.perf_counter()
key = jax.random.PRNGKey(2)

np_rng = np.random.default_rng(2)
for epoch in range(NUM_EPOCHS + 1):
    key, ak = jax.random.split(key)
    idx = np_rng.choice(n_train, size=BATCH_SIZE, replace=False)
    batch = jnp.asarray(U_train[idx])
    params, opt_state, loss = train_step(params, opt_state, batch, ak)

    if epoch % LOG_EVERY == 0:
        val_loss_sum = 0.0
        n_val = len(U_val)
        for start in range(0, n_val, 256):
            vb = jnp.asarray(U_val[start:start+256])
            val_loss_sum += float(eval_step(params, vb)) * len(vb)
        v_loss = val_loss_sum / n_val
        train_losses.append((epoch, float(loss)))
        val_losses.append((epoch, v_loss))
        print(f"  Epoch {epoch:5d} | train {float(loss):.4e} | val {v_loss:.4e} | "
              f"{time.perf_counter()-t0:.0f}s")
        if v_loss < best_val:
            best_val = v_loss
            best_params = params

params = best_params
print(f"\n  Best val loss: {best_val:.4e}")
print(f"  Training done in {time.perf_counter()-t0:.0f}s")

# ─────────────────────────────────────────
# 8. Save Checkpoint
# ─────────────────────────────────────────
ckpt = {
    'params': params,
    'model_cfg': dict(
        latent_dim     = k_dim,
        grid_size      = N,
        patch_size     = PATCH,
        embed_dim      = EMBED,
        num_heads      = HEADS,
        num_enc_layers = ENC_LAYERS,
        rank           = RANK,
        hidden_dim     = HIDDEN_DIM,
    ),
    'train_meta': dict(
        n_train     = N_TRAIN,
        num_steps   = NUM_STEPS,
        dt          = dt,
        traj_kappas = traj_kappas,
        val_kappas  = val_kappas,
        traj_starts = traj_starts,
    )
}
with open(CKPT_PATH, 'wb') as f:
    pickle.dump(ckpt, f)
print(f"  Checkpoint: {CKPT_PATH}")

# ─────────────────────────────────────────
# 9. Loss curve
# ─────────────────────────────────────────
ep_t, lo_t = zip(*train_losses)
ep_v, lo_v = zip(*val_losses)
fig, ax = plt.subplots(figsize=(9,4))
ax.semilogy(ep_t, lo_t, label='Train', lw=2)
ax.semilogy(ep_v, lo_v, label='Val',   lw=2, ls='--')
ax.set_xlabel('Epoch'); ax.set_ylabel('Loss (log)')
ax.set_title('Heat AE — ViT-LinearCP')
ax.legend(); ax.grid(True, which='both', ls='--', alpha=0.4)
plt.tight_layout()
plt.savefig(PLOT_DIR / 'vitcp_loss_curve.png', dpi=150)
plt.close()

print("\n=== Training complete ===")
