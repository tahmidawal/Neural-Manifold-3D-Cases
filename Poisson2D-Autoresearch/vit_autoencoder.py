"""
vit_autoencoder.py
------------------
ViT-based NM-ROM for the 2D Poisson equation.

Lessons applied from 3D non-eq experiments:
  - patch_size=8  (64 patches for N=64, vs 4→256 patches): fewer tokens = faster decode
  - num_dec_layers=2, num_enc_layers=4: shallow decoder is much faster online
  - k_dim=12, CG tol=1e-3, max_iters=8: honest z=0 init sweet spot
  - weight_decay=5e-4, warmup cosine schedule
  - 500 random training snapshots (k continuous), 100 val
  - Relative L2 loss (not MSE): treats all amplitudes equally
  - Dataset caching with shape-mismatch check
  - Fingerprint-based checkpoint: --use-checkpoint / --skip-checkpoint flags
  - 4-case benchmark with Avg FOM/ROM metrics
  - Honest z_init = zeros(k_dim) — no nearest-snapshot cheating
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
import jax.scipy.sparse.linalg as jax_linalg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
import sys
import hashlib
import pickle
import numpy as np
from pathlib import Path

# ==========================================
# 0. Logging & flags
# ==========================================
SCRIPT_DIR = Path(__file__).parent.resolve()
(SCRIPT_DIR / 'plots').mkdir(parents=True, exist_ok=True)

LOG_FILE = SCRIPT_DIR / 'vit2d_training.log'
import builtins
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

# Checkpoint flags:
#   --use-checkpoint   : load from checkpoint if fingerprint matches (skip training)
#   --skip-checkpoint  : force retrain even if checkpoint exists
USE_CHECKPOINT  = '--use-checkpoint'  in sys.argv
SKIP_CHECKPOINT = '--skip-checkpoint' in sys.argv

# ==========================================
# 1. Domain Setup & Parametric Physics
# ==========================================
N         = 64
num_nodes = N * N       # 4,096
k_dim     = 12
L         = 1.0
dx        = L / (N - 1)

x_sp = jnp.linspace(0, L, N)
y_sp = jnp.linspace(0, L, N)
X, Y = jnp.meshgrid(x_sp, y_sp, indexing='ij')

def K_op(u_flat):
    """Matrix-free 2D finite-difference Laplacian with Dirichlet BCs."""
    u   = u_flat.reshape((N, N))
    out = jnp.zeros_like(u)
    out = out.at[1:-1, 1:-1].set(
        (4*u[1:-1,1:-1]
         - u[0:-2,1:-1] - u[2:,1:-1]
         - u[1:-1,0:-2] - u[1:-1,2:]) / dx**2
    )
    out = out.at[0,:].set(u[0,:])
    out = out.at[-1,:].set(u[-1,:])
    out = out.at[:,0].set(u[:,0])
    out = out.at[:,-1].set(u[:,-1])
    return out.flatten()

def get_F(k1, k2):
    """Sinusoidal forcing with zero Dirichlet BCs."""
    F = jnp.sin(k1 * jnp.pi * X) * jnp.sin(k2 * jnp.pi * Y) * 10.0
    F = F.at[0,:].set(0.).at[-1,:].set(0.)
    F = F.at[:,0].set(0.).at[:,-1].set(0.)
    return F.flatten()

mask_2d = jnp.ones((N, N))
mask_2d = mask_2d.at[0,:].set(0.).at[-1,:].set(0.)
mask_2d = mask_2d.at[:,0].set(0.).at[:,-1].set(0.)
mask    = mask_2d.flatten()
u_g     = jnp.zeros(num_nodes)

# ==========================================
# 2. ViT Autoencoder — 2D
#
# For N=64, patch_size=8:
#   n_per_side = 8, num_patches = 64, patch_dim = 64
# ==========================================

class TransformerBlock(nn.Module):
    """Pre-norm: LayerNorm → Attention → residual, LayerNorm → MLP → residual."""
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


class ViT2DAutoencoder(nn.Module):
    """
    2D ViT autoencoder.

    Encode:  u (N²,) → 2D patches → embed → transformer → mean pool → z (k,)
    Decode:  z (k,)  → expand     → transformer → project  → patches → û (N²,)
    """
    latent_dim:     int
    num_nodes:      int
    patch_size:     int  = 8     # p — square side length
    embed_dim:      int  = 64    # D
    num_heads:      int  = 4
    num_enc_layers: int  = 4
    num_dec_layers: int  = 2     # shallow decoder: much faster online

    def setup(self):
        grid_n         = round(self.num_nodes ** 0.5)    # 64
        n_per_side     = grid_n // self.patch_size         # 8
        patch_dim      = self.patch_size ** 2              # 64

        self._grid_n      = grid_n
        self._n_per_side  = n_per_side
        self._num_patches = n_per_side ** 2                # 64
        self._patch_dim   = patch_dim

        # ---- Encoder ----
        self.patch_embed = nn.Dense(self.embed_dim)
        self.enc_pos     = self.param(
            'enc_pos',
            nn.initializers.normal(stddev=0.02),
            (self._num_patches, self.embed_dim)
        )
        self.enc_blocks = [
            TransformerBlock(self.embed_dim, self.num_heads)
            for _ in range(self.num_enc_layers)
        ]
        self.enc_norm = nn.LayerNorm()
        self.enc_proj = nn.Dense(self.latent_dim)

        # ---- Decoder ----
        self.dec_expand = nn.Dense(self._num_patches * self.embed_dim)
        self.dec_pos    = self.param(
            'dec_pos',
            nn.initializers.normal(stddev=0.02),
            (self._num_patches, self.embed_dim)
        )
        self.dec_blocks = [
            TransformerBlock(self.embed_dim, self.num_heads)
            for _ in range(self.num_dec_layers)
        ]
        self.dec_norm = nn.LayerNorm()
        self.dec_proj = nn.Dense(self._patch_dim)

    def _patchify(self, u_flat):
        """(N²,) → (num_patches, patch_dim)"""
        n = self._n_per_side
        p = self.patch_size
        patches = (u_flat
                   .reshape(n, p, n, p)
                   .transpose(0, 2, 1, 3)
                   .reshape(self._num_patches, self._patch_dim))
        return patches

    def _unpatchify(self, patches):
        """(num_patches, patch_dim) → (N²,)"""
        n = self._n_per_side
        p = self.patch_size
        return (patches
                .reshape(n, n, p, p)
                .transpose(0, 2, 1, 3)
                .reshape(self._grid_n ** 2))

    def encode(self, u):
        x = self._patchify(u)
        x = self.patch_embed(x)
        x = x + self.enc_pos
        for block in self.enc_blocks:
            x = block(x)
        x = self.enc_norm(x)
        z = x.mean(axis=0)
        z = self.enc_proj(z)
        return z

    def decode(self, z):
        x = self.dec_expand(z)
        x = x.reshape(self._num_patches, self.embed_dim)
        x = x + self.dec_pos
        for block in self.dec_blocks:
            x = block(x)
        x = self.dec_norm(x)
        x = self.dec_proj(x)
        return self._unpatchify(x)

    def __call__(self, u):
        return self.decode(self.encode(u))


# ==========================================
# 3. JIT-compiled NM-ROM solver
# ==========================================
def make_rom_solver(model, params, K_operator, mask_vec, u_g_vec,
                    max_iters=8, tol=1e-6):
    def constrained_decode(z):
        u_hat = model.apply({'params': params}, z, method=model.decode)
        return mask_vec * u_hat + u_g_vec

    @jax.jit
    def rom_solve(z_init, F_vec):
        def body_fn(state):
            z, _, i = state
            u_pred, vjp_fn = jax.vjp(constrained_decode, z)
            R     = K_operator(u_pred) - F_vec
            r_red = vjp_fn(R)[0]

            def gn_op(dz):
                _, J_dz  = jax.jvp(constrained_decode, (z,), (dz,))
                K_J_dz   = K_operator(J_dz)
                return vjp_fn(K_J_dz)[0]

            delta_z, _ = jax_linalg.cg(gn_op, -r_red, tol=1e-3)
            z_new      = z + delta_z
            res_norm   = jnp.linalg.norm(r_red)
            return z_new, res_norm, i + 1

        def cond_fn(state):
            _, res_norm, i = state
            return (res_norm > tol) & (i < max_iters)

        u0       = constrained_decode(z_init)
        R0       = K_operator(u0) - F_vec
        _, vjp0  = jax.vjp(constrained_decode, z_init)
        r_red0   = vjp0(R0)[0]
        res0     = jnp.linalg.norm(r_red0)

        z_final, _, _ = jax.lax.while_loop(
            cond_fn, body_fn, (z_init, res0, 0)
        )
        return z_final, constrained_decode(z_final)

    return rom_solve


# ==========================================
# 4. Training Data
# ==========================================
def full_order_fem_solver(F_vec, u_guess=None, tol=1e-6):
    if u_guess is None:
        u_guess = jnp.zeros(num_nodes)
    u, _ = jax_linalg.cg(K_op, F_vec, x0=u_guess, tol=tol)
    return u

print(f"JAX devices: {jax.devices()}")
print(f"Grid: {N}² = {num_nodes:,} nodes\n")

rng = np.random.RandomState(42)
N_train, N_val = 500, 100

# Randomly sample (k1, k2) from [1.0, 3.0]²
train_freqs = rng.uniform(1.0, 3.0, size=(N_train, 2))
val_freqs   = rng.uniform(1.0, 3.0, size=(N_val,   2))

u_guess = jnp.zeros(num_nodes)

DATASET_PATH = SCRIPT_DIR / 'dataset.npz'

_need_generate = True
if DATASET_PATH.exists():
    _ds = np.load(DATASET_PATH)
    if _ds['U_train'].shape[0] == N_train and _ds['U_val'].shape[0] == N_val:
        print("1. Loading cached dataset from dataset.npz...")
        U_train = jnp.array(_ds['U_train'])
        U_val   = jnp.array(_ds['U_val'])
        print(f"   Train: {U_train.shape}  |  Val: {U_val.shape}")
        _need_generate = False
    else:
        print(f"   Cache shape mismatch ({_ds['U_train'].shape[0]} vs {N_train}), regenerating...")

if _need_generate:
    print(f"1. Generating {N_train} training snapshots (CG solver, k ∈ [1,3]²)...")
    U_train_list = []
    for i, (k1, k2) in enumerate(train_freqs):
        U_train_list.append(full_order_fem_solver(get_F(k1, k2), u_guess))
        if (i + 1) % 50 == 0:
            print(f"   Solved {i+1}/{N_train} training snapshots...")

    U_val_list = []
    for k1, k2 in val_freqs:
        U_val_list.append(full_order_fem_solver(get_F(k1, k2), u_guess))

    U_train = jnp.stack(U_train_list)
    U_val   = jnp.stack(U_val_list)
    np.savez(DATASET_PATH, U_train=np.array(U_train), U_val=np.array(U_val))
    print(f"   Train: {U_train.shape}  |  Val: {U_val.shape}  (saved to dataset.npz)")

# ==========================================
# 5. Model Init
# ==========================================
model  = ViT2DAutoencoder(latent_dim=k_dim, num_nodes=num_nodes)
key    = jax.random.PRNGKey(0)
params = model.init(key, jnp.ones(num_nodes))['params']

n_params    = sum(x.size for x in jax.tree_util.tree_leaves(params))
n_per_side  = N // model.patch_size
num_patches = n_per_side ** 2
print(f"   ViT2D parameters: {n_params:,}  "
      f"(patch={model.patch_size}², D={model.embed_dim}, "
      f"P={num_patches}, k={k_dim})")

# ==========================================
# 6. Training (with fingerprint-based checkpoint)
# ==========================================
BATCH_SIZE = 32
NUM_EPOCHS = 500_000
LOG_EVERY  = 10_000

schedule  = optax.warmup_cosine_decay_schedule(
    init_value=0., peak_value=1e-3,
    warmup_steps=500, decay_steps=NUM_EPOCHS, end_value=1e-6
)
tx = optax.adamw(learning_rate=schedule, weight_decay=5e-4)

# Fingerprint covers all AE-defining hyperparameters.
# Any change → new hash → auto-retrain.
_ae_cfg = dict(
    k_dim=k_dim,
    patch_size=model.patch_size,
    embed_dim=model.embed_dim,
    num_heads=model.num_heads,
    num_enc_layers=model.num_enc_layers,
    num_dec_layers=model.num_dec_layers,
    num_epochs=NUM_EPOCHS,
    batch_size=BATCH_SIZE,
    peak_lr=1e-3,
    end_lr=1e-6,
    warmup_steps=500,
    weight_decay=5e-4,
    N_train=N_train,
    N_val=N_val,
)
_fp = hashlib.md5(str(sorted(_ae_cfg.items())).encode()).hexdigest()[:12]
CKPT_PATH = SCRIPT_DIR / f'checkpoint_{_fp}.pkl'

def rel_l2_batch(u_true, u_pred):
    norms = jnp.linalg.norm(u_true - u_pred, axis=1)
    denom = jnp.linalg.norm(u_true, axis=1) + 1e-12
    return jnp.mean(norms / denom)

@jax.jit
def train_step(p, opt_st, batch):
    def loss_fn(weights):
        preds = jax.vmap(lambda u: model.apply({'params': weights}, u))(batch)
        return rel_l2_batch(batch, preds)
    loss, grads         = jax.value_and_grad(loss_fn)(p)
    updates, new_opt_st = tx.update(grads, opt_st, p)
    return optax.apply_updates(p, updates), new_opt_st, loss

@jax.jit
def eval_rec_err(p, batch):
    preds = jax.vmap(lambda u: model.apply({'params': p}, u))(batch)
    return rel_l2_batch(batch, preds)

if USE_CHECKPOINT and not SKIP_CHECKPOINT and CKPT_PATH.exists():
    print(f"\n2. --use-checkpoint: loading {CKPT_PATH.name}...")
    with open(CKPT_PATH, 'rb') as f:
        params = pickle.load(f)
    tr_err = float(eval_rec_err(params, U_train))
    vl_err = float(eval_rec_err(params, U_val))
    print(f"   Loaded. train rec {tr_err:.4e} | val rec {vl_err:.4e}")
else:
    if SKIP_CHECKPOINT:
        print(f"\n2. --skip-checkpoint: retraining from scratch...")
    elif USE_CHECKPOINT and not CKPT_PATH.exists():
        print(f"\n2. --use-checkpoint: no checkpoint found ({CKPT_PATH.name}), training from scratch...")
    else:
        print(f"\n2. Training ViT2D ({NUM_EPOCHS} epochs, batch={BATCH_SIZE})...")

    opt_state = tx.init(params)
    n_train   = len(U_train)
    t0        = time.perf_counter()
    key       = jax.random.PRNGKey(1)

    for epoch in range(NUM_EPOCHS + 1):
        key, sk = jax.random.split(key)
        idx     = jax.random.choice(sk, n_train, shape=(BATCH_SIZE,), replace=False)
        params, opt_state, loss = train_step(params, opt_state, U_train[idx])

        if epoch % LOG_EVERY == 0:
            tr_err = float(eval_rec_err(params, U_train))
            vl_err = float(eval_rec_err(params, U_val))
            print(f"   Epoch {epoch:6d} | loss {float(loss):.4e} | "
                  f"train rec {tr_err:.4e} | val rec {vl_err:.4e} | "
                  f"{time.perf_counter()-t0:.0f}s")

    print(f"   Training done in {time.perf_counter()-t0:.0f}s")
    print(f"   Saving checkpoint to {CKPT_PATH.name}...")
    with open(CKPT_PATH, 'wb') as f:
        pickle.dump(params, f)
    print(f"   Checkpoint saved.")

# ==========================================
# 7. NM-ROM Benchmark on 4 Unseen Cases
# ==========================================
TEST_CASES = [
    (1.5, 2.3),
    (2.1, 1.4),
    (1.2, 2.8),
    (2.5, 1.7),
]
print(f"\n3. NM-ROM benchmark on {len(TEST_CASES)} unseen test cases...")

rom_solve = make_rom_solver(model, params, K_op, mask, u_g, max_iters=8)

# Warmup JIT
F_warm = get_F(*TEST_CASES[0])
_ = jax_linalg.cg(K_op, F_warm, x0=u_guess, tol=1e-6)[0].block_until_ready()
_, _ = rom_solve(jnp.zeros(k_dim), F_warm)
jax.effects_barrier()

fom_times, rom_times, rel_errors = [], [], []

for case_idx, (k1, k2) in enumerate(TEST_CASES):
    F_test      = get_F(k1, k2)
    u_true_test = full_order_fem_solver(F_test, u_guess)

    # Honest zero latent initialization
    z_init = jnp.zeros(k_dim)

    start_fom = time.time()
    u_fom, _  = jax_linalg.cg(K_op, F_test, x0=u_guess, tol=1e-6)
    u_fom.block_until_ready()
    fom_time  = time.time() - start_fom

    start_rom            = time.time()
    z_final, u_pred_test = rom_solve(z_init, F_test)
    u_pred_test.block_until_ready()
    rom_time = time.time() - start_rom

    rel_l2 = float(jnp.linalg.norm(u_true_test - u_pred_test)
                   / jnp.linalg.norm(u_true_test))

    fom_times.append(fom_time)
    rom_times.append(rom_time)
    rel_errors.append(rel_l2)
    print(f"   Case {case_idx+1} k=({k1},{k2}): "
          f"FOM {fom_time:.4f}s  ROM {rom_time:.4f}s  "
          f"speedup {fom_time/rom_time:.2f}x  rel-L2 {rel_l2:.4e}")

avg_fom  = float(np.mean(fom_times))
avg_rom  = float(np.mean(rom_times))
avg_spup = avg_fom / avg_rom
avg_err  = float(np.mean(rel_errors))

print(f"\nAvg FOM time    : {avg_fom:.5f} s")
print(f"Avg ROM time    : {avg_rom:.5f} s   (speedup {avg_spup:.2f}x)")
print(f"Avg ROM rel L2  : {avg_err:.4e}")

# ==========================================
# 8. Plot (last test case)
# ==========================================
k1, k2 = TEST_CASES[-1]
F_last      = get_F(k1, k2)
u_true_last = full_order_fem_solver(F_last, u_guess)
_, u_pred_last = rom_solve(jnp.zeros(k_dim), F_last)

fig, axs = plt.subplots(1, 3, figsize=(15, 4))

def plot_field(ax, field, title):
    im = ax.imshow(np.array(field).reshape(N, N).T,
                   origin='lower', cmap='inferno',
                   extent=[0, L, 0, L], aspect='auto')
    ax.set_title(title); ax.set_xlabel('x'); ax.set_ylabel('y')
    fig.colorbar(im, ax=ax)

plot_field(axs[0], u_true_last, f"FOM  k=({k1:.1f},{k2:.1f})")
plot_field(axs[1], u_pred_last, f"NM-ROM ViT2D  k=({k1:.1f},{k2:.1f})")
err_field = jnp.abs(u_true_last - u_pred_last)
last_err  = float(jnp.linalg.norm(u_true_last - u_pred_last) / jnp.linalg.norm(u_true_last))
plot_field(axs[2], err_field, f"|Error|  Rel L2={last_err:.2e}")

plt.suptitle(f"2D Poisson ViT NM-ROM  (N={N}²)", fontsize=12)
plt.tight_layout()
out_path = SCRIPT_DIR / 'plots' / 'vit2d_results.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"\nPlot saved to {out_path}")
print("\n=== VIT ROM COMPLETE ===")
