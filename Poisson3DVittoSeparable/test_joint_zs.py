"""
test_joint_zs.py
----------------
Quick test: load trained ViT-Sep checkpoint and benchmark with joint (z, s)
ROM solver. The scale variable s gives GN a linear descent direction,
preventing divergence in the CP-tensor latent landscape.

Usage: python3 test_joint_zs.py
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import jax.scipy.sparse.linalg as jax_linalg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
import sys
import pickle
import numpy as np
from pathlib import Path
from typing import Sequence

SCRIPT_DIR = Path(__file__).parent.resolve()

# ==========================================
# 1. Domain Setup
# ==========================================
N         = 32
num_nodes = N ** 3
k_dim     = 12
L         = 1.0
dx        = L / (N - 1)

x_sp = jnp.linspace(0, L, N)
y_sp = jnp.linspace(0, L, N)
z_sp = jnp.linspace(0, L, N)
X, Y, Z = jnp.meshgrid(x_sp, y_sp, z_sp, indexing='ij')

def K_op_3d(u_flat):
    u   = u_flat.reshape((N, N, N))
    out = jnp.zeros_like(u)
    out = out.at[1:-1, 1:-1, 1:-1].set(
        (6*u[1:-1,1:-1,1:-1]
         - u[0:-2,1:-1,1:-1] - u[2:,1:-1,1:-1]
         - u[1:-1,0:-2,1:-1] - u[1:-1,2:,1:-1]
         - u[1:-1,1:-1,0:-2] - u[1:-1,1:-1,2:]) / dx**2
    )
    out = out.at[0,:,:].set(u[0,:,:])
    out = out.at[-1,:,:].set(u[-1,:,:])
    out = out.at[:,0,:].set(u[:,0,:])
    out = out.at[:,-1,:].set(u[:,-1,:])
    out = out.at[:,:,0].set(u[:,:,0])
    out = out.at[:,:,-1].set(u[:,:,-1])
    return out.flatten()

def get_F_3d(k1, k2, k3):
    F = jnp.sin(k1*jnp.pi*X) * jnp.sin(k2*jnp.pi*Y) * jnp.sin(k3*jnp.pi*Z) * 10.0
    F = F.at[0,:,:].set(0.).at[-1,:,:].set(0.)
    F = F.at[:,0,:].set(0.).at[:,-1,:].set(0.)
    F = F.at[:,:,0].set(0.).at[:,:,-1].set(0.)
    return F.flatten()

mask_3d = jnp.ones((N, N, N))
mask_3d = mask_3d.at[0,:,:].set(0.).at[-1,:,:].set(0.)
mask_3d = mask_3d.at[:,0,:].set(0.).at[:,-1,:].set(0.)
mask_3d = mask_3d.at[:,:,0].set(0.).at[:,:,-1].set(0.)
mask    = mask_3d.flatten()
u_g     = jnp.zeros(num_nodes)

# ==========================================
# 2. Model Definition (must match checkpoint)
# ==========================================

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


class SeparableDecoder(nn.Module):
    latent_dim:  int
    rank:        int = 512
    grid_size:   int = 32
    hidden_dims: Sequence[int] = (256, 512, 512)
    def setup(self):
        self.hidden_layers = [nn.Dense(d) for d in self.hidden_dims]
        self.to_rank       = nn.Dense(self.rank)
        self.z_proj        = nn.Dense(self.hidden_dims[-1])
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
        return self.to_rank(h + self.z_proj(z))
    def __call__(self, z):
        h    = self._mlp_body(z)
        u_3d = jnp.einsum('r,ri,rj,rk->ijk', h, self.W_x, self.W_y, self.W_z)
        return u_3d.flatten() + self.bias


class ViTSepAutoencoder(nn.Module):
    """ViT encoder (mean pool) + SeparableDecoder — matches v1 checkpoint."""
    latent_dim:     int
    num_nodes:      int
    patch_size:     int   = 8
    embed_dim:      int   = 64
    num_heads:      int   = 4
    num_enc_layers: int   = 4
    rank:           int   = 512
    hidden_dims:    Sequence[int] = (256, 512, 512)

    def setup(self):
        grid_n         = round(self.num_nodes ** (1/3))
        n_per_side     = grid_n // self.patch_size
        patch_dim      = self.patch_size ** 3

        self._grid_n      = grid_n
        self._n_per_side  = n_per_side
        self._num_patches = n_per_side ** 3
        self._patch_dim   = patch_dim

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

        self.decoder = SeparableDecoder(
            latent_dim=self.latent_dim,
            rank=self.rank,
            grid_size=self._grid_n,
            hidden_dims=self.hidden_dims,
        )

    def _patchify(self, u_flat):
        n = self._n_per_side
        p = self.patch_size
        patches = (u_flat
                   .reshape(n, p, n, p, n, p)
                   .transpose(0, 2, 4, 1, 3, 5)
                   .reshape(self._num_patches, self._patch_dim))
        return patches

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
        return self.decoder(z)

    def __call__(self, u):
        return self.decode(self.encode(u))


# ==========================================
# 3. Load checkpoint
# ==========================================
print(f"JAX devices: {jax.devices()}")

model = ViTSepAutoencoder(
    latent_dim     = k_dim,
    num_nodes      = num_nodes,
    patch_size     = 8,
    embed_dim      = 64,
    num_heads      = 4,
    num_enc_layers = 4,
    rank           = 512,
    hidden_dims    = (256, 512, 512),
)

# Try all checkpoint files to find the one that matches this architecture
import hashlib
_ae_cfg = dict(
    arch='vit_sep_hybrid_v1',
    k_dim=k_dim,
    rank=512,
    patch_size=8,
    embed_dim=64,
    num_heads=4,
    num_enc_layers=4,
    hidden_dims=(256, 512, 512),
    num_epochs=500_000,
    batch_size=32,
    peak_lr=1e-3,
    end_lr=1e-6,
    warmup_steps=500,
    weight_decay=5e-4,
    N_train=700,
    N_val=140,
)
_fp = hashlib.md5(str(sorted(_ae_cfg.items())).encode()).hexdigest()[:12]
CKPT_PATH = SCRIPT_DIR / f'checkpoint_{_fp}.pkl'

print(f"Looking for checkpoint: {CKPT_PATH.name}")
if not CKPT_PATH.exists():
    print(f"Not found! Trying all checkpoints...")
    # Try loading each and checking param shapes
    for ckpt_file in sorted(SCRIPT_DIR.glob('checkpoint_*.pkl')):
        if 'jac' in ckpt_file.name:
            continue
        try:
            with open(ckpt_file, 'rb') as f:
                test_params = pickle.load(f)
            # Check if it has the right structure
            if 'decoder' in test_params and 'enc_proj' in test_params:
                if test_params['enc_proj']['kernel'].shape == (64, 12):
                    CKPT_PATH = ckpt_file
                    print(f"Found matching checkpoint: {ckpt_file.name}")
                    break
        except:
            continue

with open(CKPT_PATH, 'rb') as f:
    params = pickle.load(f)
print(f"Loaded checkpoint: {CKPT_PATH.name}")

# Quick sanity check
def rel_l2_batch(u_true, u_pred):
    norms = jnp.linalg.norm(u_true - u_pred, axis=1)
    denom = jnp.linalg.norm(u_true, axis=1) + 1e-12
    return jnp.mean(norms / denom)

# ==========================================
# 4. Original ROM solver (z only) — for comparison
# ==========================================
def make_rom_solver_z_only(model, params, K_operator, mask_vec, u_g_vec,
                           max_iters=10, tol=1e-6):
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
# 5. Joint (z, s) ROM solver — the key experiment
# ==========================================
def make_rom_solver_joint_zs(model, params, K_operator, mask_vec, u_g_vec,
                              max_iters=10, tol=1e-6):
    """
    GN solver over (z, s) where u = s * mask * decode(z) + u_g.
    The Jacobian w.r.t. s is decode(z) — always a full-rank direction,
    giving GN a linear escape hatch through the CP-tensor landscape.
    """
    def constrained_decode_zs(zs):
        z = zs[:k_dim]
        s = zs[k_dim]
        u_hat = model.apply({'params': params}, z, method=model.decode)
        return mask_vec * (s * u_hat) + u_g_vec

    @jax.jit
    def rom_solve(z_init, F_vec):
        # Start with s=1.0
        zs_init = jnp.concatenate([z_init, jnp.array([1.0])])

        def body_fn(state):
            zs, _, i = state
            u_pred, vjp_fn = jax.vjp(constrained_decode_zs, zs)
            R     = K_operator(u_pred) - F_vec
            r_red = vjp_fn(R)[0]

            def gn_op(dzs):
                _, J_dzs = jax.jvp(constrained_decode_zs, (zs,), (dzs,))
                K_J_dzs  = K_operator(J_dzs)
                return vjp_fn(K_J_dzs)[0]

            delta_zs, _ = jax_linalg.cg(gn_op, -r_red, tol=1e-3)
            zs_new      = zs + delta_zs
            res_norm    = jnp.linalg.norm(r_red)
            return zs_new, res_norm, i + 1

        def cond_fn(state):
            _, res_norm, i = state
            return (res_norm > tol) & (i < max_iters)

        u0       = constrained_decode_zs(zs_init)
        R0       = K_operator(u0) - F_vec
        _, vjp0  = jax.vjp(constrained_decode_zs, zs_init)
        r_red0   = vjp0(R0)[0]
        res0     = jnp.linalg.norm(r_red0)

        zs_final, _, _ = jax.lax.while_loop(
            cond_fn, body_fn, (zs_init, res0, 0)
        )
        return zs_final, constrained_decode_zs(zs_final)

    return rom_solve


# ==========================================
# 6. Benchmark both solvers
# ==========================================
TEST_CASES = [
    (1.5, 2.3, 1.8),
    (2.1, 1.4, 2.7),
    (1.2, 2.8, 1.3),
    (2.5, 1.7, 2.2),
]

def full_order_fem_solver(F_vec, u_guess=None, tol=1e-6):
    if u_guess is None:
        u_guess = jnp.zeros(num_nodes)
    u, _ = jax_linalg.cg(K_op_3d, F_vec, x0=u_guess, tol=tol)
    return u

u_guess = jnp.zeros(num_nodes)

print(f"\n=== Benchmarking z-only vs joint (z,s) ROM solvers ===\n")

# Build both solvers
rom_z_only = make_rom_solver_z_only(model, params, K_op_3d, mask, u_g, max_iters=8)
rom_joint  = make_rom_solver_joint_zs(model, params, K_op_3d, mask, u_g, max_iters=8)

# Warmup both
F_warm = get_F_3d(*TEST_CASES[0])
_ = jax_linalg.cg(K_op_3d, F_warm, x0=u_guess, tol=1e-6)[0].block_until_ready()
_, _ = rom_z_only(jnp.zeros(k_dim), F_warm)
_, _ = rom_joint(jnp.zeros(k_dim), F_warm)
jax.effects_barrier()

print(f"{'Case':>6}  {'k values':>20}  {'z-only rel-L2':>15}  {'(z,s) rel-L2':>15}  {'FOM time':>10}  {'z-only time':>12}  {'(z,s) time':>12}")
print("-" * 110)

for case_idx, (k1, k2, k3) in enumerate(TEST_CASES):
    F_test      = get_F_3d(k1, k2, k3)
    u_true_test = full_order_fem_solver(F_test, u_guess)

    z_init = jnp.zeros(k_dim)

    # FOM
    start = time.time()
    u_fom, _ = jax_linalg.cg(K_op_3d, F_test, x0=u_guess, tol=1e-6)
    u_fom.block_until_ready()
    fom_time = time.time() - start

    # z-only ROM
    start = time.time()
    _, u_pred_z = rom_z_only(z_init, F_test)
    u_pred_z.block_until_ready()
    z_time = time.time() - start
    err_z = float(jnp.linalg.norm(u_true_test - u_pred_z) / jnp.linalg.norm(u_true_test))

    # Joint (z, s) ROM
    start = time.time()
    zs_final, u_pred_zs = rom_joint(z_init, F_test)
    u_pred_zs.block_until_ready()
    zs_time = time.time() - start
    err_zs = float(jnp.linalg.norm(u_true_test - u_pred_zs) / jnp.linalg.norm(u_true_test))
    s_final = float(zs_final[k_dim])

    print(f"  {case_idx+1:>4}  ({k1},{k2},{k3})  "
          f"{err_z:>15.4e}  {err_zs:>15.4e}  "
          f"{fom_time:>10.4f}s  {z_time:>11.4f}s  {zs_time:>11.4f}s  "
          f"s={s_final:.4f}")

print(f"\n=== Done ===")
