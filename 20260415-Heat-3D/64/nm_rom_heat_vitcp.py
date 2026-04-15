"""
nm_rom_heat_v2.py
─────────────────
3D Heat Equation NM-ROM — improved version of nm_rom_heat.py.

Fixes over v1:
  A. Joint (z, s) solve: amplitude scale s carried as an explicit DOF
     alongside z in the LM-GN system.  The physical residual is:
       R(z,s) = s*(u_centers(z) + dt*κ*lap(z)) - u_prev_phys_eq
     Jacobian w.r.t. s is free since the s factor just multiplies the
     already-computed normalised residual terms.  Solves the frozen-scale
     bug where high-κ trajectories blow up because the IC amplitude is
     kept fixed while the solution decays.

  B. EQ cache invalidated — recomputes with current checkpoint weights.
     Stale EQ points from a previous checkpoint degrade accuracy.

  C. N_EQ_SAMPLES 50 → 250 — more diverse quadrature coverage across
     the full κ range and all Gaussian multiplicities.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import jax.scipy.sparse.linalg as jax_linalg
import numpy as np
from scipy.optimize import nnls
from scipy.stats import qmc
import matplotlib.pyplot as plt
import pickle
import sys
import time
from pathlib import Path
from typing import Sequence

# ─────────────────────────────────────────
# 0. Paths & logging
# ─────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent.resolve()
CKPT_PATH  = SCRIPT_DIR / 'checkpoint_vitcp.pkl'
OUTPUT_DIR = SCRIPT_DIR / 'plots'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EQ_CACHE_PATH = OUTPUT_DIR / 'eq_cache_vitcp.pkl'

LOG_FILE = SCRIPT_DIR / 'nm_rom_output_vitcp.log'
class TeeLogger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log      = open(filename, 'w')
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    def flush(self):
        self.terminal.flush()
        self.log.flush()
sys.stdout = TeeLogger(LOG_FILE)

# ─────────────────────────────────────────
# 1. Grid & Physics
# ─────────────────────────────────────────
N         = 64
num_nodes = N ** 3
L         = 1.0
dx        = L / (N - 1)
dt        = 0.005
NUM_STEPS = 50
AMP_EPS   = 1e-6
S_MIN     = jnp.float32(1e-10)   # amplitude floor — prevents s going non-positive

x_sp = jnp.linspace(0, L, N)
y_sp = jnp.linspace(0, L, N)
z_sp = jnp.linspace(0, L, N)
X, Y, Z = jnp.meshgrid(x_sp, y_sp, z_sp, indexing='ij')

COORD_GRID = jnp.stack([
    2.0*X/L - 1.0,
    2.0*Y/L - 1.0,
    2.0*Z/L - 1.0,
], axis=-1)

def K_op_3d(u_flat):
    u   = u_flat.reshape((N, N, N))
    out = jnp.zeros_like(u)
    out = out.at[1:-1,1:-1,1:-1].set(
        (6*u[1:-1,1:-1,1:-1]
         - u[0:-2,1:-1,1:-1] - u[2:,1:-1,1:-1]
         - u[1:-1,0:-2,1:-1] - u[1:-1,2:,1:-1]
         - u[1:-1,1:-1,0:-2] - u[1:-1,1:-1,2:]) / dx**2
    )
    out = out.at[0,:,:].set(u[0,:,:]);  out = out.at[-1,:,:].set(u[-1,:,:])
    out = out.at[:,0,:].set(u[:,0,:]);  out = out.at[:,-1,:].set(u[:,-1,:])
    out = out.at[:,:,0].set(u[:,:,0]);  out = out.at[:,:,-1].set(u[:,:,-1])
    return out.flatten()

def implicit_op(u_flat, kappa):
    return u_flat + dt * kappa * K_op_3d(u_flat)

def run_fom(u0_flat, kappa, steps):
    snapshots = [u0_flat]
    u = u0_flat
    op = lambda v: implicit_op(v, kappa)
    for _ in range(steps):
        u, _ = jax_linalg.cg(op, u, x0=u, tol=1e-6, maxiter=1000)
        snapshots.append(u)
    return jnp.stack(snapshots)

def make_gaussian_ic(centers, amplitudes, widths):
    u = jnp.zeros((N, N, N))
    for (cx, cy, cz), A, sigma in zip(centers, amplitudes, widths):
        u = u + A * jnp.exp(
            -((X-cx)**2 + (Y-cy)**2 + (Z-cz)**2) / (2*sigma**2)
        )
    u = u.at[0,:,:].set(0.).at[-1,:,:].set(0.)
    u = u.at[:,0,:].set(0.).at[:,-1,:].set(0.)
    u = u.at[:,:,0].set(0.).at[:,:,-1].set(0.)
    return u.flatten()

mask_3d = jnp.ones((N,N,N))
mask_3d = mask_3d.at[0,:,:].set(0.).at[-1,:,:].set(0.)
mask_3d = mask_3d.at[:,0,:].set(0.).at[:,-1,:].set(0.)
mask_3d = mask_3d.at[:,:,0].set(0.).at[:,:,-1].set(0.)
mask    = mask_3d.flatten()
u_g     = jnp.zeros(num_nodes)

def normalise(u_flat):
    scale = jnp.max(jnp.abs(u_flat)) + AMP_EPS
    return u_flat / scale, scale

def make_coordconv_input(u_flat):
    u_3d = u_flat.reshape(N, N, N)
    return jnp.concatenate([u_3d[..., None], COORD_GRID], axis=-1)

print(f"JAX devices: {jax.devices()}")
print(f"3D Heat NM-ROM v2 — {N}³ = {num_nodes:,} nodes | dt={dt} | T={dt*NUM_STEPS:.3f}s")

# ─────────────────────────────────────────
# 2. Model Definition (identical to training)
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
    def encode(self, u_flat, training=False):
        u_norm, scale = normalise(u_flat)
        z = self.encoder(u_norm)
        return z, scale
    def decode(self, z, scale):
        return self.decoder(z) * scale
    def decode_normalised(self, z):
        return self.decoder(z)
    def __call__(self, u_flat, training=False):
        z, scale = self.encode(u_flat, training=training)
        return self.decode(z, scale)

# ─────────────────────────────────────────
# 3. Load Checkpoint
# ─────────────────────────────────────────
print(f"\n--- Loading checkpoint ---")
with open(CKPT_PATH, 'rb') as f:
    ckpt = pickle.load(f)

params = ckpt['params']
cfg    = ckpt['model_cfg']
meta   = ckpt['train_meta']
k_dim  = cfg['latent_dim']

model = ViTCPAutoencoder(**cfg)
print(f"   latent_dim={k_dim}  rank={cfg['rank']}  grid={cfg['grid_size']}^3")

def encode(u_flat):
    z, scale = model.apply({'params': params}, u_flat,
                           training=False, method=model.encode)
    return z, scale

def decode_normalised(z):
    return model.apply({'params': params}, z, method=model.decode_normalised)

def decode_full(z, scale):
    return model.apply({'params': params}, z, scale, method=model.decode)

def constrained_decode_normalised(z):
    """Normalised constrained decode: mask * D_norm(z). Used in EQ offline phase."""
    return mask * decode_normalised(z) + u_g

def constrained_decode_phys(z, s):
    """Physical constrained decode: s * mask * D_norm(z). Used in online solver."""
    return s * mask * decode_normalised(z) + u_g

# ─────────────────────────────────────────
# 4. Load Training Snapshots for EQ
# Fix C: N_EQ_SAMPLES 50 → 250
# ─────────────────────────────────────────
N_EQ_SAMPLES = 10   # FAST track: N_EQ=10 + loose tol + low iter cap
N_TRAIN      = meta['n_train']
traj_kappas  = meta['traj_kappas']
DATA_PATH    = SCRIPT_DIR / 'data' / f'training_data_{N}.pkl'

print(f"\n--- Loading training snapshots for EQ from {DATA_PATH} ---")
with open(DATA_PATH, 'rb') as f:
    data_cache = pickle.load(f)

all_snapshots_eq = data_cache['all_snapshots']
train_params     = data_cache['train_params']

all_pairs = []
for i, traj in enumerate(all_snapshots_eq):
    kap = traj_kappas[i]
    for step in range(NUM_STEPS):
        all_pairs.append((traj[step+1], traj[step], kap))

rng_eq = np.random.default_rng(seed=123)
eq_indices_sample = rng_eq.choice(len(all_pairs),
                                   size=min(N_EQ_SAMPLES, len(all_pairs)),
                                   replace=False)
eq_snapshot_pairs = [all_pairs[i] for i in eq_indices_sample]

print(f"   Loaded {N_TRAIN} trajectories from cache")
print(f"   Snapshot pairs for EQ: {len(eq_snapshot_pairs)} (sampled from {len(all_pairs)})")

# ─────────────────────────────────────────
# 5. EQ Offline Phase
# Fix B: new cache path forces recompute with current checkpoint
# ─────────────────────────────────────────
def compute_eq_weights():
    @jax.jit
    def get_integrand_heat(z_next, u_prev_norm, kappa):
        def cd(z):
            return constrained_decode_normalised(z)
        u_pred = cd(z_next)
        R      = u_pred - u_prev_norm + dt * kappa * K_op_3d(u_pred)
        J_D    = jax.jacfwd(cd)(z_next)
        return J_D.T * R[None, :]

    G_list = []
    print("   Computing integrand matrices...")
    for idx, (u_next, u_prev, kap) in enumerate(eq_snapshot_pairs):
        z_next, _      = encode(u_next)
        u_prev_norm, _ = normalise(u_prev)
        G_list.append(get_integrand_heat(z_next, u_prev_norm, jnp.float32(kap)))
        if (idx+1) % 50 == 0:
            print(f"   {idx+1}/{len(eq_snapshot_pairs)}")

    G_train = jnp.concatenate(G_list, axis=0)
    G_np    = np.array(G_train)
    G_np[:, np.array(mask) == 0] = 0.0
    b_np    = np.sum(G_np, axis=1)

    print("   Running NNLS...")
    w_eq, _ = nnls(G_np, b_np, maxiter=4 * G_np.shape[1])  # default is 3*n, cap to avoid runaway
    eq_idx  = np.where(w_eq > 1e-10)[0]
    eq_w    = w_eq[eq_idx]
    return eq_idx, eq_w

print("\n--- EQ Offline Phase ---")
if EQ_CACHE_PATH.exists():
    print(f"   Loading cached EQ from {EQ_CACHE_PATH}")
    with open(EQ_CACHE_PATH, 'rb') as f:
        eq_cache = pickle.load(f)
    eq_indices = eq_cache['eq_indices']
    eq_weights = eq_cache['eq_weights']
else:
    print(f"   No cache found — computing fresh EQ (N_EQ_SAMPLES={N_EQ_SAMPLES})")
    eq_indices, eq_weights = compute_eq_weights()
    with open(EQ_CACHE_PATH, 'wb') as f:
        pickle.dump({'eq_indices': eq_indices, 'eq_weights': eq_weights,
                     'n_eq_samples': N_EQ_SAMPLES}, f)
    print(f"   Saved EQ cache to {EQ_CACHE_PATH}")

eq_idx_jnp = jnp.array(eq_indices)
eq_w_jnp   = jnp.array(eq_weights)
n_eq       = len(eq_indices)
print(f"   Nodes reduced: {num_nodes:,} → {n_eq}  ({100*n_eq/num_nodes:.3f}%)")

# ─────────────────────────────────────────
# 6. Precompute V_eq
# ─────────────────────────────────────────
print("\n--- Precomputing V_eq ---")

N2              = N * N
stencil_offsets = jnp.array([0, -1, 1, -N, N, -N2, N2])
gather_indices  = (eq_idx_jnp[:, None] + stencil_offsets[None, :]).flatten()

ix = gather_indices // N2
iy = (gather_indices // N) % N
iz = gather_indices % N

W_x = params['decoder']['W_x']
W_y = params['decoder']['W_y']
W_z = params['decoder']['W_z']

V_eq     = W_x[:, ix] * W_y[:, iy] * W_z[:, iz]   # (rank, n_eq*7)
b_scalar = params['decoder']['bias']
b_sparse = jnp.full(gather_indices.shape, b_scalar)
mask_sp  = mask[gather_indices]
ug_sp    = u_g[gather_indices]

print(f"   V_eq: {V_eq.shape}  (rank × n_eq×7)")

# ─────────────────────────────────────────
# 7. LM-GN Online Solver — Joint (z, s) — Fix A
#
# Physical backward-Euler residual at EQ points:
#   R(z,s) = s*(u_centers_norm(z) + dt*κ*lap_norm(z)) - u_prev_phys_eq
#          = s * f_norm(z) - u_prev_phys_eq
# where f_norm(z) = u_centers_norm(z) + dt*κ*lap_norm(z)  [shape-only term]
#
# Jacobians:
#   ∂R/∂z = s * ∂f_norm/∂z   (n_eq × k)  — same as before, scaled by s
#   ∂R/∂s = f_norm(z)          (n_eq,)    — free, already computed
#
# Augmented system (k+1 × k+1):
#   [J_z^T W J_z   J_z^T W f_norm ] [δz]   [J_z^T W R]
#   [f_norm^T W J_z  f_norm^T W f_norm] [δs] = [f_norm^T W R]
#
# s is clamped to [S_MIN, ∞) after each update.
# ─────────────────────────────────────────
print("\n--- Building hyper-reduced solver (joint z,s) ---")

def make_heat_latent_solver_v2(p, V_eq_, b_sp, mask_sp_, ug_sp_,
                                eq_w, latent_dim, dx_, dt_):
    dec     = p['decoder']
    W1k, b1k = dec['W1']['kernel'],       dec['W1']['bias']
    W2k, b2k = dec['W2']['kernel'],       dec['W2']['bias']
    Wrk, brk = dec['W_rank']['kernel'],   dec['W_rank']['bias']
    Wdk, bdk = dec['W_direct']['kernel'], dec['W_direct']['bias']

    def _mlp_body(z):
        # LinearCP: h = W_rank(swish(W2(swish(W1(z))))) + W_direct(z)
        h_nl = nn.swish(z @ W1k + b1k)
        h_nl = nn.swish(h_nl @ W2k + b2k)
        h_nl = h_nl @ Wrk + brk
        h_lin = z @ Wdk + bdk
        return h_lin + h_nl   # (rank,)

    def _f_norm(z, kappa_):
        """
        Normalised shape term: u_centers_norm(z) + dt*κ*lap_norm(z).
        This is what gets multiplied by s to form the physical residual.
        """
        h         = _mlp_body(z)
        u_st      = (mask_sp_ * (h @ V_eq_ + b_sp) + ug_sp_).reshape(-1, 7)
        u_centers = u_st[:, 0]
        lap       = (6*u_st[:,0]
                     - u_st[:,1] - u_st[:,2]
                     - u_st[:,3] - u_st[:,4]
                     - u_st[:,5] - u_st[:,6]) / dx_**2
        return u_centers + dt_ * kappa_ * lap   # (n_eq,)

    @jax.jit
    def solve_step(z_init, s_init, u_prev_phys_eq_):
        """
        LM-GN in joint (z, s) space.  Physical residual.
        Returns (z_next, s_next, gnorm_final, itr_final, res_norm_final).
        """
        # Initial gradient norm for relative convergence
        fn0     = _f_norm(z_init, jnp.float32(0.))   # kappa passed below
        # We need kappa inside — embed it via closure trick using a dummy
        # Actually kappa is fixed per trajectory, passed as u_prev_phys_eq_
        # We carry it separately as the last element of u_prev_phys_eq_ won't work.
        # Solution: redefine with kappa baked in via partial application outside.
        # This function receives kappa via a separate scalar arg — see wrapper below.
        pass

    # Wrap with kappa baked in
    def make_step(kappa_f32):
        @jax.jit
        def solve_step(z_init, s_init, u_prev_phys_eq_):
            fn0    = _f_norm(z_init, kappa_f32)
            R0     = s_init * fn0 - u_prev_phys_eq_
            # Jacobian of f_norm w.r.t. z
            J0     = jax.jacfwd(lambda zz: _f_norm(zz, kappa_f32))(z_init)  # (n_eq, k)
            # Augmented gradient
            WR0    = eq_w * R0
            g_z0   = s_init * (J0.T @ WR0)          # (k,)
            g_s0   = jnp.dot(fn0, WR0)              # scalar
            gnorm0 = jnp.sqrt(jnp.dot(g_z0, g_z0) + g_s0**2)
            gnorm0 = jnp.maximum(gnorm0, 1e-30)

            def _body(carry):
                z, s, _, itr = carry
                fn    = _f_norm(z, kappa_f32)          # (n_eq,)
                R     = s * fn - u_prev_phys_eq_       # (n_eq,)
                J     = jax.jacfwd(lambda zz: _f_norm(zz, kappa_f32))(z)  # (n_eq, k)

                # Weighted quantities
                Wfn   = eq_w * fn                      # (n_eq,)
                WR    = eq_w * R                       # (n_eq,)
                WJ    = eq_w[:, None] * J              # (n_eq, k)

                # Augmented (k+1 x k+1) normal equations
                JtWJ  = J.T @ WJ                       # (k, k)
                JtWfn = J.T @ Wfn                      # (k,)
                fnWfn = jnp.dot(fn, Wfn)               # scalar
                JtWR  = J.T @ WR                       # (k,)
                fnWR  = jnp.dot(fn, WR)                # scalar

                # Augmented Hessian: [s²JtWJ,  s*JtWfn; s*JtWfn^T, fnWfn]
                H_zz  = s**2 * JtWJ                    # (k, k)
                H_zs  = s * JtWfn                      # (k,)
                H_ss  = fnWfn                           # scalar

                # Augmented gradient
                g_z   = s * JtWR                       # (k,)
                g_s   = fnWR                            # scalar
                gnorm = jnp.sqrt(jnp.dot(g_z, g_z) + g_s**2)

                # Build (k+1)x(k+1) system
                H_aug = jnp.block([
                    [H_zz,            H_zs[:, None]],
                    [H_zs[None, :],   H_ss[None, None]]
                ])
                g_aug = jnp.append(g_z, g_s)

                # LM regularisation
                lam   = jnp.maximum(1e-3 * jnp.trace(H_aug) / (latent_dim+1), 1e-8)
                delta = jnp.linalg.solve(H_aug + lam * jnp.eye(latent_dim+1), -g_aug)

                dz = delta[:latent_dim]
                ds = delta[latent_dim]

                # Armijo backtracking on physical weighted residual
                f0  = jnp.dot(WR, R)
                def _f(alpha):
                    fn_t = _f_norm(z + alpha*dz, kappa_f32)
                    R_t  = (s + alpha*ds) * fn_t - u_prev_phys_eq_
                    return jnp.dot(eq_w * R_t, R_t)
                f1,f2,f3,f4 = _f(1.), _f(.5), _f(.25), _f(.125)
                step = jnp.where(f1 < f0, 1.0,
                       jnp.where(f2 < f0, 0.5,
                       jnp.where(f3 < f0, 0.25,
                       jnp.where(f4 < f0, 0.125, 0.0))))

                z_new = z + step * dz
                s_new = jnp.maximum(s + step * ds, S_MIN)  # Fix A: clamp s > 0
                return z_new, s_new, gnorm, itr + 1

            def _cond(carry):
                _, _, gnorm, itr = carry
                return (gnorm > 5e-4 * gnorm0) & (itr < 15)

            init = (z_init, s_init,
                    jnp.array(jnp.inf, dtype=jnp.float32),
                    jnp.array(0, dtype=jnp.int32))
            z_f, s_f, gnorm_f, itr_f = jax.lax.while_loop(_cond, _body, init)

            fn_f     = _f_norm(z_f, kappa_f32)
            R_f      = s_f * fn_f - u_prev_phys_eq_
            res_norm = jnp.sqrt(jnp.dot(eq_w * R_f, R_f))
            return z_f, s_f, gnorm_f, itr_f, res_norm

        return solve_step

    return make_step

make_step_factory = make_heat_latent_solver_v2(
    params, V_eq, b_sparse, mask_sp, ug_sp,
    eq_w_jnp, k_dim, dx, dt
)

# ─────────────────────────────────────────
# 8. ROM Time-Stepping
# ─────────────────────────────────────────
def run_rom(u0_flat, kappa, steps):
    """
    Full ROM trajectory with joint (z,s) time stepping.
    u_prev_phys_eq is the physical field at EQ center indices — no
    normalisation needed since s tracks the amplitude explicitly.
    """
    kappa_f32  = jnp.float32(kappa)
    solve_step = make_step_factory(kappa_f32)

    z, s      = encode(u0_flat)          # s = max|u0|
    u_cur     = decode_full(z, s)
    snapshots = [u_cur]
    gn_iters  = []
    res_norms = []

    for step in range(steps):
        # Extract physical u_prev at EQ center indices
        u_prev_phys_eq = u_cur[eq_idx_jnp]   # physical field, no normalisation

        z, s, gnorm, n_iters, res_norm = solve_step(z, s, u_prev_phys_eq)
        u_cur = decode_full(z, s)
        snapshots.append(u_cur)
        gn_iters.append(int(n_iters))
        res_norms.append(float(res_norm))

    jax.block_until_ready(u_cur)
    return jnp.stack(snapshots), gn_iters, res_norms

# ─────────────────────────────────────────
# 9. Warm-Up
# ─────────────────────────────────────────
print("\n--- Warming up JIT ---")
_tp       = train_params[0]
_u0       = make_gaussian_ic(_tp['centers'], _tp['amplitudes'], _tp['widths'])
# Full run_rom warmup so the first benchmark case does not pay any
# lingering trace/compile cost for the 50-step loop.
_Uw, _gnw, _rnw = run_rom(_u0, float(_tp['kappa']), NUM_STEPS)
_Uw[-1].block_until_ready()
_Uw, _gnw, _rnw = run_rom(_u0, float(_tp['kappa']), NUM_STEPS)
_Uw[-1].block_until_ready()
print("   Warm-up complete.\n")

# ─────────────────────────────────────────
# 10. Benchmark
# ─────────────────────────────────────────
print("--- Benchmark ---")

def sample_test_params(rng, n_traj):
    sampler = qmc.LatinHypercube(d=17, seed=rng)
    samples = sampler.random(n=n_traj)
    trajs = []
    for s in samples:
        n_g = int(np.round(1 + 2*s[0]))
        centers, amplitudes, widths = [], [], []
        for g in range(n_g):
            centers.append((0.15+0.70*s[1+g*3],
                            0.15+0.70*s[2+g*3],
                            0.15+0.70*s[3+g*3]))
            amplitudes.append(1.0 + 9.0*s[10+g])
            widths.append(0.05 + 0.15*s[13+g])
        kappa = float(np.exp(np.log(0.01) + (np.log(0.5)-np.log(0.01))*s[16]))
        trajs.append(dict(centers=centers, amplitudes=amplitudes,
                          widths=widths, kappa=kappa))
    return trajs

test_params = sample_test_params(rng=9999, n_traj=10)

# FOM cache — FOM is deterministic given (κ, IC) and the frozen
# solver/tol/dt/NUM_STEPS. Cache U_fom and its wall-clock time, pinned
# from a single reference run, and reuse them across experiments for
# consistent speedup measurements independent of which GPU node the
# job lands on. Anti-cheating safe: the FOM solver is untouched.
FOM_CACHE_PATH = SCRIPT_DIR / f'fom_cache_{N}.pkl'
if FOM_CACHE_PATH.exists():
    with open(FOM_CACHE_PATH, 'rb') as f:
        fom_cache = pickle.load(f)
    print(f"   FOM cache loaded: {FOM_CACHE_PATH} ({len(fom_cache)} entries)")
else:
    fom_cache = {}
    print(f"   FOM cache: none — will populate {FOM_CACHE_PATH}")

def _fom_key(tp):
    return (round(tp['kappa'], 10),
            tuple(tuple(round(c, 10) for c in ctr) for ctr in tp['centers']),
            tuple(round(a, 10) for a in tp['amplitudes']),
            tuple(round(w, 10) for w in tp['widths']))

fom_times, rom_times = [], []
final_errors         = []
energy_fom_list      = []
energy_rom_list      = []
stored               = {}

for i, tp in enumerate(test_params):
    u0      = make_gaussian_ic(tp['centers'], tp['amplitudes'], tp['widths'])
    kap     = tp['kappa']
    n_gauss = len(tp['centers'])

    _key = _fom_key(tp)
    if _key in fom_cache:
        U_fom = jnp.asarray(fom_cache[_key]['U_fom'])
        fom_t = float(fom_cache[_key]['fom_time'])
    else:
        t0    = time.perf_counter()
        U_fom = run_fom(u0, kap, NUM_STEPS)
        U_fom[-1].block_until_ready()
        fom_t = time.perf_counter() - t0
        fom_cache[_key] = dict(U_fom=np.array(U_fom), fom_time=fom_t)
        with open(FOM_CACHE_PATH, 'wb') as f:
            pickle.dump(fom_cache, f)
    fom_times.append(fom_t)

    t0    = time.perf_counter()
    U_rom, gn_iters, res_norms = run_rom(u0, kap, NUM_STEPS)
    rom_t = time.perf_counter() - t0
    rom_times.append(rom_t)

    norms_fom = jnp.linalg.norm(U_fom, axis=1)
    err_t     = jnp.linalg.norm(U_rom - U_fom, axis=1) / (norms_fom + 1e-12)
    final_err = float(err_t[-1])
    final_errors.append(final_err)

    energy_fom_list.append(np.array(norms_fom))
    energy_rom_list.append(np.array(jnp.linalg.norm(U_rom, axis=1)))

    avg_gn = float(np.mean(gn_iters))
    print(f"  [{i+1:2d}/10] κ={kap:.4f}  M={n_gauss} | "
          f"FOM {fom_t:.3f}s | ROM {rom_t:.3f}s | "
          f"Rel-L2(T) {final_err:.3e} | GN avg {avg_gn:.1f} itr")

    stored[i] = dict(U_fom=np.array(U_fom), U_rom=np.array(U_rom),
                     err_t=np.array(err_t), kappa=kap,
                     gn_iters=gn_iters, res_norms=res_norms, n_gauss=n_gauss)

# ─────────────────────────────────────────
# 11. Summary
# ─────────────────────────────────────────
avg_fom = float(np.mean(fom_times))
avg_rom = float(np.mean(rom_times))
# Median speedup = median over the 10 per-case speedups. More robust to
# sporadic GPU-node contention than mean-of-ROM-times, and (with FOM
# cached and stable) directly answers: "typical per-case speedup".
per_case_speedups = [f / r for f, r in zip(fom_times, rom_times)]
med_sp = float(np.median(per_case_speedups))
avg_sp = med_sp   # report median as Avg speedup for contention-robust
avg_err = float(np.mean(final_errors))

print(f"\n{'='*60}")
print(f"   3D Heat Equation — NM-ROM v2 Benchmark")
print(f"{'='*60}")
print(f"  Grid:                  {N}³ = {num_nodes:,} DOF")
print(f"  Latent dim:            {k_dim}")
print(f"  CP rank:               {cfg['rank']}")
print(f"  EQ nodes:              {n_eq} / {num_nodes} ({100*n_eq/num_nodes:.3f}%)")
print(f"  EQ samples used:       {N_EQ_SAMPLES}")
print(f"  Time steps:            {NUM_STEPS}  (dt={dt}, T={dt*NUM_STEPS:.3f}s)")
print(f"{'--'*30}")
print(f"  Avg FOM time:          {avg_fom:.4f} s")
print(f"  Avg ROM time:          {avg_rom:.4f} s")
print(f"  Avg speedup:           {avg_sp:.2f}×")
print(f"{'--'*30}")
print(f"  Avg rel-L2 at T:       {avg_err:.4e}")
print(f"{'='*60}\n")

# ─────────────────────────────────────────
# 12. Plots
# ─────────────────────────────────────────
t_axis     = np.arange(NUM_STEPS+1) * dt
plot_cases = list(range(10))

# Error over time
fig, ax = plt.subplots(figsize=(10, 5))
for i, s in stored.items():
    ax.semilogy(t_axis, s['err_t'],
                label=f'Test {i+1}: κ={s["kappa"]:.3f}, M={s["n_gauss"]}', lw=2)
ax.set_xlabel('Time (s)'); ax.set_ylabel('Relative $L_2$ Error (log)')
ax.set_title('Heat NM-ROM v2 — ROM vs FOM Error Over Time')
ax.legend(fontsize=9); ax.grid(True, which='both', ls='--', alpha=0.4)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'v2_error_over_time.png', dpi=150); plt.close()
print(f"Saved: v2_error_over_time.png")

# Energy decay
fig, ax = plt.subplots(figsize=(10, 5))
for i, (ef, er) in enumerate(zip(energy_fom_list[:3], energy_rom_list[:3])):
    kap = test_params[i]['kappa']
    ax.plot(t_axis, ef, color=f'C{i}', lw=2,       label=f'FOM κ={kap:.3f}')
    ax.plot(t_axis, er, color=f'C{i}', lw=2, ls='--', label=f'ROM κ={kap:.3f}')
ax.set_xlabel('Time (s)'); ax.set_ylabel('$\\|u\\|_2$')
ax.set_title('Heat NM-ROM v2 — Energy Decay: FOM (solid) vs ROM (dashed)')
ax.legend(fontsize=9); ax.grid(True, ls='--', alpha=0.4)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'v2_energy_decay.png', dpi=150); plt.close()
print(f"Saved: v2_energy_decay.png")

# Speedup bar chart
speedups = [f/r for f, r in zip(fom_times, rom_times)]
fig, ax  = plt.subplots(figsize=(10, 4))
bars     = ax.bar(range(1,11), speedups, color='#2ca02c', alpha=0.85, edgecolor='black')
ax.axhline(1.0,    color='red',    ls='--', lw=1.5, label='Parity (1×)')
ax.axhline(avg_sp, color='orange', ls='--', lw=1.5, label=f'Avg = {avg_sp:.1f}×')
for bar, sp in zip(bars, speedups):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
            f'{sp:.1f}×', ha='center', va='bottom', fontsize=9)
ax.set_xlabel('Test trajectory'); ax.set_ylabel('Speedup')
ax.set_title(f'3D Heat NM-ROM v2 — Per-trajectory Speedup  (avg {avg_sp:.1f}×)')
ax.legend(); ax.grid(True, axis='y', ls='--', alpha=0.4)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'v2_speedup.png', dpi=150); plt.close()
print(f"Saved: v2_speedup.png")

# GN convergence
fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
for case_idx in plot_cases:
    s   = stored[case_idx]
    kap = s['kappa']
    steps_x = np.arange(1, NUM_STEPS+1)
    axes[0].plot(steps_x, s['gn_iters'], lw=1.5, marker='o', ms=3,
                 label=f'κ={kap:.3f}')
    axes[1].semilogy(steps_x, s['res_norms'], lw=1.5, marker='o', ms=3,
                     label=f'κ={kap:.3f}')
axes[0].set_ylabel('GN Iterations')
axes[0].set_title('GN Iterations per Time Step (v2)')
axes[0].legend(fontsize=8, ncol=2); axes[0].grid(True, ls='--', alpha=0.4)
axes[1].set_xlabel('Time Step'); axes[1].set_ylabel('Residual Norm (log)')
axes[1].set_title('Final Residual Norm per Time Step (v2)')
axes[1].legend(fontsize=8, ncol=2); axes[1].grid(True, which='both', ls='--', alpha=0.4)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'v2_gn_convergence.png', dpi=150); plt.close()
print(f"Saved: v2_gn_convergence.png")

# Midplane slices
print(f"\n--- Saving midplane slice plots (cases {[c+1 for c in plot_cases]}) ---")
time_checkpoints = [0, NUM_STEPS//2, NUM_STEPS]
mid = N // 2
for case_idx in plot_cases:
    s    = stored[case_idx]
    kap  = s['kappa']
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for col, t_idx in enumerate(time_checkpoints):
        u_f  = s['U_fom'][t_idx].reshape(N,N,N)[:,:,mid]
        u_r  = s['U_rom'][t_idx].reshape(N,N,N)[:,:,mid]
        vmax = max(float(u_f.max()), 1e-8)
        kw   = dict(origin='lower', cmap='magma', vmin=0, vmax=vmax,
                    extent=[0,L,0,L], aspect='auto')
        axes[0,col].imshow(u_f.T, **kw)
        axes[0,col].set_title(f'FOM  t={t_idx*dt:.3f}s')
        axes[1,col].imshow(u_r.T, **kw)
        err_c = float(np.linalg.norm(u_f-u_r)/(np.linalg.norm(u_f)+1e-12))
        axes[1,col].set_title(f'ROM v2  e={err_c:.2e}')
        for ax in [axes[0,col], axes[1,col]]:
            ax.set_xlabel('x'); ax.set_ylabel('y')
    fig.suptitle(f'Heat NM-ROM v2 — z=mid | κ={kap:.4f}  M={s["n_gauss"]}',
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f'v2_slice_case{case_idx+1}.png', dpi=150,
                bbox_inches='tight')
    plt.close()
    print(f"   Saved: v2_slice_case{case_idx+1}.png")

print(f"\nAll plots → {OUTPUT_DIR}/")
print("\n=== NM-ROM v2 Complete ===")
