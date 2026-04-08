"""
nmrom_scalable.py  (updated for new AE)
----------------------------------------
NM-ROM for 3D Poisson using the fixed ScalableAutoencoder:
  - GroupNorm + ResBlock + CoordConv + MultiHeadAttentionPooling encoder
  - SeparableDecoder with z_proj skip connection
  - Per-sample normalise: encode returns (z, scale), decode_normalised returns [-1,1]
  - Pure sin basis data, no k²-normalization
  - EQ operates in normalised space
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import jax.scipy.sparse.linalg as jax_linalg

# ── GPU check ──
print(f"JAX devices: {jax.devices()}")
print(f"JAX default backend: {jax.default_backend()}")
import numpy as np
from scipy.optimize import nnls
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
CKPT_PATH  = SCRIPT_DIR / 'checkpoint.pkl'
OUTPUT_DIR = SCRIPT_DIR / 'plots'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = SCRIPT_DIR / 'nmrom.log'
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
# 1. Grid & Physics
# ─────────────────────────────────────────
N         = 32
num_nodes = N ** 3
L         = 1.0
dx        = L / (N - 1)

x_sp = jnp.linspace(0, L, N)
y_sp = jnp.linspace(0, L, N)
z_sp = jnp.linspace(0, L, N)
X, Y, Z = jnp.meshgrid(x_sp, y_sp, z_sp, indexing='ij')

def K_op_3d(u_flat):
    u   = u_flat.reshape((N, N, N))
    out = jnp.zeros_like(u)
    out = out.at[1:-1,1:-1,1:-1].set(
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

def get_analytical_solution_3d(k1, k2, k3):
    c = 10.0 / ((k1**2 + k2**2 + k3**2) * jnp.pi**2)
    return (c * jnp.sin(k1*jnp.pi*X)
              * jnp.sin(k2*jnp.pi*Y)
              * jnp.sin(k3*jnp.pi*Z)).flatten()

def get_phys_scale(k1, k2, k3):
    """Physical amplitude of the Poisson solution: 10/((k1²+k2²+k3²)π²).
    The decoder outputs normalised sin shapes in [-1,1].
    The actual solution is phys_scale * sin_shape."""
    return 10.0 / ((k1**2 + k2**2 + k3**2) * jnp.pi**2)

def get_sin_basis(k1, k2, k3):
    return (jnp.sin(k1 * jnp.pi * X)
          * jnp.sin(k2 * jnp.pi * Y)
          * jnp.sin(k3 * jnp.pi * Z)).flatten()

def full_order_fem_solver_3d(F_vec, u_guess=None):
    if u_guess is None:
        u_guess = jnp.zeros(num_nodes)
    u, _ = jax_linalg.cg(K_op_3d, F_vec, x0=u_guess, tol=1e-6, maxiter=2000)
    return u

# Boundary mask
mask_3d = jnp.ones((N, N, N))
mask_3d = mask_3d.at[0,:,:].set(0.).at[-1,:,:].set(0.)
mask_3d = mask_3d.at[:,0,:].set(0.).at[:,-1,:].set(0.)
mask_3d = mask_3d.at[:,:,0].set(0.).at[:,:,-1].set(0.)
mask    = mask_3d.flatten()
u_g     = jnp.zeros(num_nodes)

print(f"3D Domain: {N}³ = {num_nodes:,} nodes")
print(f"Interior : {int(mask.sum()):,}  |  Boundary: {num_nodes - int(mask.sum()):,}")

# ─────────────────────────────────────────
# 2. Model Definition  (must match training AE exactly)
# ─────────────────────────────────────────
AMP_EPS = 1e-6

def normalise(u_flat):
    scale = jnp.max(jnp.abs(u_flat)) + AMP_EPS
    return u_flat / scale, scale

COORD_GRID = jnp.stack([
    2.0 * X / L - 1.0, 2.0 * Y / L - 1.0, 2.0 * Z / L - 1.0,
], axis=-1)

def make_coordconv_input(u_flat):
    u_3d = u_flat.reshape(N, N, N)
    return jnp.concatenate([u_3d[..., None], COORD_GRID], axis=-1)


class ResBlock3D(nn.Module):
    out_feats: int; num_groups: int = 8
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
    latent_dim: int; n_heads: int = 4
    @nn.compact
    def __call__(self, feat_map):
        C = feat_map.shape[-1]; tokens = feat_map.reshape(-1, C)
        tokens = nn.Dense(self.latent_dim)(tokens)
        queries = self.param('queries', nn.initializers.normal(0.02),
                             (self.n_heads, self.latent_dim))
        scale = jnp.sqrt(jnp.float32(self.latent_dim))
        scores = jnp.einsum('hd,td->ht', queries, tokens) / scale
        weights = jax.nn.softmax(scores, axis=-1)
        heads = jnp.einsum('ht,td->hd', weights, tokens)
        return nn.Dense(self.latent_dim)(heads.flatten())

class Conv3DEncoder(nn.Module):
    latent_dim: int; features: Sequence[int] = (32, 64, 128)
    pool_size: int = 4; dropout_rate: float = 0.1
    num_groups: int = 8; n_heads: int = 4
    @nn.compact
    def __call__(self, x, training: bool = False):
        h = x
        for feat in self.features:
            h = nn.Conv(feat, (3,3,3), strides=(2,2,2), padding='SAME')(h)
            h = nn.GroupNorm(num_groups=self.num_groups)(h)
            h = nn.leaky_relu(h, negative_slope=0.2)
            h = ResBlock3D(feat, num_groups=self.num_groups)(h, training)
            h = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(h)
        H, W, D, C = h.shape
        if H != self.pool_size:
            h = jax.image.resize(h, (self.pool_size, self.pool_size, self.pool_size, C), method='linear')
        return MultiHeadAttentionPooling(self.latent_dim, n_heads=self.n_heads)(h)

class SeparableDecoder(nn.Module):
    latent_dim: int; rank: int = 256; grid_size: int = 32
    hidden_dims: Sequence[int] = (256, 512)
    def setup(self):
        self.hidden_layers = [nn.Dense(d) for d in self.hidden_dims]
        self.to_rank = nn.Dense(self.rank)
        self.z_proj  = nn.Dense(self.hidden_dims[-1])
        init = nn.initializers.normal(0.01); Ng = self.grid_size
        self.W_x = self.param('W_x', init, (self.rank, Ng))
        self.W_y = self.param('W_y', init, (self.rank, Ng))
        self.W_z = self.param('W_z', init, (self.rank, Ng))
        self.bias = self.param('bias', nn.initializers.zeros, ())
    def _mlp_body(self, z):
        h = z
        for layer in self.hidden_layers: h = nn.swish(layer(h))
        return self.to_rank(h + self.z_proj(z))
    def __call__(self, z):
        h = self._mlp_body(z)
        u_3d = jnp.einsum('r,ri,rj,rk->ijk', h, self.W_x, self.W_y, self.W_z)
        return u_3d.flatten() + self.bias

class ScalableAutoencoder(nn.Module):
    latent_dim: int; rank: int = 256; grid_size: int = 32
    conv_features: Sequence[int] = (32, 64, 128)
    hidden_dims: Sequence[int] = (256, 512)
    def setup(self):
        self.encoder = Conv3DEncoder(latent_dim=self.latent_dim, features=self.conv_features)
        self.decoder = SeparableDecoder(latent_dim=self.latent_dim, rank=self.rank,
                                        grid_size=self.grid_size, hidden_dims=self.hidden_dims)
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
# 3. Load Checkpoint
# ─────────────────────────────────────────
print(f"\n--- Loading checkpoint from {CKPT_PATH} ---")
with open(CKPT_PATH, 'rb') as f:
    ckpt = pickle.load(f)

params = ckpt['params']
cfg    = ckpt['model_cfg']
k_dim  = cfg['latent_dim']

model = ScalableAutoencoder(**cfg)
print(f"   Latent dim : {k_dim}")
print(f"   CP rank    : {cfg['rank']}")
print(f"   Grid size  : {cfg['grid_size']}")

# ── Convenience wrappers ─────────────────
def encode(u_flat):
    return model.apply({'params': params}, u_flat, training=False, method=model.encode)

def encode_z_only(u_flat):
    z, _ = encode(u_flat); return z

def decode_normalised(z):
    return model.apply({'params': params}, z, method=model.decode_normalised)

def constrained_decode_normalised(z):
    return mask * decode_normalised(z) + u_g

# ─────────────────────────────────────────
# 4. Rebuild Training Snapshots (pure sin basis, same split as AE)
# ─────────────────────────────────────────
print("\n--- Rebuilding training snapshots (pure sin basis) ---")
all_ks = [(k1,k2,k3) for k1 in range(1,6) for k2 in range(1,6) for k3 in range(1,6)]
_rng_split = np.random.RandomState(42)
_perm = _rng_split.permutation(len(all_ks))
train_ks = [all_ks[i] for i in _perm[:100]]

U_train = jnp.stack([get_sin_basis(*k) for k in train_ks])
print(f"   Shape: {U_train.shape}  ({len(train_ks)} snapshots)")

# ─────────────────────────────────────────────────────────────────────
# 5. Empirical Quadrature — Offline Phase (normalised space)
#
# For each snapshot: encode → (z, scale), then F_norm = F / scale
# EQ integrand: G = J_D^T * R  where R = K*decode_norm(z) - F_norm
# ─────────────────────────────────────────────────────────────────────
print("\n--- Empirical Quadrature: Offline Phase ---")

@jax.jit
def get_integrand(lat_val, F_norm):
    R_full = K_op_3d(constrained_decode_normalised(lat_val)) - F_norm
    J_D    = jax.jacfwd(constrained_decode_normalised)(lat_val)
    return J_D.T * R_full[None, :]

G_list = []
print("   Computing integrand matrices...")
for i, (k1,k2,k3) in enumerate(train_ks):
    z_i, _ = encode(U_train[i])
    phys_sc = get_phys_scale(k1, k2, k3)
    F_norm = get_F_3d(k1, k2, k3) / phys_sc  # normalise F by physical amplitude
    G_list.append(get_integrand(z_i, F_norm))
    if (i+1) % 25 == 0:
        print(f"   {i+1}/{len(train_ks)} integrands done")

G_train    = jnp.concatenate(G_list, axis=0)
G_train_np = np.array(G_train)
G_train_np[:, np.array(mask) == 0] = 0.0
b_train_np = np.sum(G_train_np, axis=1)

print(f"   G matrix shape: {G_train_np.shape}")
print(f"   G Frobenius norm: {np.linalg.norm(G_train_np):.4e}")
print(f"   b norm: {np.linalg.norm(b_train_np):.4e}")
print(f"   G max abs: {np.abs(G_train_np).max():.4e}")
print(f"   Non-zero cols in G: {np.sum(np.any(G_train_np != 0, axis=0))}")

print("   Running NNLS...")
w_eq, nnls_res = nnls(G_train_np, b_train_np)
print(f"   NNLS residual: {nnls_res:.4e}")
print(f"   w_eq: max={w_eq.max():.4e}, nonzero(>1e-10)={np.sum(w_eq > 1e-10)}, nonzero(>1e-14)={np.sum(w_eq > 1e-14)}")

# Use a looser threshold to capture more EQ points
eq_indices     = np.where(w_eq > 1e-14)[0]
eq_weights_np  = w_eq[eq_indices]

# If too few points, fall back to interior mask indices
MIN_EQ_POINTS = 500
if len(eq_indices) < MIN_EQ_POINTS:
    print(f"   WARNING: Only {len(eq_indices)} EQ points — too few. Falling back to top-{MIN_EQ_POINTS} by weight.")
    top_idx = np.argsort(w_eq)[::-1][:MIN_EQ_POINTS]
    eq_indices = np.sort(top_idx[w_eq[top_idx] > 0])  # only keep nonzero
    if len(eq_indices) < MIN_EQ_POINTS:
        # Use interior points with largest G column norms as fallback
        col_norms = np.linalg.norm(G_train_np, axis=0)
        interior_idx = np.where(np.array(mask) > 0)[0]
        sorted_by_norm = interior_idx[np.argsort(col_norms[interior_idx])[::-1]]
        eq_indices = sorted_by_norm[:MIN_EQ_POINTS]
        eq_weights_np = np.ones(len(eq_indices))  # uniform weights as fallback
        print(f"   Using top-{len(eq_indices)} interior points by G column norm (uniform weights).")
    else:
        eq_weights_np = w_eq[eq_indices]

eq_indices_jnp  = jnp.array(eq_indices)
eq_weights_jnp  = jnp.array(eq_weights_np)
num_eq_points   = len(eq_indices)

print(f"   Nodes reduced: {num_nodes:,} → {num_eq_points}  "
      f"({100*num_eq_points/num_nodes:.3f}%)")

# ─────────────────────────────────────────────────────────────────────
# 6. Precompute V_eq
# ─────────────────────────────────────────────────────────────────────
print("\n--- Precomputing V_eq (separable sparse factors) ---")

N2              = N * N
stencil_offsets = jnp.array([0, -1, 1, -N, N, -N2, N2])
gather_indices  = (eq_indices_jnp[:, None] + stencil_offsets[None, :]).flatten()

ix = gather_indices // N2
iy = (gather_indices // N) % N
iz = gather_indices % N

W_x = params['decoder']['W_x']
W_y = params['decoder']['W_y']
W_z = params['decoder']['W_z']

V_eq     = W_x[:, ix] * W_y[:, iy] * W_z[:, iz]
b_scalar = params['decoder']['bias']
b_sparse = jnp.full(gather_indices.shape, b_scalar)

mask_sparse = mask[gather_indices]
u_g_sparse  = u_g[gather_indices]

print(f"   V_eq shape : {V_eq.shape}   (rank × num_eq*7)")
print(f"   EQ points  : {num_eq_points}")

# ─────────────────────────────────────────────────────────────────────
# 7. Hyper-Reduced Online Solver (normalised space, with z_proj skip)
# ─────────────────────────────────────────────────────────────────────
print("\n--- Building hyper-reduced solver ---")

def make_latent_solver(p, V_eq_, b_sp, mask_sp, ug_sp, eq_w, latent_dim):
    dec = p['decoder']
    W0, b0 = dec['hidden_layers_0']['kernel'], dec['hidden_layers_0']['bias']
    W1, b1 = dec['hidden_layers_1']['kernel'], dec['hidden_layers_1']['bias']
    Wr, br = dec['to_rank']['kernel'],         dec['to_rank']['bias']
    Wz, bz = dec['z_proj']['kernel'],          dec['z_proj']['bias']

    def _mlp_body(lat):
        h = nn.swish(lat @ W0 + b0)
        h = nn.swish(h   @ W1 + b1)
        return (h + (lat @ Wz + bz)) @ Wr + br

    def _res_fn(lat, F_eq):
        h = _mlp_body(lat)
        u_stencil = (mask_sp * (h @ V_eq_ + b_sp) + ug_sp).reshape((-1, 7))
        R = (6 * u_stencil[:, 0]
             - u_stencil[:, 1] - u_stencil[:, 2]
             - u_stencil[:, 3] - u_stencil[:, 4]
             - u_stencil[:, 5] - u_stencil[:, 6]) / dx**2 - F_eq
        return R

    @jax.jit
    def solve(lat_init, F_eq):
        def _body(carry):
            lat, _, itr = carry
            R  = _res_fn(lat, F_eq)
            J  = jax.jacfwd(lambda l: _res_fn(l, F_eq))(lat)
            WJ   = eq_w[:, None] * J
            JtWJ = J.T @ WJ
            JtWr = J.T @ (eq_w * R)
            lam = jnp.maximum(1e-3 * jnp.trace(JtWJ) / latent_dim, 1e-8)
            dz  = jnp.linalg.solve(JtWJ + lam * jnp.eye(latent_dim), -JtWr)
            f0 = jnp.dot(eq_w * R, R)
            def _f(alpha):
                Rt = _res_fn(lat + alpha * dz, F_eq)
                return jnp.dot(eq_w * Rt, Rt)
            f1, f2, f3, f4 = _f(1.), _f(.5), _f(.25), _f(.125)
            step = jnp.where(f1 < f0, 1.0,
                   jnp.where(f2 < f0, 0.5,
                   jnp.where(f3 < f0, 0.25, 0.125)))
            return lat + step * dz, jnp.linalg.norm(JtWr), itr + 1
        def _cond(carry):
            _, gnorm, itr = carry
            return jnp.logical_and(gnorm > 1e-8, itr < 30)
        init = (lat_init, jnp.array(jnp.inf, dtype=jnp.float32), jnp.array(0, dtype=jnp.int32))
        return jax.lax.while_loop(_cond, _body, init)
    return solve

latent_solve = make_latent_solver(
    params, V_eq, b_sparse, mask_sparse, u_g_sparse, eq_weights_jnp, k_dim)

def fast_eq_latent_poisson_solver(lat_init, F_vec, phys_scale):
    """Solve in normalised space, then rescale output.
    
    The decoder outputs normalised sin-basis shapes in [-1,1].
    The actual Poisson solution is: u = phys_scale * sin_shape
    where phys_scale = 10/((k1²+k2²+k3²)π²).
    
    So the PDE in normalised space is:
      K · (phys_scale * decode_norm(z)) = F
      → K · decode_norm(z) = F / phys_scale
    """
    F_eq  = (F_vec / phys_scale)[eq_indices_jnp]
    lat_f, res_f, n_iters = latent_solve(lat_init, F_eq)
    u_final = constrained_decode_normalised(lat_f) * phys_scale
    return lat_f, u_final, res_f, n_iters

# ─────────────────────────────────────────
# 8. Warm-up & Latent Init
# ─────────────────────────────────────────
print("\n--- Precomputing encoded latent codes for 5-NN init ---")
Z_train_encoded = [encode_z_only(U_train[i]) for i in range(len(train_ks))]
print(f"   Encoded {len(Z_train_encoded)} latent codes.")

def latent_init_5nn(k1, k2, k3):
    dists    = [(k1-a)**2 + (k2-b)**2 + (k3-c)**2 for a,b,c in train_ks]
    sorted_i = np.argsort(dists)
    nn_idx   = sorted_i[:5]
    nn_dists = [np.sqrt(dists[j]) + 1e-12 for j in nn_idx]
    weights  = np.array([1.0 / d for d in nn_dists])
    weights /= weights.sum()
    return sum(w * Z_train_encoded[j] for w, j in zip(weights, nn_idx))

print("\n--- Warming up JAX compilers ---")
_F_wm = get_F_3d(2, 2, 2)
_ps_wm = get_phys_scale(2, 2, 2)
full_order_fem_solver_3d(_F_wm).block_until_ready()
_lat_wm = latent_init_5nn(2, 2, 2)
for _ in range(2):
    _, _u_wm, _, _ = fast_eq_latent_poisson_solver(_lat_wm, _F_wm, _ps_wm)
jax.block_until_ready(_u_wm)
print("   Warm-up complete.\n")

# ─────────────────────────────────────────
# 9. Benchmark (seen cases)
# ─────────────────────────────────────────
print("--- Benchmark (seen training cases) ---")

test_ks = [
    (1,1,1), (2,2,2), (3,3,3), (4,4,4),
    (1,2,3), (2,3,4), (3,4,1), (5,5,5),
    (1,2,5), (3,5,2), (1,1,2), (2,2,3), (3,3,4), (1,2,2),
]

fom_times, rom_times = [], []
rom_vs_fom_errors, fom_vs_exact_errors, rom_vs_exact_errors = [], [], []
stored = {}
n_test = len(test_ks)

for i, (k1,k2,k3) in enumerate(test_ks):
    F_test = get_F_3d(k1, k2, k3)
    phys_sc = get_phys_scale(k1, k2, k3)

    t0 = time.perf_counter()
    u_fom = full_order_fem_solver_3d(F_test).block_until_ready()
    fom_t = time.perf_counter() - t0; fom_times.append(fom_t)

    lat_init = latent_init_5nn(k1, k2, k3)

    t0 = time.perf_counter()
    lat_f, u_rom, gn_res, n_iters = fast_eq_latent_poisson_solver(lat_init, F_test, phys_sc)
    jax.block_until_ready(u_rom)
    rom_t = time.perf_counter() - t0; rom_times.append(rom_t)

    u_exact    = get_analytical_solution_3d(k1, k2, k3)
    norm_fom   = float(jnp.linalg.norm(u_fom))
    norm_exact = float(jnp.linalg.norm(u_exact))
    err_rf = float(jnp.linalg.norm(u_rom - u_fom)   / norm_fom)
    err_fe = float(jnp.linalg.norm(u_fom - u_exact) / norm_exact)
    err_re = float(jnp.linalg.norm(u_rom - u_exact) / norm_exact)
    rom_vs_fom_errors.append(err_rf)
    fom_vs_exact_errors.append(err_fe)
    rom_vs_exact_errors.append(err_re)

    print(f"  [{i+1:2d}/{n_test}] k=({k1},{k2},{k3}) | "
          f"FOM {fom_t:.4f}s | ROM {rom_t:.4f}s | "
          f"ROM-FOM {err_rf:.3e} | ROM-exact {err_re:.3e} | GN itr {int(n_iters)}")
    stored[i] = dict(u_fom=np.asarray(u_fom), u_rom=np.asarray(u_rom),
                     u_exact=np.asarray(u_exact), k=(k1,k2,k3))

# ─────────────────────────────────────────
# 10. Summary
# ─────────────────────────────────────────
avg_fom_t   = float(np.mean(fom_times))
avg_rom_t   = float(np.mean(rom_times))
avg_speedup = avg_fom_t / avg_rom_t if avg_rom_t > 0 else 0
avg_err_rf  = float(np.mean(rom_vs_fom_errors))
avg_err_fe  = float(np.mean(fom_vs_exact_errors))
avg_err_re  = float(np.mean(rom_vs_exact_errors))

print(f"\n{'='*60}")
print(f"   3D Poisson — EQ-ROM Benchmark (pure sin basis AE)")
print(f"{'='*60}")
print(f"  Grid:                  {N}³ = {num_nodes:,} DOF")
print(f"  Latent dim:            {k_dim}")
print(f"  CP rank:               {cfg['rank']}")
print(f"  EQ nodes:              {num_eq_points} / {num_nodes} ({100*num_eq_points/num_nodes:.3f}%)")
print(f"{'--'*30}")
print(f"  Avg FOM time:          {avg_fom_t:.5f} s")
print(f"  Avg ROM time:          {avg_rom_t:.5f} s")
print(f"  Avg speedup:           {avg_speedup:.2f}×")
print(f"{'--'*30}")
print(f"  ROM vs FOM:            {avg_err_rf:.4e}")
print(f"  FOM vs analytical:     {avg_err_fe:.4e}")
print(f"  ROM vs analytical:     {avg_err_re:.4e}")
print(f"{'='*60}\n")

# ─────────────────────────────────────────
# 11. Plots
# ─────────────────────────────────────────
test_labels = [f"({k[0]},{k[1]},{k[2]})" for k in test_ks]
x_pos       = np.arange(n_test)

fig, ax = plt.subplots(figsize=(13, 5))
ax.bar(x_pos - 0.2, rom_vs_exact_errors, width=0.4, color='#1f77b4', label='ROM vs Analytical')
ax.bar(x_pos + 0.2, fom_vs_exact_errors, width=0.4, color='#2ca02c', alpha=0.7, label='FOM vs Analytical')
ax.set_title('EQ-ROM — Relative $L_2$ Error vs Analytical', fontsize=13)
ax.set_xlabel('$(k_1, k_2, k_3)$'); ax.set_ylabel('Relative $L_2$ Error')
ax.set_xticks(x_pos); ax.set_xticklabels(test_labels, rotation=45, ha='right')
ax.set_yscale('log'); ax.legend(); ax.grid(True, which='both', ls='--', alpha=0.5, axis='y')
plt.tight_layout(); plt.savefig(OUTPUT_DIR / 'benchmark_error.png', dpi=150); plt.close()
print(f"Saved: {OUTPUT_DIR / 'benchmark_error.png'}")

fig, ax = plt.subplots(figsize=(13, 5))
ax.bar(x_pos - 0.2, fom_times, width=0.4, color='#d62728', label='FOM (CG)')
ax.bar(x_pos + 0.2, rom_times, width=0.4, color='#1f77b4', label='EQ-ROM')
ax.set_title(f'EQ-ROM — Solve Time  (avg speedup {avg_speedup:.1f}×)', fontsize=13)
ax.set_xlabel('$(k_1, k_2, k_3)$'); ax.set_ylabel('Time (s)')
ax.set_xticks(x_pos); ax.set_xticklabels(test_labels, rotation=45, ha='right')
ax.legend(); ax.grid(True, axis='y', ls='--', alpha=0.5)
plt.tight_layout(); plt.savefig(OUTPUT_DIR / 'benchmark_time.png', dpi=150); plt.close()
print(f"Saved: {OUTPUT_DIR / 'benchmark_time.png'}")

speedups = [f / r for f, r in zip(fom_times, rom_times)]
fig, ax = plt.subplots(figsize=(13, 4))
bars = ax.bar(x_pos, speedups, width=0.6, color='#9467bd', alpha=0.85, edgecolor='black')
ax.axhline(1.0, color='red', ls='--', lw=1.5, label='Parity (1×)')
ax.axhline(avg_speedup, color='orange', ls='--', lw=1.5, label=f'Average = {avg_speedup:.1f}×')
for bar, sp in zip(bars, speedups):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05, f'{sp:.1f}×', ha='center', va='bottom', fontsize=9)
ax.set_title('EQ-ROM — Per-test Speedup', fontsize=13)
ax.set_xlabel('$(k_1, k_2, k_3)$'); ax.set_ylabel('Speedup Factor')
ax.set_xticks(x_pos); ax.set_xticklabels(test_labels, rotation=45, ha='right')
ax.set_ylim(0, max(speedups)*1.2); ax.legend(); ax.grid(True, axis='y', ls='--', alpha=0.5)
plt.tight_layout(); plt.savefig(OUTPUT_DIR / 'benchmark_speedup.png', dpi=150); plt.close()
print(f"Saved: {OUTPUT_DIR / 'benchmark_speedup.png'}")

mid = N // 2
fig, axes = plt.subplots(n_test, 4, figsize=(16, 3*n_test))
for idx in sorted(stored):
    s = stored[idx]; k1,k2,k3 = s['k']
    sl_fom = s['u_fom'].reshape(N,N,N)[:,:,mid]
    sl_rom = s['u_rom'].reshape(N,N,N)[:,:,mid]
    sl_ex  = s['u_exact'].reshape(N,N,N)[:,:,mid]
    vmin = min(sl_fom.min(), sl_rom.min(), sl_ex.min())
    vmax = max(sl_fom.max(), sl_rom.max(), sl_ex.max())
    kw = dict(origin='lower', aspect='auto', cmap='viridis', vmin=vmin, vmax=vmax, extent=[0,L,0,L])
    axes[idx,0].imshow(sl_fom.T, **kw)
    axes[idx,0].set_ylabel(f'k=({k1},{k2},{k3})', fontsize=10, fontweight='bold')
    axes[idx,1].imshow(sl_rom.T, **kw)
    axes[idx,2].imshow(sl_ex.T, **kw)
    err = np.abs(sl_rom - sl_ex)
    axes[idx,3].imshow(err.T, origin='lower', aspect='auto', cmap='hot', extent=[0,L,0,L])
    if idx == 0:
        for col, t in enumerate(['FOM','EQ-ROM','Analytical','|ROM-Analytical|']):
            axes[idx,col].set_title(t, fontsize=12)
    for col in range(4):
        if idx < n_test-1: axes[idx,col].set_xticklabels([])
        axes[idx,col].set_yticklabels([])
fig.suptitle('EQ-ROM — All Test Cases (z-midplane)', fontsize=16, fontweight='bold', y=1.0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'combined_slices_all.png', dpi=150, bbox_inches='tight'); plt.close()
print(f"Saved: {OUTPUT_DIR / 'combined_slices_all.png'}")

print("\n=== Scalable EQ-ROM Complete ===")