"""
fixed.py — READ-ONLY.

FOM solver, validation data loader, and metric for the Heat-2D
autoresearch experiment. The agent must not modify this file.

All hyperparameters of the physics problem (dt, T, kappa range, grid, BCs)
are frozen here. Any knob related to the ROM or training lives in
experiment.py.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg as jax_cg


# =====================================================================
# Frozen physics + integration constants
# =====================================================================
N_DEFAULT   = 64
L           = 1.0
DT          = 5e-3
N_STEPS     = 50                # T = DT * N_STEPS = 0.25
CG_TOL      = 1e-6
CG_MAX_ITER = 1000

UPSTREAM_DATA_64 = Path(
    '/cluster/tufts/paralab/tawal01/NMROM-Apr8/Heat2D/data/training_data_2d_64.pkl'
)

AMP_EPS = 1e-6


# =====================================================================
# Operators (parameterised by grid side N)
# =====================================================================
def make_fom_ops(N: int):
    """Return (K_op, implicit_op, mask, u_g) for a given grid side."""
    dx = L / (N - 1)
    num_nodes = N * N

    def K_op(u_flat):
        u   = u_flat.reshape((N, N))
        out = jnp.zeros_like(u)
        out = out.at[1:-1, 1:-1].set(
            (4 * u[1:-1, 1:-1]
             - u[0:-2, 1:-1] - u[2:, 1:-1]
             - u[1:-1, 0:-2] - u[1:-1, 2:]) / dx**2
        )
        out = out.at[0, :].set(u[0, :]);  out = out.at[-1, :].set(u[-1, :])
        out = out.at[:, 0].set(u[:, 0]);  out = out.at[:, -1].set(u[:, -1])
        return out.flatten()

    def implicit_op(u_flat, kappa):
        return u_flat + DT * kappa * K_op(u_flat)

    mask_2d = jnp.ones((N, N))
    mask_2d = mask_2d.at[0, :].set(0.).at[-1, :].set(0.)
    mask_2d = mask_2d.at[:, 0].set(0.).at[:, -1].set(0.)
    mask    = mask_2d.flatten()
    u_g     = jnp.zeros(num_nodes)

    return K_op, implicit_op, mask, u_g


def run_fom(u0_flat, kappa, N, n_steps=N_STEPS):
    """Full-order reference rollout. Returns (n_steps+1, N*N)."""
    _, implicit_op, _, _ = make_fom_ops(N)
    snapshots = [u0_flat]
    u = u0_flat
    op = lambda v: implicit_op(v, float(kappa))
    for _ in range(n_steps):
        u, _ = jax_cg(op, u, x0=u, tol=CG_TOL, maxiter=CG_MAX_ITER)
        snapshots.append(u)
    return jnp.stack(snapshots)


# =====================================================================
# Validation data loader
# =====================================================================
@dataclass
class ValTrajectory:
    u0: np.ndarray          # (N*N,) initial condition
    kappa: float            # diffusivity
    final_fom: np.ndarray   # (N*N,) FOM at T
    full_traj: np.ndarray   # (n_steps+1, N*N) cached FOM trajectory, if present


def load_val_trajectories(N: int, n_test: int = 10) -> list[ValTrajectory]:
    """Load the first n_test held-out validation trajectories from the
    upstream Heat-2D pickle. Only N=64 is supported at load time; for other
    resolutions, the agent must produce a compatible pickle itself (but
    this function will still refuse any N for which no pickle exists)."""
    if N != 64:
        raise NotImplementedError(
            f'fixed.py ships only N=64 validation trajectories. '
            f'For N={N} you must generate a compatible pickle outside '
            f'this module and load it there. fixed.py will not help.')
    if not UPSTREAM_DATA_64.exists():
        raise FileNotFoundError(f'Missing upstream data: {UPSTREAM_DATA_64}')

    with open(UPSTREAM_DATA_64, 'rb') as f:
        payload = pickle.load(f)
    val_snaps  = payload['val_snapshots']
    val_params = payload['val_params']
    assert len(val_snaps) >= n_test, f'need >= {n_test} val trajectories'

    out = []
    for i in range(n_test):
        traj = np.asarray(val_snaps[i], dtype=np.float32)  # (n_steps+1, N*N)
        u0   = traj[0]
        final_fom = traj[-1]
        kappa = float(val_params[i]['kappa'])
        out.append(ValTrajectory(
            u0=u0, kappa=kappa,
            final_fom=final_fom, full_traj=traj))
    return out


# =====================================================================
# Metric (the ONLY metric for val_rel_l2)
# =====================================================================
def rel_l2_final(u_rom_final: np.ndarray, u_fom_final: np.ndarray) -> float:
    """Relative L2 at final time. Lower is better."""
    diff = np.asarray(u_rom_final) - np.asarray(u_fom_final)
    num  = float(np.linalg.norm(diff))
    den  = float(np.linalg.norm(np.asarray(u_fom_final))) + 1e-12
    return num / den


def mean_rel_l2(rom_finals, fom_finals) -> float:
    errs = [rel_l2_final(r, f) for r, f in zip(rom_finals, fom_finals)]
    return float(np.mean(errs))


# =====================================================================
# Timing helpers (used by run.py; frozen to keep speedup comparisons fair)
# =====================================================================
def time_fom(u0_flat, kappa, N, n_steps=N_STEPS, warmup=True):
    """Return (wall_seconds, final_state)."""
    if warmup:
        _ = run_fom(u0_flat, kappa, N, n_steps=1)
    t0 = time.perf_counter()
    traj = run_fom(u0_flat, kappa, N, n_steps=n_steps)
    traj[-1].block_until_ready()
    return time.perf_counter() - t0, np.asarray(traj[-1])


__all__ = [
    'N_DEFAULT', 'L', 'DT', 'N_STEPS', 'CG_TOL', 'CG_MAX_ITER',
    'UPSTREAM_DATA_64', 'make_fom_ops', 'run_fom',
    'ValTrajectory', 'load_val_trajectories',
    'rel_l2_final', 'mean_rel_l2', 'time_fom',
]
