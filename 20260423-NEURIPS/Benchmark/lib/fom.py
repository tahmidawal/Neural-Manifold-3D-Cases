"""JAX FOM solvers — same physics as NM-ROM.

Poisson 2D/3D: -Δu = F via JAX CG (tol 1e-6).
Heat 2D/3D:    ∂u/∂t = κ Δu, implicit Euler dt=5e-3, 50 steps, JAX CG (tol 1e-6).

All solvers operate on flat float32 arrays. `time_*_fom` returns wall time
per case after a warm-up call (so JIT compilation is not counted).
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.sparse.linalg import cg as jax_cg


CG_TOL = 1e-6
CG_MAX_ITER = 1000

DT_HEAT = 5e-3
N_STEPS_HEAT = 50


# ---------------- Poisson 2D ----------------

def make_poisson2d(N: int):
    L = 1.0
    dx = L / (N - 1)
    x = jnp.linspace(0, L, N)
    X, Y = jnp.meshgrid(x, x, indexing="ij")

    def K_op(u_flat):
        u = u_flat.reshape((N, N))
        out = jnp.zeros_like(u)
        out = out.at[1:-1, 1:-1].set(
            (4 * u[1:-1, 1:-1]
             - u[0:-2, 1:-1] - u[2:, 1:-1]
             - u[1:-1, 0:-2] - u[1:-1, 2:]) / dx**2
        )
        out = out.at[0, :].set(u[0, :]); out = out.at[-1, :].set(u[-1, :])
        out = out.at[:, 0].set(u[:, 0]); out = out.at[:, -1].set(u[:, -1])
        return out.flatten()

    def get_F(k1, k2):
        F = jnp.sin(k1 * jnp.pi * X) * jnp.sin(k2 * jnp.pi * Y) * 10.0
        F = F.at[0, :].set(0.).at[-1, :].set(0.)
        F = F.at[:, 0].set(0.).at[:, -1].set(0.)
        return F.flatten()

    @jax.jit
    def solve(F_flat):
        u, _ = jax_cg(K_op, F_flat, x0=jnp.zeros_like(F_flat),
                      tol=CG_TOL, maxiter=CG_MAX_ITER)
        return u
    return K_op, get_F, solve


# ---------------- Poisson 3D ----------------

def make_poisson3d(N: int):
    L = 1.0
    dx = L / (N - 1)
    x = jnp.linspace(0, L, N)
    X, Y, Z = jnp.meshgrid(x, x, x, indexing="ij")

    def K_op(u_flat):
        u = u_flat.reshape((N, N, N))
        out = jnp.zeros_like(u)
        out = out.at[1:-1, 1:-1, 1:-1].set(
            (6 * u[1:-1, 1:-1, 1:-1]
             - u[0:-2, 1:-1, 1:-1] - u[2:, 1:-1, 1:-1]
             - u[1:-1, 0:-2, 1:-1] - u[1:-1, 2:, 1:-1]
             - u[1:-1, 1:-1, 0:-2] - u[1:-1, 1:-1, 2:]) / dx**2
        )
        out = out.at[0, :, :].set(u[0, :, :]); out = out.at[-1, :, :].set(u[-1, :, :])
        out = out.at[:, 0, :].set(u[:, 0, :]); out = out.at[:, -1, :].set(u[:, -1, :])
        out = out.at[:, :, 0].set(u[:, :, 0]); out = out.at[:, :, -1].set(u[:, :, -1])
        return out.flatten()

    def get_F(k1, k2, k3):
        F = jnp.sin(k1 * jnp.pi * X) * jnp.sin(k2 * jnp.pi * Y) * jnp.sin(k3 * jnp.pi * Z) * 10.0
        F = F.at[0, :, :].set(0.).at[-1, :, :].set(0.)
        F = F.at[:, 0, :].set(0.).at[:, -1, :].set(0.)
        F = F.at[:, :, 0].set(0.).at[:, :, -1].set(0.)
        return F.flatten()

    @jax.jit
    def solve(F_flat):
        u, _ = jax_cg(K_op, F_flat, x0=jnp.zeros_like(F_flat),
                      tol=CG_TOL, maxiter=CG_MAX_ITER)
        return u
    return K_op, get_F, solve


# ---------------- Heat 2D ----------------

def make_heat2d(N: int):
    L = 1.0; dx = L / (N - 1)

    def K_op(u_flat):
        u = u_flat.reshape((N, N))
        out = jnp.zeros_like(u)
        out = out.at[1:-1, 1:-1].set(
            (4 * u[1:-1, 1:-1]
             - u[0:-2, 1:-1] - u[2:, 1:-1]
             - u[1:-1, 0:-2] - u[1:-1, 2:]) / dx**2
        )
        out = out.at[0, :].set(u[0, :]); out = out.at[-1, :].set(u[-1, :])
        out = out.at[:, 0].set(u[:, 0]); out = out.at[:, -1].set(u[:, -1])
        return out.flatten()

    @jax.jit
    def step(u, kappa):
        op = lambda v: v + DT_HEAT * kappa * K_op(v)
        u_new, _ = jax_cg(op, u, x0=u, tol=CG_TOL, maxiter=CG_MAX_ITER)
        return u_new

    def rollout(u0, kappa, n_steps=N_STEPS_HEAT):
        u = u0
        for _ in range(n_steps):
            u = step(u, kappa)
        return u
    return K_op, step, rollout


# ---------------- Heat 3D ----------------

def make_heat3d(N: int):
    L = 1.0; dx = L / (N - 1)

    def K_op(u_flat):
        u = u_flat.reshape((N, N, N))
        out = jnp.zeros_like(u)
        out = out.at[1:-1, 1:-1, 1:-1].set(
            (6 * u[1:-1, 1:-1, 1:-1]
             - u[0:-2, 1:-1, 1:-1] - u[2:, 1:-1, 1:-1]
             - u[1:-1, 0:-2, 1:-1] - u[1:-1, 2:, 1:-1]
             - u[1:-1, 1:-1, 0:-2] - u[1:-1, 1:-1, 2:]) / dx**2
        )
        out = out.at[0, :, :].set(u[0, :, :]); out = out.at[-1, :, :].set(u[-1, :, :])
        out = out.at[:, 0, :].set(u[:, 0, :]); out = out.at[:, -1, :].set(u[:, -1, :])
        out = out.at[:, :, 0].set(u[:, :, 0]); out = out.at[:, :, -1].set(u[:, :, -1])
        return out.flatten()

    @jax.jit
    def step(u, kappa):
        op = lambda v: v + DT_HEAT * kappa * K_op(v)
        u_new, _ = jax_cg(op, u, x0=u, tol=CG_TOL, maxiter=CG_MAX_ITER)
        return u_new

    def rollout(u0, kappa, n_steps=N_STEPS_HEAT):
        u = u0
        for _ in range(n_steps):
            u = step(u, kappa)
        return u
    return K_op, step, rollout


# ---------------- Timing helpers ----------------

def time_poisson_fom(solve, F_flats):
    """Median wall time per solve over warmup + 3 timed runs."""
    _ = jax.block_until_ready(solve(F_flats[0]))
    samples = []
    for _ in range(3):
        t0 = time.perf_counter()
        for F in F_flats:
            _ = jax.block_until_ready(solve(F))
        samples.append((time.perf_counter() - t0) / len(F_flats))
    return float(np.median(samples))


def time_heat_fom(rollout, u0s, kappas):
    """Median wall time per 50-step rollout."""
    _ = jax.block_until_ready(rollout(u0s[0], kappas[0]))
    samples = []
    for _ in range(3):
        t0 = time.perf_counter()
        for u0, k in zip(u0s, kappas):
            _ = jax.block_until_ready(rollout(u0, k))
        samples.append((time.perf_counter() - t0) / len(u0s))
    return float(np.median(samples))
