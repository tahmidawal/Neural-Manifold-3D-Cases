"""Data loaders for the FNO/DeepONet benchmark.

- Poisson 2D/3D: training (F, U) generated on the fly via the JAX FOM by
  sampling random k-params in [1, 3]^d. Test cases are FIXED.
- Heat 2D/3D:   load pkl, take first 4 trajectories from val_snapshots / val_params
  as fixed test cases; remaining val_snapshots used for validation during training.
  Training inputs are (u(t), kappa) -> u(t+dt) pairs from all_snapshots.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


# Fixed test parameters
P2D_TEST_K = [(1.5, 2.3), (2.1, 1.4), (1.2, 2.8), (2.5, 1.7)]
P3D_TEST_K = [(1.5, 2.3, 1.8), (2.1, 1.4, 2.7), (1.2, 2.8, 1.3), (2.5, 1.7, 2.2)]


# ---------------- Poisson ----------------

def gen_poisson2d_train(N, get_F, solve, n_train=700, n_val=140, seed=0):
    rng = np.random.default_rng(seed)
    K = rng.uniform(1.0, 3.0, size=(n_train + n_val, 2)).astype(np.float32)
    Fs, Us = [], []
    for k1, k2 in K:
        F = get_F(float(k1), float(k2))
        u = solve(F)
        Fs.append(np.asarray(F, dtype=np.float32))
        Us.append(np.asarray(u, dtype=np.float32))
    Fs = np.stack(Fs); Us = np.stack(Us)
    return (Fs[:n_train], Us[:n_train]), (Fs[n_train:], Us[n_train:]), K


def gen_poisson2d_test(get_F, solve):
    Fs, Us = [], []
    for k1, k2 in P2D_TEST_K:
        F = get_F(k1, k2)
        u = solve(F)
        Fs.append(np.asarray(F, dtype=np.float32))
        Us.append(np.asarray(u, dtype=np.float32))
    return np.stack(Fs), np.stack(Us)


def gen_poisson3d_train(N, get_F, solve, n_train=500, n_val=100, seed=0):
    rng = np.random.default_rng(seed)
    K = rng.uniform(1.0, 3.0, size=(n_train + n_val, 3)).astype(np.float32)
    Fs, Us = [], []
    for k1, k2, k3 in K:
        F = get_F(float(k1), float(k2), float(k3))
        u = solve(F)
        Fs.append(np.asarray(F, dtype=np.float32))
        Us.append(np.asarray(u, dtype=np.float32))
    Fs = np.stack(Fs); Us = np.stack(Us)
    return (Fs[:n_train], Us[:n_train]), (Fs[n_train:], Us[n_train:]), K


def gen_poisson3d_test(get_F, solve):
    Fs, Us = [], []
    for k1, k2, k3 in P3D_TEST_K:
        F = get_F(k1, k2, k3)
        u = solve(F)
        Fs.append(np.asarray(F, dtype=np.float32))
        Us.append(np.asarray(u, dtype=np.float32))
    return np.stack(Fs), np.stack(Us)


# ---------------- Heat ----------------

def load_heat_pkl(path: str, drop_unused: bool = True):
    """Load heat pkl. If drop_unused, drop redundant U_train/U_val arrays
    immediately after load to reclaim ~23GB on H3D N=64."""
    import gc
    with open(path, "rb") as f:
        d = pickle.load(f)
    if drop_unused:
        for k in ("U_train", "U_val"):
            d.pop(k, None)
        gc.collect()
    return d


def heat_test_cases(d, n_cases=4):
    """First n_cases trajectories from val_snapshots / val_params.

    Returns u0s, kappas, u_finals (each np.ndarray).
    """
    u0s, kappas, u_finals = [], [], []
    for i in range(n_cases):
        traj = d["val_snapshots"][i]
        u0s.append(np.asarray(traj[0], dtype=np.float32))
        u_finals.append(np.asarray(traj[-1], dtype=np.float32))
        kappas.append(float(d["val_params"][i]["kappa"]))
    return np.stack(u0s), np.array(kappas, dtype=np.float32), np.stack(u_finals)


def heat_train_pairs(d, max_pairs: int | None = None, seed: int = 0):
    """Build (u_t, kappa) -> u_{t+dt} pairs from all_snapshots."""
    Xs, ks, Ys = [], [], []
    for traj, p in zip(d["all_snapshots"], d["train_params"]):
        kap = float(p["kappa"])
        for t in range(traj.shape[0] - 1):
            Xs.append(traj[t]); Ys.append(traj[t + 1]); ks.append(kap)
    X = np.asarray(np.stack(Xs), dtype=np.float32)
    Y = np.asarray(np.stack(Ys), dtype=np.float32)
    K = np.asarray(ks, dtype=np.float32)
    if max_pairs is not None and len(X) > max_pairs:
        idx = np.random.default_rng(seed).choice(len(X), size=max_pairs, replace=False)
        X = X[idx]; Y = Y[idx]; K = K[idx]
    return X, K, Y


def ensure_heat2d_n128_pkl():
    """Trigger generation by importing fixed.py from the Autoresearch dir."""
    pkl = Path("/cluster/tufts/paralab/tawal01/NMROM-Apr8/20260423-NEURIPS/Autoresearch/Heat-2D/N128/training_data_2d_128.pkl")
    if pkl.exists():
        return str(pkl)
    import sys
    sys.path.insert(0, "/cluster/tufts/paralab/tawal01/NMROM-Apr8/20260423-NEURIPS/Autoresearch/Heat-2D/N128")
    import fixed
    fixed.generate_data(N=128, n_train=fixed.N_TRAIN_TRAJ, n_val=fixed.N_VAL_TRAJ)
    return str(pkl)
