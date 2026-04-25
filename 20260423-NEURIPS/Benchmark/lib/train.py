"""Training, evaluation, and timing utilities for the benchmark."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch


def relative_l2(pred: np.ndarray, target: np.ndarray) -> float:
    pred = pred.reshape(pred.shape[0], -1)
    target = target.reshape(target.shape[0], -1)
    num = np.linalg.norm(pred - target, axis=1)
    den = np.linalg.norm(target, axis=1) + 1e-12
    return float(np.mean(num / den))


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------- Poisson FNO ----------------

def train_fno_poisson(model, F_train, U_train, F_val, U_val, *,
                      epochs=200, batch_size=16, lr=1e-3, device="cuda",
                      dim=2, log_every=20, dry_run=False):
    """Keep tensors on CPU; move per-batch to avoid GPU OOM at large 3D sizes."""
    model = model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    N = round(F_train.shape[1] ** (1 / dim))
    spatial = (N,) * dim
    Ft = torch.from_numpy(F_train).reshape(-1, 1, *spatial)
    Ut = torch.from_numpy(U_train).reshape(-1, 1, *spatial)
    Fv = torch.from_numpy(F_val).reshape(-1, 1, *spatial)
    Uv_np = U_val.reshape(U_val.shape[0], -1)
    n = Ft.shape[0]
    if dry_run:
        epochs = 2
    for ep in range(epochs):
        perm = torch.randperm(n)
        ep_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            x = Ft[idx].to(device, non_blocking=True)
            y = Ut[idx].to(device, non_blocking=True)
            opt.zero_grad()
            pred = model(x)
            loss = ((pred - y) ** 2).mean()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * x.shape[0]
            if dry_run and i > 0:
                break
        sched.step()
        if ep % log_every == 0 or ep == epochs - 1:
            preds = []
            with torch.no_grad():
                model.eval()
                for j in range(0, Fv.shape[0], batch_size):
                    pj = model(Fv[j:j + batch_size].to(device))
                    preds.append(pj.detach().cpu().numpy().reshape(pj.shape[0], -1))
                model.train()
            v = relative_l2(np.concatenate(preds, axis=0), Uv_np)
            print(f"  ep{ep:4d} train_mse {ep_loss/n:.3e} val_rel_l2 {v:.3e}", flush=True)
        if dry_run:
            break
    return model.eval()


def eval_fno_poisson(model, F_test, U_test, dim=2, device="cuda", batch_size=4):
    N = round(F_test.shape[1] ** (1 / dim))
    spatial = (N,) * dim
    x_all = torch.from_numpy(F_test).reshape(-1, 1, *spatial)
    preds = []
    with torch.no_grad():
        for j in range(0, x_all.shape[0], batch_size):
            preds.append(model(x_all[j:j+batch_size].to(device)).cpu().numpy().reshape(-1, *spatial))
    pred = np.concatenate(preds, axis=0).reshape(F_test.shape[0], -1)
    return relative_l2(pred, U_test), pred


def time_fno_poisson(model, F_test, dim=2, device="cuda"):
    N = round(F_test.shape[1] ** (1 / dim))
    spatial = (N,) * dim
    x = torch.from_numpy(F_test[:1]).reshape(1, 1, *spatial).to(device)
    with torch.no_grad():
        for _ in range(3):
            _ = model(x); torch.cuda.synchronize()
        samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            _ = model(x)
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - t0)
    return float(np.median(samples))


# ---------------- Heat FNO ----------------

def train_fno_heat(model, X_in, K_in, Y_out, *, epochs=200, batch_size=8,
                   lr=1e-3, device="cuda", dim=2, log_every=20, dry_run=False):
    """One-step prediction: input = stack([u_t, kappa·ones]), target = u_{t+dt}.

    Tensors stay on CPU; moved to GPU per-batch.
    """
    model = model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    N = round(X_in.shape[1] ** (1 / dim))
    spatial = (N,) * dim
    Xt = torch.from_numpy(X_in).reshape(-1, 1, *spatial)
    Kt = torch.from_numpy(K_in)
    Yt = torch.from_numpy(Y_out).reshape(-1, 1, *spatial)
    n = Xt.shape[0]
    if dry_run:
        epochs = 2
    for ep in range(epochs):
        perm = torch.randperm(n)
        ep_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            x = Xt[idx].to(device, non_blocking=True)
            y = Yt[idx].to(device, non_blocking=True)
            k = Kt[idx].to(device, non_blocking=True)
            kch = k.view(-1, 1, *([1] * dim)).expand(x.shape[0], 1, *spatial)
            inp = torch.cat([x, kch], dim=1)
            opt.zero_grad()
            pred = model(inp)
            loss = ((pred - y) ** 2).mean()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * x.shape[0]
            if dry_run and i > 0:
                break
        sched.step()
        if ep % log_every == 0 or ep == epochs - 1:
            print(f"  ep{ep:4d} train_mse {ep_loss/n:.3e}", flush=True)
        if dry_run:
            break
    return model.eval()


def rollout_fno_heat(model, u0, kappa, *, n_steps=50, dim=2, device="cuda"):
    N = round(u0.shape[0] ** (1 / dim))
    spatial = (N,) * dim
    u = torch.from_numpy(u0).reshape(1, 1, *spatial).to(device)
    k = torch.tensor([float(kappa)], device=device).view(1, 1, *([1] * dim)).expand(1, 1, *spatial)
    with torch.no_grad():
        for _ in range(n_steps):
            inp = torch.cat([u, k], dim=1)
            u = model(inp)
    return u.detach().cpu().numpy().reshape(-1)


def eval_fno_heat(model, u0s, kappas, u_finals, *, n_steps=50, dim=2, device="cuda"):
    preds = []
    for u0, kap in zip(u0s, kappas):
        preds.append(rollout_fno_heat(model, u0, kap, n_steps=n_steps, dim=dim, device=device))
    preds = np.stack(preds)
    return relative_l2(preds, u_finals), preds


def time_fno_heat(model, u0s, kappas, *, n_steps=50, dim=2, device="cuda"):
    N = round(u0s.shape[1] ** (1 / dim))
    spatial = (N,) * dim
    u = torch.from_numpy(u0s[:1]).reshape(1, 1, *spatial).to(device)
    k = torch.tensor([float(kappas[0])], device=device).view(1, 1, *([1] * dim)).expand(1, 1, *spatial)
    with torch.no_grad():
        for _ in range(2):
            uu = u
            for _ in range(n_steps):
                uu = model(torch.cat([uu, k], dim=1))
            torch.cuda.synchronize()
        samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            uu = u
            for _ in range(n_steps):
                uu = model(torch.cat([uu, k], dim=1))
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - t0)
    return float(np.median(samples))


# ---------------- DeepONet ----------------

def make_coord_grid(N: int, dim: int) -> np.ndarray:
    xs = [np.linspace(0, 1, N, dtype=np.float32) for _ in range(dim)]
    grids = np.meshgrid(*xs, indexing="ij")
    return np.stack([g.flatten() for g in grids], axis=1)


def make_sensor_indices(N_total: int, n_sensors: int, seed: int = 0) -> np.ndarray:
    if n_sensors >= N_total:
        return np.arange(N_total, dtype=np.int64)
    return np.random.default_rng(seed).choice(N_total, size=n_sensors, replace=False).astype(np.int64)


def train_don_poisson(model, F_train, U_train, F_val, U_val, sensor_idx, coords, *,
                      epochs=200, batch_size=16, lr=1e-3, device="cuda",
                      log_every=20, dry_run=False):
    """Branch on CPU; per-batch GPU move. U_train kept on CPU at large 3D sizes."""
    model = model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    F_b = torch.from_numpy(F_train[:, sensor_idx])
    U_t = torch.from_numpy(U_train)
    Fv  = torch.from_numpy(F_val[:, sensor_idx])
    Uv_np = U_val
    coords_t = torch.from_numpy(coords).to(device)
    n = F_b.shape[0]
    if dry_run:
        epochs = 2
    for ep in range(epochs):
        perm = torch.randperm(n)
        ep_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            b = F_b[idx].to(device, non_blocking=True)
            t = U_t[idx].to(device, non_blocking=True)
            pred = model(b, coords_t)
            loss = ((pred - t) ** 2).mean()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * idx.shape[0]
            if dry_run and i > 0:
                break
        sched.step()
        if ep % log_every == 0 or ep == epochs - 1:
            preds = []
            with torch.no_grad():
                model.eval()
                for j in range(0, Fv.shape[0], batch_size):
                    preds.append(model(Fv[j:j+batch_size].to(device), coords_t).cpu().numpy())
                model.train()
            v = relative_l2(np.concatenate(preds, axis=0), Uv_np)
            print(f"  ep{ep:4d} train_mse {ep_loss/n:.3e} val_rel_l2 {v:.3e}", flush=True)
        if dry_run:
            break
    return model.eval()


def eval_don_poisson(model, F_test, U_test, sensor_idx, coords, device="cuda", batch_size=4):
    Fb_all = torch.from_numpy(F_test[:, sensor_idx])
    coords_t = torch.from_numpy(coords).to(device)
    preds = []
    with torch.no_grad():
        for j in range(0, Fb_all.shape[0], batch_size):
            preds.append(model(Fb_all[j:j+batch_size].to(device), coords_t).cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    return relative_l2(pred, U_test), pred


def time_don_poisson(model, F_test, sensor_idx, coords, device="cuda"):
    Fb = torch.from_numpy(F_test[:1, sensor_idx]).to(device)
    coords_t = torch.from_numpy(coords).to(device)
    with torch.no_grad():
        for _ in range(3):
            _ = model(Fb, coords_t); torch.cuda.synchronize()
        samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            _ = model(Fb, coords_t)
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - t0)
    return float(np.median(samples))


def train_don_heat(model, X_in, K_in, Y_out, sensor_idx, coords, *,
                   epochs=200, batch_size=8, lr=1e-3, device="cuda",
                   log_every=20, dry_run=False):
    """Branch on CPU; per-batch GPU move. Y_out kept on CPU at large 3D sizes."""
    model = model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xs = torch.from_numpy(X_in[:, sensor_idx])
    Ks = torch.from_numpy(K_in).unsqueeze(1)
    Bb = torch.cat([Xs, Ks], dim=1)
    Yt = torch.from_numpy(Y_out)
    coords_t = torch.from_numpy(coords).to(device)
    n = Bb.shape[0]
    if dry_run:
        epochs = 2
    for ep in range(epochs):
        perm = torch.randperm(n)
        ep_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            b = Bb[idx].to(device, non_blocking=True)
            t = Yt[idx].to(device, non_blocking=True)
            pred = model(b, coords_t)
            loss = ((pred - t) ** 2).mean()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * idx.shape[0]
            if dry_run and i > 0:
                break
        sched.step()
        if ep % log_every == 0 or ep == epochs - 1:
            print(f"  ep{ep:4d} train_mse {ep_loss/n:.3e}", flush=True)
        if dry_run:
            break
    return model.eval()


def rollout_don_heat(model, u0, kappa, sensor_idx, coords, *, n_steps=50, device="cuda"):
    coords_t = torch.from_numpy(coords).to(device)
    u = torch.from_numpy(u0.astype(np.float32)).to(device)
    sens = torch.from_numpy(sensor_idx.astype(np.int64)).to(device)
    kap_t = torch.tensor([float(kappa)], device=device)
    with torch.no_grad():
        for _ in range(n_steps):
            b = torch.cat([u[sens], kap_t]).unsqueeze(0)
            u = model(b, coords_t).squeeze(0)
    return u.cpu().numpy()


def eval_don_heat(model, u0s, kappas, u_finals, sensor_idx, coords, *,
                  n_steps=50, device="cuda"):
    preds = []
    for u0, kap in zip(u0s, kappas):
        preds.append(rollout_don_heat(model, u0, kap, sensor_idx, coords,
                                      n_steps=n_steps, device=device))
    preds = np.stack(preds)
    return relative_l2(preds, u_finals), preds


def time_don_heat(model, u0s, kappas, sensor_idx, coords, *, n_steps=50, device="cuda"):
    coords_t = torch.from_numpy(coords).to(device)
    u0 = torch.from_numpy(u0s[0].astype(np.float32)).to(device)
    sens = torch.from_numpy(sensor_idx.astype(np.int64)).to(device)
    kap = torch.tensor([float(kappas[0])], device=device)
    with torch.no_grad():
        for _ in range(2):
            u = u0
            for _ in range(n_steps):
                b = torch.cat([u[sens], kap]).unsqueeze(0)
                u = model(b, coords_t).squeeze(0)
            torch.cuda.synchronize()
        samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            u = u0
            for _ in range(n_steps):
                b = torch.cat([u[sens], kap]).unsqueeze(0)
                u = model(b, coords_t).squeeze(0)
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - t0)
    return float(np.median(samples))


# ---------------- Result writer ----------------

@dataclass
class Result:
    model: str
    N: int
    val_rel_l2: float
    speedup: float
    fom_seconds: float
    inf_seconds: float
    n_params: int
    status: str
    description: str


def write_results_tsv(path, r: Result):
    header = "model\tN\tval_rel_l2\tspeedup\tfom_seconds\tinf_seconds\tn_params\tstatus\tdescription\n"
    line = (f"{r.model}\t{r.N}\t{r.val_rel_l2:.3e}\t{r.speedup:.2f}\t"
            f"{r.fom_seconds:.4f}\t{r.inf_seconds:.4e}\t{r.n_params}\t{r.status}\t{r.description}\n")
    with open(path, "w") as f:
        f.write(header); f.write(line)
