"""
Shared model definitions for the FNO / DeepONet benchmark.

FNO follows Li et al. 2021 (Fourier Neural Operator). Spatial inputs are
extended with coordinate channels x and y (plus an extra scalar channel
when needed, e.g. kappa for Heat). Output is a single-channel field.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------- FNO 2D ----------------

class SpectralConv2d(nn.Module):
    """2D spectral convolution: weight applied to the lowest `modes` Fourier modes."""
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    @staticmethod
    def compl_mul2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", x, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(B, self.out_channels, H, W // 2 + 1,
                             dtype=torch.cfloat, device=x.device)
        out_ft[:, :, : self.modes1, : self.modes2] = self.compl_mul2d(
            x_ft[:, :, : self.modes1, : self.modes2], self.weights1
        )
        out_ft[:, :, -self.modes1:, : self.modes2] = self.compl_mul2d(
            x_ft[:, :, -self.modes1:, : self.modes2], self.weights2
        )
        return torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")


class FNO2d(nn.Module):
    """4-layer FNO operator R^{B,Cin,H,W} -> R^{B,1,H,W}.

    in_channels: 1 (Poisson F) or 2 (Heat: u + kappa channel) — coords are added internally.
    """
    def __init__(self, modes1: int = 12, modes2: int = 12, width: int = 32,
                 in_channels: int = 1, n_layers: int = 4):
        super().__init__()
        self.modes1, self.modes2 = modes1, modes2
        self.width = width
        self.n_layers = n_layers
        self.fc0 = nn.Linear(in_channels + 2, width)
        self.spectral = nn.ModuleList(
            [SpectralConv2d(width, width, modes1, modes2) for _ in range(n_layers)]
        )
        self.w = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(n_layers)])
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, 1)

    @staticmethod
    def get_grid(shape, device):
        B, _, H, W = shape
        gx = torch.linspace(0, 1, H, device=device).reshape(1, 1, H, 1).expand(B, 1, H, W)
        gy = torch.linspace(0, 1, W, device=device).reshape(1, 1, 1, W).expand(B, 1, H, W)
        return torch.cat([gx, gy], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat([x, grid], dim=1)
        x = x.permute(0, 2, 3, 1)
        x = self.fc0(x).permute(0, 3, 1, 2)
        for spec, w in zip(self.spectral, self.w):
            h = spec(x) + w(x)
            x = F.gelu(h)
        x = x.permute(0, 2, 3, 1)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x).permute(0, 3, 1, 2)
        return x


# ---------------- FNO 3D ----------------

class SpectralConv3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 modes1: int, modes2: int, modes3: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1, self.modes2, self.modes3 = modes1, modes2, modes3
        scale = 1.0 / (in_channels * out_channels)
        shape = (in_channels, out_channels, modes1, modes2, modes3)
        self.w1 = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))
        self.w3 = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))
        self.w4 = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))

    @staticmethod
    def compl_mul3d(x, w):
        return torch.einsum("bixyz,ioxyz->boxyz", x, w)

    def forward(self, x):
        B, C, D, H, W = x.shape
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1], norm="ortho")
        out_ft = torch.zeros(B, self.out_channels, D, H, W // 2 + 1,
                             dtype=torch.cfloat, device=x.device)
        m1, m2, m3 = self.modes1, self.modes2, self.modes3
        out_ft[:, :,  :m1,  :m2, :m3] = self.compl_mul3d(x_ft[:, :,  :m1,  :m2, :m3], self.w1)
        out_ft[:, :, -m1:,  :m2, :m3] = self.compl_mul3d(x_ft[:, :, -m1:,  :m2, :m3], self.w2)
        out_ft[:, :,  :m1, -m2:, :m3] = self.compl_mul3d(x_ft[:, :,  :m1, -m2:, :m3], self.w3)
        out_ft[:, :, -m1:, -m2:, :m3] = self.compl_mul3d(x_ft[:, :, -m1:, -m2:, :m3], self.w4)
        return torch.fft.irfftn(out_ft, s=(D, H, W), dim=[-3, -2, -1], norm="ortho")


class FNO3d(nn.Module):
    def __init__(self, modes1: int = 8, modes2: int = 8, modes3: int = 8,
                 width: int = 16, in_channels: int = 1, n_layers: int = 4):
        super().__init__()
        self.modes = (modes1, modes2, modes3)
        self.width = width
        self.n_layers = n_layers
        self.fc0 = nn.Linear(in_channels + 3, width)
        self.spectral = nn.ModuleList(
            [SpectralConv3d(width, width, modes1, modes2, modes3) for _ in range(n_layers)]
        )
        self.w = nn.ModuleList([nn.Conv3d(width, width, 1) for _ in range(n_layers)])
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, 1)

    @staticmethod
    def get_grid(shape, device):
        B, _, D, H, W = shape
        gx = torch.linspace(0, 1, D, device=device).reshape(1, 1, D, 1, 1).expand(B, 1, D, H, W)
        gy = torch.linspace(0, 1, H, device=device).reshape(1, 1, 1, H, 1).expand(B, 1, D, H, W)
        gz = torch.linspace(0, 1, W, device=device).reshape(1, 1, 1, 1, W).expand(B, 1, D, H, W)
        return torch.cat([gx, gy, gz], dim=1)

    def forward(self, x):
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat([x, grid], dim=1)
        x = x.permute(0, 2, 3, 4, 1)
        x = self.fc0(x).permute(0, 4, 1, 2, 3)
        for spec, w in zip(self.spectral, self.w):
            h = spec(x) + w(x)
            x = F.gelu(h)
        x = x.permute(0, 2, 3, 4, 1)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x).permute(0, 4, 1, 2, 3)
        return x


# ---------------- DeepONet ----------------

class _MLP(nn.Module):
    def __init__(self, dims):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.GELU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DeepONet(nn.Module):
    """Generic branch-trunk DeepONet, dimension-agnostic.

    Branch input: (B, n_sensors)
    Trunk input:  (M, d) or (B, M, d)
    Output:       (B, M)
    """
    def __init__(self, n_sensors: int, coord_dim: int, p: int = 128,
                 branch_hidden=(256, 256), trunk_hidden=(256, 256)):
        super().__init__()
        self.coord_dim = coord_dim
        self.p = p
        self.branch = _MLP([n_sensors, *branch_hidden, p])
        self.trunk  = _MLP([coord_dim, *trunk_hidden, p])
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, branch_in: torch.Tensor, trunk_in: torch.Tensor) -> torch.Tensor:
        b = self.branch(branch_in)
        if trunk_in.dim() == 2:
            t = self.trunk(trunk_in)
            out = b @ t.t()
        else:
            t = self.trunk(trunk_in)
            out = torch.einsum("bp,bmp->bm", b, t)
        return out + self.bias
