"""NARGU: Noise-Adaptive Robust Graph Unrolling for graph signal denoising.

Each unrolled layer = one proximal-gradient step on
  sum_i rho_delta(x_i - y_i) + (beta/2) x^T L x + (gamma/2) x^T L^2 x
followed by learned spectral shrinkage in the graph Fourier basis.
delta and the shrinkage threshold are conditioned on a MAD-based
noise-level estimate computed from the noisy input itself.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)


def grid_graph(h, w):
    n = h * w
    A = np.zeros((n, n), dtype=np.float64)
    for i in range(h):
        for j in range(w):
            u = i * w + j
            if i + 1 < h:
                A[u, u + w] = A[u + w, u] = 1.0
            if j + 1 < w:
                A[u, u + 1] = A[u + 1, u] = 1.0
    return A


def path_graph(n):
    A = np.zeros((n, n), dtype=np.float64)
    idx = np.arange(n - 1)
    A[idx, idx + 1] = A[idx + 1, idx] = 1.0
    return A


def normalized_laplacian(A):
    d = A.sum(1)
    dinv = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    S = A * dinv[:, None] * dinv[None, :]          # normalized adjacency
    L = np.eye(len(A)) - S
    lam, U = np.linalg.eigh(L)
    return L.astype(np.float32), S.astype(np.float32), \
        lam.astype(np.float32), U.astype(np.float32)


def estimate_sigma(y, S):
    """MAD noise estimate from the graph high-pass residual r = y - S y."""
    r = y - y @ S.T
    med = r.median(dim=1, keepdim=True).values
    mad = (r - med).abs().median(dim=1).values
    return (mad / 0.6745 / 1.15).clamp(0.01, 0.8)


class NARGU(nn.Module):
    def __init__(self, L, S, lam, U, layers=8, robust=True,
                 noise_cond=True, spectral=True, use_l2=True):
        super().__init__()
        self.layers, self.robust = layers, robust
        self.noise_cond, self.spectral, self.use_l2 = noise_cond, spectral, use_l2
        self.register_buffer("L", torch.tensor(L))
        self.register_buffer("S", torch.tensor(S))
        self.register_buffer("lam", torch.tensor(lam))
        self.register_buffer("U", torch.tensor(U))
        k = layers
        self.log_alpha = nn.Parameter(torch.full((k,), float(np.log(0.45))))
        self.log_beta = nn.Parameter(torch.full((k,), float(np.log(0.35))))
        self.log_gamma = nn.Parameter(torch.full((k,), float(np.log(0.05))))
        self.spec_a = nn.Parameter(torch.full((k,), 2.0))
        self.spec_b = nn.Parameter(torch.full((k,), -1.0))
        self.log_tau = nn.Parameter(torch.full((k,), float(np.log(0.01))))
        self.kappa = nn.Parameter(torch.zeros(k))
        self.log_sigma_scale = nn.Parameter(torch.zeros(()))

    def forward(self, y, return_sigma=False):
        sigma = estimate_sigma(y, self.S) * self.log_sigma_scale.exp()
        x = y.clone()
        for k in range(self.layers):
            d = x - y
            if self.robust:
                delta = (2.0 * sigma + 0.03).unsqueeze(1) if self.noise_cond \
                    else torch.full_like(d, 0.33)
                psi = torch.clamp(d, -delta, delta)
            else:
                psi = d
            Lx = x @ self.L.T
            grad = psi + self.log_beta[k].exp() * Lx
            if self.use_l2:
                grad = grad + self.log_gamma[k].exp() * (Lx @ self.L.T)
            x = x - self.log_alpha[k].exp() * grad
            if self.spectral:
                c = x @ self.U
                gate = torch.sigmoid(
                    self.spec_a[k] - F.softplus(self.spec_b[k]) * self.lam
                    + (self.kappa[k] * (sigma - 0.15)).unsqueeze(1)
                    if self.noise_cond else
                    self.spec_a[k] - F.softplus(self.spec_b[k]) * self.lam)
                if self.noise_cond:
                    tau = self.log_tau[k].exp() * (0.5 + sigma / 0.15).unsqueeze(1)
                else:
                    tau = self.log_tau[k].exp()
                c = gate * torch.sign(c) * F.relu(c.abs() - tau)
                c = torch.where(self.lam < 1e-6, x @ self.U, c)  # keep DC
                x = c @ self.U.T
        return (x, sigma) if return_sigma else x


class MLPDenoiser(nn.Module):
    def __init__(self, n, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, n))

    def forward(self, y):
        return y + self.net(y)


class GCNDenoiser(nn.Module):
    """Two-layer graph convolution (normalized adjacency) residual denoiser."""
    def __init__(self, S, hidden=32):
        super().__init__()
        self.register_buffer("S", torch.tensor(S))
        self.w1 = nn.Parameter(torch.randn(1, hidden) * 0.3)
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.w2 = nn.Parameter(torch.randn(hidden, hidden) * 0.15)
        self.b2 = nn.Parameter(torch.zeros(hidden))
        self.w3 = nn.Parameter(torch.randn(hidden, 1) * 0.15)
        self.b3 = nn.Parameter(torch.zeros(1))

    def forward(self, y):
        h = y.unsqueeze(-1)                                  # B,N,1
        h = F.relu(torch.einsum("nm,bmf->bnf", self.S, h @ self.w1) + self.b1)
        h = F.relu(torch.einsum("nm,bmf->bnf", self.S, h @ self.w2) + self.b2)
        return y + (h @ self.w3 + self.b3).squeeze(-1)


def add_noise(x, gen, sigma=None, impulse_p=0.0, train_mode=False):
    """Gaussian (+ optional impulsive) corruption. x: torch tensor."""
    if train_mode:
        sigma = 0.05 + 0.30 * torch.rand(x.shape[0], 1, generator=gen)
        y = x + sigma * torch.randn(x.shape, generator=gen)
        mask = (torch.rand(x.shape[0], 1, generator=gen) < 0.5) & \
               (torch.rand(x.shape, generator=gen) < 0.05)
        amp = (0.5 + torch.rand(x.shape, generator=gen)) * \
              torch.where(torch.rand(x.shape, generator=gen) < 0.5, -1.0, 1.0)
        return y + mask.float() * amp
    y = x.clone()
    if sigma:
        y = y + sigma * torch.randn(x.shape, generator=gen)
    if impulse_p:
        mask = torch.rand(x.shape, generator=gen) < impulse_p
        amp = (0.5 + torch.rand(x.shape, generator=gen)) * \
              torch.where(torch.rand(x.shape, generator=gen) < 0.5, -1.0, 1.0)
        y = y + mask.float() * amp
    return y
