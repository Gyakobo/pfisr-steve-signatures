"""Self-supervised masked-reconstruction model for PFISR windows (PyTorch).

The network sees a 2 h window (24 x 5-min bins, 10 channels) with some bins
hidden, and learns to fill them in from the rest. Trained this way on
unlabelled data it learns what ordinary ionospheric behaviour looks like;
windows it reconstructs badly are unusual, and its pooled encoder output is a
compact description (embedding) of each window for a later classifier.

Input to the network: normalised values with missing and hidden entries set
to 0, plus a 0/1 mask of what it is allowed to see (2 x channels).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, ch, dilation):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.norm = nn.GroupNorm(8, ch)
        self.act = nn.GELU()

    def forward(self, x):
        return x + self.act(self.norm(self.conv(x)))


class MaskedAutoencoder(nn.Module):
    def __init__(self, n_channels, width=64, emb=32):
        super().__init__()
        self.inp = nn.Conv1d(2 * n_channels, width, 1)
        self.enc = nn.Sequential(*[Block(width, d) for d in (1, 2, 4, 8)])
        self.to_emb = nn.Linear(width, emb)
        self.dec = nn.Sequential(Block(width, 1), Block(width, 2), nn.Conv1d(width, n_channels, 1))

    def encode(self, x, seen):
        """x, seen: (batch, time, channels). Returns per-step features (batch, width, time)."""
        h = torch.cat([x * seen, seen], dim=-1).transpose(1, 2)
        return self.enc(self.inp(h))

    def forward(self, x, seen):
        return self.dec(self.encode(x, seen)).transpose(1, 2)

    def embed(self, x, seen):
        return self.to_emb(self.encode(x, seen).mean(dim=-1))


def normalise(X, stats=None):
    """Per-channel centring and scaling on observed values; returns (Xn with NaN -> 0, observed mask, stats)."""
    obs = np.isfinite(X)
    if stats is None:
        flat = X.reshape(-1, X.shape[-1])
        med = np.nanmedian(flat, axis=0)
        iqr = np.nanpercentile(flat, 75, axis=0) - np.nanpercentile(flat, 25, axis=0)
        stats = {"centre": med.astype(np.float32), "scale": np.where(iqr > 0, iqr, 1.0).astype(np.float32)}
    Xn = np.where(obs, (X - stats["centre"]) / stats["scale"], 0.0).astype(np.float32)
    return np.clip(Xn, -20, 20), obs.astype(np.float32), stats


def hide_bins(obs, frac, gen, n_cond=0):
    """Hide a random fraction of time bins (all data channels together). Returns (seen, hidden).

    The last `n_cond` channels are conditioning inputs (observing mode, product):
    always visible, never hidden, never scored.
    """
    b, t, c = obs.shape
    hide = (torch.rand(b, t, 1, generator=gen, device=obs.device) < frac).float()
    if n_cond:
        keep = torch.ones(1, 1, c, device=obs.device)
        keep[..., c - n_cond:] = 0
        hide = hide * keep
    return obs * (1 - hide), obs * hide


def masked_loss(model, x, obs, frac, gen, n_cond=0):
    seen, hidden = hide_bins(obs, frac, gen, n_cond)
    pred = model(x, seen)
    n = hidden.sum().clamp(min=1)
    return (((pred - x) ** 2) * hidden).sum() / n


@torch.no_grad()
def anomaly_scores(model, x, obs, frac, repeats, seed, n_cond=0):
    """Mean reconstruction error over `repeats` random hidings, per window."""
    gen = torch.Generator(device=x.device).manual_seed(seed)
    err = torch.zeros(x.shape[0], device=x.device)
    cnt = torch.zeros(x.shape[0], device=x.device)
    for _ in range(repeats):
        seen, hidden = hide_bins(obs, frac, gen, n_cond)
        pred = model(x, seen)
        err += (((pred - x) ** 2) * hidden).sum(dim=(1, 2))
        cnt += hidden.sum(dim=(1, 2))
    return (err / cnt.clamp(min=1)).cpu().numpy()
