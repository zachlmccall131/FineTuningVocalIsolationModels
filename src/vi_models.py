"""Separation models. Every separator takes a (samples, 2) float mixture at
44.1 kHz and returns {'vocals': ..., 'accompaniment': ...} with the same shape.

Systems (executive summary, Procedures):
    1. RPCA            - separate_rpca            (no learning)
    2. Open-Unmix      - load_openunmix + separate_openunmix
    3. HT Demucs       - load_htdemucs  + separate_demucs   (pretrained)
    4. HT Demucs, fine-tuned (notebook 03) - separate_demucs on the fine-tuned network
"""
from __future__ import annotations

import math

import numpy as np
import torch

SAMPLE_RATE = 44100


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- HT Demucs
def load_htdemucs(name: str = "htdemucs"):
    """Pretrained Hybrid Transformer Demucs (Rouard et al., ICASSP 2023).
    Returns a BagOfModels; the single network is bag.models[0]."""
    from demucs.pretrained import get_model
    model = get_model(name)
    model.to(device()).eval()
    return model


@torch.no_grad()
def separate_demucs(model, mixture: np.ndarray, shifts: int = 1) -> dict[str, np.ndarray]:
    """Run a Demucs model (bag or bare network) on a full song."""
    from demucs.apply import apply_model
    wav = torch.as_tensor(mixture.T, dtype=torch.float32)          # (2, samples)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8                        # same normalisation as demucs.api
    wav = (wav - mean) / std
    out = apply_model(model, wav[None], shifts=shifts, split=True, overlap=0.25,
                      device=device(), progress=False)[0]
    out = out * std + mean                                          # (sources, 2, samples)
    stems = {name: out[i].cpu().numpy().T for i, name in enumerate(model.sources)}
    vocals = stems["vocals"]
    accompaniment = sum(v for k, v in stems.items() if k != "vocals")
    return {"vocals": vocals, "accompaniment": accompaniment}


# --------------------------------------------------------------- Open-Unmix
def load_openunmix(name: str = "umxhq"):
    """Pretrained Open-Unmix (Stöter et al., JOSS 2019). 'umxhq' was trained on
    the MUSDB18-HQ training split only. With residual=True the separator returns
    [vocals, everything else], so the accompaniment comes from the same Wiener step."""
    import openunmix
    separator = getattr(openunmix, name)(targets=["vocals"], residual=True, device=device())
    return separator.eval()


@torch.no_grad()
def separate_openunmix(separator, mixture: np.ndarray) -> dict[str, np.ndarray]:
    wav = torch.as_tensor(mixture.T, dtype=torch.float32, device=device())[None]   # (1, 2, samples)
    out = separator(wav)[0].cpu().numpy()                                         # (2 targets, 2, samples)
    return {"vocals": out[0].T, "accompaniment": out[1].T}


# --------------------------------------------------------------------- RPCA
def _rpca_ialm(M: torch.Tensor, lam_scale: float = 1.0, tol: float = 1e-7,
               max_iter: int = 100) -> tuple[torch.Tensor, torch.Tensor]:
    """Robust PCA by the inexact augmented Lagrange multiplier method
    (Lin, Chen & Ma 2010), as used by Huang et al. (2012): M = L (low rank) + S (sparse)."""
    m, n = M.shape
    lam = lam_scale / math.sqrt(max(m, n))
    norm_fro = torch.linalg.matrix_norm(M)
    norm_two = torch.linalg.matrix_norm(M, ord=2)
    Y = M / torch.maximum(norm_two, M.abs().max() / lam)
    mu, rho = 1.25 / norm_two, 1.5
    mu_bar = mu * 1e7
    S = torch.zeros_like(M)
    for _ in range(max_iter):
        U, sig, Vh = torch.linalg.svd(M - S + Y / mu, full_matrices=False)
        L = (U * (sig - 1 / mu).clamp(min=0)) @ Vh                # singular value thresholding
        T = M - L + Y / mu
        S = torch.sign(T) * (T.abs() - lam / mu).clamp(min=0)     # soft thresholding
        Z = M - L - S
        Y = Y + mu * Z
        mu = torch.minimum(mu * rho, mu_bar)
        if torch.linalg.matrix_norm(Z) / norm_fro < tol:
            break
    return L, S


@torch.no_grad()
def separate_rpca(mixture: np.ndarray, n_fft: int = 1024, hop: int = 256,
                  chunk_s: float = 30.0, lam_scale: float = 1.0, gain: float = 1.0
                  ) -> dict[str, np.ndarray]:
    """RPCA singing-voice separation (Huang et al., ICASSP 2012).

    The magnitude spectrogram of the mono downmix is split into low-rank
    (repetitive accompaniment) + sparse (voice). A binary mask, 1 where
    |S| > gain * |L|, is applied to each stereo channel's complex spectrogram.
    Settings follow Cruz et al. [1]: lambda scale 1, gain 1, 23 ms window
    (1024 samples at 44.1 kHz). Fixed, never tuned on test songs.
    Full songs are processed in `chunk_s`-second blocks to keep the SVD small.
    """
    x = torch.as_tensor(mixture.T, dtype=torch.float32, device=device())       # (2, samples)
    win = torch.hann_window(n_fft, device=x.device)
    X = torch.stft(x, n_fft, hop, window=win, return_complex=True)              # (2, F, T)
    mag = X.abs().mean(dim=0)                                                   # mono magnitude (F, T)
    mask = torch.zeros_like(mag)
    step = int(chunk_s * SAMPLE_RATE / hop)
    for a in range(0, mag.shape[1], step):
        M = mag[:, a:a + step]
        if M.shape[1] < 2 or M.max() == 0:                                      # silent or 1-frame tail
            continue
        L, S = _rpca_ialm(M, lam_scale)
        mask[:, a:a + step] = (S.abs() > gain * L.abs()).float()
    n = x.shape[1]
    vocals = torch.istft(X * mask, n_fft, hop, window=win, length=n)
    accompaniment = torch.istft(X * (1 - mask), n_fft, hop, window=win, length=n)
    return {"vocals": vocals.cpu().numpy().T, "accompaniment": accompaniment.cpu().numpy().T}
