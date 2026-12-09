"""Spectral analysis helpers: long-term average spectra, band energy,
and band-wise log-spectral distance (LSD) used as a secondary metric."""
from __future__ import annotations

import numpy as np
import torch

SAMPLE_RATE = 44100
N_FFT = 4096
HOP = 1024
BANDS_HZ = {"0-8k": (0, 8000), "8-16k": (8000, 16000), "16-22k": (16000, 22050)}


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def power_spectrogram(audio: np.ndarray, n_fft: int = N_FFT, hop: int = HOP) -> torch.Tensor:
    """Power spectrogram of the mono downmix. audio: (samples, channels) or (samples,).
    Returns tensor (freq_bins, frames) on the available device."""
    x = torch.as_tensor(audio, dtype=torch.float32, device=_device())
    if x.ndim == 2:
        x = x.mean(dim=1)
    win = torch.hann_window(n_fft, device=x.device)
    spec = torch.stft(x, n_fft, hop, window=win, return_complex=True)
    return spec.abs() ** 2


def freqs(n_fft: int = N_FFT, sr: int = SAMPLE_RATE) -> np.ndarray:
    return np.fft.rfftfreq(n_fft, 1.0 / sr)


def long_term_spectrum(audio: np.ndarray) -> tuple[np.ndarray, int]:
    """Sum of power over all frames (per frequency bin) and the frame count,
    so spectra can be pooled across songs before averaging."""
    p = power_spectrogram(audio)
    return p.sum(dim=1).cpu().numpy(), p.shape[1]


def band_energy_fraction(power_per_bin: np.ndarray, n_fft: int = N_FFT,
                         sr: int = SAMPLE_RATE) -> dict[str, float]:
    """Fraction of total energy that falls inside each band in BANDS_HZ."""
    f = freqs(n_fft, sr)
    total = power_per_bin.sum() + 1e-20
    return {name: float(power_per_bin[(f >= lo) & (f < hi)].sum() / total)
            for name, (lo, hi) in BANDS_HZ.items()}


def bandwise_lsd(reference: np.ndarray, estimate: np.ndarray,
                 active_db: float = -40.0, dynamic_range_db: float = 80.0) -> dict[str, float]:
    """Log-spectral distance (dB) between reference and estimate, per band.

    Only frames where the reference vocal is active (frame energy within
    `active_db` of the loudest frame) are scored, so silent sections between
    phrases do not dominate the average.

    Both spectrograms are clipped to `dynamic_range_db` below the loudest
    reference bin before comparing. Without this, bins that are inaudible in
    both signals, or set to exactly zero by a mask, give 50+ dB "errors" that
    swamp real spectral differences.
    """
    n = min(len(reference), len(estimate))
    pr = power_spectrogram(reference[:n])
    pe = power_spectrogram(estimate[:n])
    frame_energy = 10 * torch.log10(pr.sum(dim=0) + 1e-12)
    active = frame_energy > frame_energy.max() + active_db
    ref_db = 10 * torch.log10(pr + 1e-20)
    est_db = 10 * torch.log10(pe + 1e-20)
    floor = ref_db.max() - dynamic_range_db
    diff = ref_db[:, active].clamp(min=floor) - est_db[:, active].clamp(min=floor)
    f = torch.as_tensor(freqs(), device=diff.device)
    out = {}
    for name, (lo, hi) in BANDS_HZ.items():
        band = (f >= lo) & (f < hi)
        # RMS over bins in the band, then mean over active frames
        out[name] = float(torch.sqrt((diff[band] ** 2).mean(dim=0)).mean())
    return out
