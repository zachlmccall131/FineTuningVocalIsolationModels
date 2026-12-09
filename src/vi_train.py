"""Fine-tuning HT Demucs (notebook 03): training segments, losses, validation,
and checkpoints.

Training loss = L1 on all four stems (Demucs's own training loss)
              + lam * HF-weighted multi-resolution STFT loss on the vocal stem.
lam = 0 is plain fine-tuning (the control); alpha = 1 is the unweighted STFT loss.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F

import vi_data
import vi_models
import vi_spectral

SAMPLE_RATE = 44100
SOURCES = ["drums", "bass", "other", "vocals"]       # HT Demucs output order


# ------------------------------------------------------------------- data
class SegmentDataset(torch.utils.data.Dataset):
    """Random fixed-length segments of the training songs, re-drawn each epoch.

    The input mixture is the sum of the (augmented) stems, as in Demucs training.
    Augmentation (executive summary): a random gain of 0.25-1.25 per stem and a
    random left/right channel swap per stem. Songs are drawn in proportion to
    their length so every second of training audio is equally likely.
    """

    def __init__(self, tracks, segment_samples: int, n_items: int,
                 seed: int = 0, augment: bool = True):
        self.files = [{s: tr.sources[s].path for s in SOURCES} for tr in tracks]
        self.lengths = np.array([sf.info(f["vocals"]).frames for f in self.files])
        self.p = self.lengths / self.lengths.sum()
        self.segment, self.n_items = segment_samples, n_items
        self.seed, self.augment, self.epoch = seed, augment, 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return self.n_items

    def __getitem__(self, idx: int) -> torch.Tensor:
        rng = np.random.default_rng((self.seed, self.epoch, idx))   # reproducible per (epoch, item)
        k = rng.choice(len(self.files), p=self.p)
        n = self.segment
        start = int(rng.integers(0, max(1, self.lengths[k] - n)))
        stems = []
        for s in SOURCES:
            x, _ = sf.read(self.files[k][s], start=start, frames=n, dtype="float32", always_2d=True)
            if len(x) < n:
                x = np.pad(x, ((0, n - len(x)), (0, 0)))
            x = x.T                                                  # (2, n)
            if self.augment:
                x = x * rng.uniform(0.25, 1.25)
                if rng.random() < 0.5:
                    x = x[::-1]
            stems.append(np.ascontiguousarray(x))
        return torch.from_numpy(np.stack(stems))                    # (4 stems, 2, n)


# ----------------------------------------------------------------- losses
def hf_weights(n_fft: int, alpha: float, f_lo: float = 4000.0, f_hi: float = 8000.0,
               sr: int = SAMPLE_RATE) -> torch.Tensor:
    """Per-bin weight: 1 below f_lo, rising linearly to alpha at f_hi and above,
    then rescaled to mean 1 so alpha moves emphasis without changing loss scale."""
    f = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    w = 1 + (alpha - 1) * ((f - f_lo) / (f_hi - f_lo)).clamp(0, 1)
    return w / w.mean()


class HFSTFTLoss(torch.nn.Module):
    """Multi-resolution STFT loss with high-frequency weighting.

    For each FFT size: 0.5 * spectral convergence + 0.5 * L1 of log magnitudes,
    as in Défossez et al. (2020, Demucs denoiser), with every frequency bin
    multiplied by hf_weights(alpha). Averaged over the resolutions.

    Segments whose reference vocal is silent (RMS below `silence_rms`, -50 dBFS)
    are left out: spectral convergence divides by the reference's energy, so a
    silent vocal turns any leakage into a huge loss. Those segments are still
    trained by the L1 term. Spectral convergence is computed per segment and
    capped at 10 as a further guard against near-silent references.
    """

    def __init__(self, alpha: float = 4.0, ffts=(512, 1024, 2048), silence_rms: float = 3e-3):
        super().__init__()
        self.ffts, self.silence_rms = ffts, silence_rms
        for n in ffts:
            self.register_buffer(f"w{n}", hf_weights(n, alpha)[:, None])
            self.register_buffer(f"win{n}", torch.hann_window(n))

    def forward(self, est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        est, ref = est.float(), ref.float()                                   # (batch, channels, samples)
        active = ref.pow(2).mean(dim=(1, 2)).sqrt() > self.silence_rms
        if not active.any():
            return est.sum() * 0.0                                            # no audible vocal in this batch
        est, ref = est[active], ref[active]
        b = est.shape[0]
        total = 0.0
        for n in self.ffts:
            w, win = getattr(self, f"w{n}"), getattr(self, f"win{n}")
            E = torch.stft(est.flatten(0, 1), n, n // 4, window=win, return_complex=True).abs()
            R = torch.stft(ref.flatten(0, 1), n, n // 4, window=win, return_complex=True).abs()
            E, R = E.view(b, -1, *E.shape[1:]), R.view(b, -1, *R.shape[1:])  # (batch, channels, freq, frames)
            sc = (torch.linalg.vector_norm(w * (R - E), dim=(1, 2, 3))
                  / (torch.linalg.vector_norm(w * R, dim=(1, 2, 3)) + 1e-7)).clamp(max=10).mean()
            mag = (w * (torch.log(R.clamp(min=1e-5)) - torch.log(E.clamp(min=1e-5))).abs()).mean()
            total = total + 0.5 * sc + 0.5 * mag
        return total / len(self.ffts)


# ------------------------------------------------------------- validation
def global_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    """Whole-song SDR, 10 log10(|s|^2 / |s - s_hat|^2). Fast stand-in for BSS Eval,
    used only to compare epochs; final test scores use museval (notebook 04)."""
    n = min(len(ref), len(est))
    return float(10 * np.log10((ref[:n] ** 2).sum() / (((ref[:n] - est[:n]) ** 2).sum() + 1e-12) + 1e-12))


@torch.no_grad()
def validate(bag, tracks) -> pd.DataFrame:
    """Vocal LSD per band (80 dB range) and fast SDR on each validation song.
    shifts=0 so repeated validations of the same weights give identical numbers."""
    bag.models[0].eval()
    rows = []
    for tr in tracks:
        est = vi_models.separate_demucs(bag, tr.audio, shifts=0)["vocals"]
        ref = vi_data.stem_audio(tr, "vocals")
        row = {"track": tr.name, "vocals_SDR_fast": global_sdr(ref, est)}
        row.update({f"vocals_LSD_{b}": v for b, v in vi_spectral.bandwise_lsd(ref, est).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def select_epoch(history: pd.DataFrame, sdr_tolerance_db: float = 0.2) -> int:
    """Selection rule, fixed before training: among validated epochs (epoch 0 =
    pretrained), take the lowest median 8-16 kHz LSD whose median fast SDR is
    no more than `sdr_tolerance_db` below the pretrained model's."""
    h = history.dropna(subset=["vocals_LSD_8-16k"])            # epochs that were validated
    ok = h[h.vocals_SDR_fast >= h.loc[h.epoch == 0, "vocals_SDR_fast"].iloc[0] - sdr_tolerance_db]
    return int(ok.loc[ok["vocals_LSD_8-16k"].idxmin(), "epoch"])


# ------------------------------------------------------------ checkpoints
def save_checkpoint(path, model, opt, scaler, epoch: int, history: pd.DataFrame, cfg: dict):
    tmp = f"{path}.tmp"                         # write then rename: a disconnect never leaves half a file
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "epoch": epoch, "history": history.to_dict("records"), "cfg": cfg}, tmp)
    os.replace(tmp, path)


def save_weights(path, model):
    tmp = f"{path}.tmp"
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, path)


def load_finetuned(weights_path: str | Path):
    """Pretrained HT Demucs bag with the fine-tuned weights loaded, ready for
    vi_models.separate_demucs."""
    bag = vi_models.load_htdemucs("htdemucs")
    bag.models[0].load_state_dict(torch.load(weights_path, map_location=vi_models.device()))
    return bag.eval()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2))
