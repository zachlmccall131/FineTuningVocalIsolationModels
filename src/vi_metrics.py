"""Evaluation metrics: BSS Eval SDR (museval, SiSEC 2018 protocol) and
band-wise log-spectral distance."""
from __future__ import annotations

import museval
import numpy as np

from vi_spectral import bandwise_lsd


def score_track(track, estimates: dict[str, np.ndarray]) -> dict[str, float]:
    """Score one song. `estimates` must hold 'vocals' and 'accompaniment'.

    SDR follows the SiSEC 2018 convention: BSS Eval v4 on 1-second windows,
    then the median over windows (silent windows give NaN and are skipped).
    """
    n = len(track.audio)
    est = {k: _fit_length(v, n) for k, v in estimates.items()}
    store = museval.eval_mus_track(track, est)
    df = store.df
    out = {"track": track.name}
    for target in ("vocals", "accompaniment"):
        for metric in ("SDR", "SIR", "SAR"):
            vals = df[(df.target == target) & (df.metric == metric)].score
            out[f"{target}_{metric}"] = float(np.nanmedian(vals))
    for band, val in bandwise_lsd(track.sources["vocals"].audio, est["vocals"]).items():
        out[f"vocals_LSD_{band}"] = val
    return out


def _fit_length(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.pad(x, ((0, n - len(x)), (0, 0)))
