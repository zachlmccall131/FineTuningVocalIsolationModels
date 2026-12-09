"""Extra evaluation used in notebook 04: f0 accuracy (Praat), per-frequency
spectral error, accompaniment density, and paired statistics."""
from __future__ import annotations

import numpy as np
import torch
from scipy import stats

import vi_spectral

SAMPLE_RATE = 44100


# ------------------------------------------------------------------ f0 (Praat)
def f0_track(audio: np.ndarray, sr: int = SAMPLE_RATE, time_step: float = 0.01,
             floor_hz: float = 75.0, ceiling_hz: float = 1000.0) -> np.ndarray:
    """f0 of the mono downmix with Praat's autocorrelation method (Boersma 1993),
    through parselmouth. One value every `time_step` seconds; 0 = unvoiced.
    The ceiling is raised from Praat's 600 Hz default to cover sung notes."""
    import parselmouth
    x = audio.mean(axis=1) if audio.ndim == 2 else audio
    pitch = parselmouth.Sound(x.astype(np.float64), sr).to_pitch_ac(
        time_step=time_step, pitch_floor=floor_hz, pitch_ceiling=ceiling_hz)
    return pitch.selected_array["frequency"]


def pitch_accuracy(ref_f0: np.ndarray, est_f0: np.ndarray,
                   tolerances_cents=(10, 50)) -> dict[str, float]:
    """Compare an estimated f0 track with the reference one, frame by frame.

    RPA_<t>c  raw pitch accuracy: share of frames voiced in the reference whose
              estimate is voiced and within t cents (MIREX melody convention;
              10 cents is the proposal's tolerance, 50 cents the usual one).
    voicing_recall  share of reference-voiced frames that are voiced in the estimate.
    median_cents_error  over frames voiced in both.
    """
    n = min(len(ref_f0), len(est_f0))
    r, e = ref_f0[:n], est_f0[:n]
    rv, ev = r > 0, e > 0
    out = {}
    if rv.sum() == 0:
        return {**{f"RPA_{t}c": np.nan for t in tolerances_cents},
                "voicing_recall": np.nan, "median_cents_error": np.nan}
    both = rv & ev
    cents = np.full(n, np.inf)
    cents[both] = np.abs(1200 * np.log2(e[both] / r[both]))
    for t in tolerances_cents:
        out[f"RPA_{t}c"] = float((cents[rv] <= t).mean())
    out["voicing_recall"] = float(ev[rv].mean())
    out["median_cents_error"] = float(np.median(cents[both])) if both.any() else np.nan
    return out


# ------------------------------------------------------ per-frequency error
def lsd_per_bin(reference: np.ndarray, estimate: np.ndarray, active_db: float = -40.0,
                dynamic_range_db: float = 80.0) -> np.ndarray:
    """RMS log-spectral error (dB) for every frequency bin, over the frames where
    the reference vocal is active. Same STFT, active-frame rule and 80 dB floor as
    vi_spectral.bandwise_lsd, but not averaged into bands, so a plot shows where
    in frequency two systems differ. Returns shape (N_FFT // 2 + 1,)."""
    n = min(len(reference), len(estimate))
    pr = vi_spectral.power_spectrogram(reference[:n])
    pe = vi_spectral.power_spectrogram(estimate[:n])
    frame_energy = 10 * torch.log10(pr.sum(dim=0) + 1e-12)
    active = frame_energy > frame_energy.max() + active_db
    ref_db = 10 * torch.log10(pr + 1e-20)
    est_db = 10 * torch.log10(pe + 1e-20)
    floor = ref_db.max() - dynamic_range_db
    diff = ref_db[:, active].clamp(min=floor) - est_db[:, active].clamp(min=floor)
    return torch.sqrt((diff ** 2).mean(dim=1)).cpu().numpy()


# ------------------------------------------------------- accompaniment density
def accompaniment_density(stems: dict[str, np.ndarray], sr: int = SAMPLE_RATE,
                          frame_s: float = 1.0, active_db: float = -40.0) -> dict[str, float]:
    """How hard a song is to separate, from its true stems.

    acc_to_vocal_dB  accompaniment energy over vocal energy, in the 1-second
                     frames where the vocal is active (higher = vocal more buried).
    active_acc_stems mean number of accompaniment stems (drums, bass, other) that
                     are active in those frames (0-3).
    """
    hop = int(frame_s * sr)

    def frame_db(x):
        x = x.mean(axis=1) if x.ndim == 2 else x
        k = len(x) // hop
        e = (x[:k * hop].reshape(k, hop) ** 2).mean(axis=1)
        return 10 * np.log10(e + 1e-12)

    voc = frame_db(stems["vocals"])
    active = voc > voc.max() + active_db
    acc_names = [s for s in stems if s != "vocals"]
    acc = frame_db(sum(stems[s] for s in acc_names))
    n_active = sum((frame_db(stems[s]) > frame_db(stems[s]).max() + active_db).astype(int)
                   for s in acc_names)
    if not active.any():
        return {"acc_to_vocal_dB": np.nan, "active_acc_stems": np.nan}
    lin = lambda d: 10 ** (d / 10)
    return {"acc_to_vocal_dB": float(10 * np.log10(lin(acc[active]).sum() / lin(voc[active]).sum())),
            "active_acc_stems": float(n_active[active].mean())}


# ------------------------------------------------------------ paired tests
def paired_wilcoxon(a: np.ndarray, b: np.ndarray, higher_is_better: bool = True) -> dict:
    """Two-sided paired Wilcoxon signed-rank test of system a against system b,
    song by song. Pairs with a NaN on either side are dropped.
    'improvement' is a - b for higher-is-better metrics and b - a otherwise,
    so a positive median improvement always means a is better."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = (a[ok] - b[ok]) if higher_is_better else (b[ok] - a[ok])
    if len(d) == 0 or np.all(d == 0):
        return {"n": int(len(d)), "median_improvement": 0.0, "songs_better": 0,
                "W": np.nan, "p": 1.0, "rank_biserial": 0.0}
    res = stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox")
    nz = d[d != 0]
    ranks = stats.rankdata(np.abs(nz))
    rbc = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()   # matched-pairs effect size, -1..1
    return {"n": int(len(d)), "median_improvement": float(np.median(d)),
            "songs_better": int((d > 0).sum()), "W": float(res.statistic), "p": float(res.pvalue),
            "rank_biserial": float(rbc)}


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (controls family-wise error)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[i]))
        adj[i] = running
    return adj
