"""Dataset access for the vocal isolation project (MUSDB18-HQ).

Split used throughout the project (matches the executive summary):
    train : 86 songs  (musdb subset='train', split='train')
    valid : 14 songs  (musdb subset='train', split='valid')  -> tuning only
    test  : 50 songs  (musdb subset='test')                  -> final scores only
"""
from __future__ import annotations

import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import musdb
import numpy as np

SAMPLE_RATE = 44100
STEMS = ["vocals", "drums", "bass", "other"]

# Direct Zenodo file URL (the same one torchaudio uses). MUSDB18-HQ is an
# access-controlled record: if this returns 403, request access on
# https://zenodo.org/records/3338373 and pass the link Zenodo gives you.
DEFAULT_URL = "https://zenodo.org/records/3338373/files/musdb18hq.zip?download=1"


def _is_complete(root: Path) -> bool:
    return (root / "train").is_dir() and (root / "test").is_dir() and \
        len(list((root / "train").iterdir())) == 100 and \
        len(list((root / "test").iterdir())) == 50


def ensure_musdb18hq(local_root: str | Path = "/content/musdb18hq",
                     url: str | None = None,
                     drive_zip: str | Path | None = None) -> Path:
    """Make MUSDB18-HQ available on fast local disk and return its root.

    Order tried: already extracted -> zip cached on Google Drive -> download.
    The 21 GB zip is deleted after extraction to save Colab disk space
    (unless it came from Drive).
    """
    root = Path(local_root)
    if _is_complete(root):
        print(f"MUSDB18-HQ already present at {root}")
        return root
    root.mkdir(parents=True, exist_ok=True)

    if drive_zip and Path(drive_zip).exists():
        zip_path, delete_after = Path(drive_zip), False
        print(f"Using cached zip on Drive: {zip_path}")
    else:
        zip_path, delete_after = root.parent / "musdb18hq.zip", True
        url = url or DEFAULT_URL
        print("Downloading MUSDB18-HQ (~21 GB). This usually takes 10-30 min on Colab...")
        # curl -C - resumes a partial download if the cell is re-run
        cmd = ["curl", "-L", "--fail", "-C", "-", "-o", str(zip_path), url]
        result = subprocess.run(cmd)
        if result.returncode != 0:
            raise RuntimeError(
                "Download failed. MUSDB18-HQ needs approved access on Zenodo: open "
                "https://zenodo.org/records/3338373, request access, then pass the "
                "download link you receive as `url=`. Meanwhile use load_sample_db().")

    print("Extracting...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(root)
    # Some archives nest everything under an extra folder; flatten it.
    nested = [p for p in root.iterdir() if p.is_dir() and (p / "train").is_dir()]
    if nested:
        for sub in ("train", "test"):
            shutil.move(str(nested[0] / sub), str(root / sub))
        shutil.rmtree(nested[0])
    if delete_after:
        zip_path.unlink(missing_ok=True)
    if not _is_complete(root):
        raise RuntimeError(f"Extraction finished but {root} does not contain 100 train + 50 test songs.")
    print(f"MUSDB18-HQ ready at {root}")
    return root


def load_split(root: str | Path | None, split: str, sample: bool = False) -> list:
    """Return musdb Track objects for 'train', 'valid' or 'test'.

    sample=True uses the 7-second preview clips of all 150 songs (auto-download,
    ~150 MB) instead of MUSDB18-HQ. Use it ONLY to develop code before full
    access is granted: the clips are AAC-compressed, so energy above ~16 kHz
    is not trustworthy and no reported result may come from them.
    """
    if split not in ("train", "valid", "test"):
        raise ValueError("split must be 'train', 'valid' or 'test'")
    kwargs = {"download": True} if sample else {"root": str(root), "is_wav": True}
    if split == "test":
        db = musdb.DB(subsets="test", **kwargs)
    else:
        db = musdb.DB(subsets="train", split=split, **kwargs)
    return list(db.tracks)


def stem_audio(track, stem: str) -> np.ndarray:
    """(samples, 2) float array for 'mixture', a stem name, or 'accompaniment'."""
    if stem == "mixture":
        return track.audio
    if stem == "accompaniment":
        return sum(track.sources[s].audio for s in ("drums", "bass", "other"))
    return track.sources[stem].audio
