# Isolating Vocal Stems from Mastered Music with Deep Learning Models
EE 4331 Machine Learning for Engineers · Texas State University · Zach McCall

Compares four vocal separation systems on MUSDB18-HQ — RPCA, Open-Unmix,
pretrained Hybrid Transformer Demucs, and HT Demucs fine-tuned with a
high-frequency-weighted spectral loss — using vocal SDR (BSS Eval) and
band-wise log-spectral distance, and f0 accuracy (Praat).

## Running (Google Colab)
1. Upload this whole `vocal_isolation` folder to `MyDrive/vocal_isolation`.
2. Open a notebook from `notebooks/` in Colab, set *Runtime → T4 GPU*, run all cells in order.
3. MUSDB18-HQ (Zenodo, access-controlled, 21 GB) is downloaded by notebook 01;
   see the dataset cell for options.

## Layout
| Path | Contents |
|---|---|
| `notebooks/01_setup_and_exploration.ipynb` | Environment, dataset, stem spectra, first HT Demucs check |
| `notebooks/02_baselines.ipynb` | RPCA, Open-Unmix, pretrained HT Demucs on the 14 validation + 50 test songs (resumable) |
| `notebooks/03_finetune.ipynb` | Fine-tunes HT Demucs (proposed run + 2 controls), picks epochs on validation songs, resumable |
| `notebooks/04_evaluation.ipynb` | Final test-set scoring (BSS Eval, LSD, Praat f0), Wilcoxon tests, error-vs-frequency, accompaniment-density analysis, report figures (resumable) |
| `src/vi_data.py` | MUSDB18-HQ download and train/valid/test split |
| `src/vi_spectral.py` | Spectra, band energy, band-wise log-spectral distance |
| `src/vi_models.py` | RPCA, Open-Unmix, and HT Demucs loading and full-song separation |
| `src/vi_train.py` | Training segments + augmentation, HF-weighted STFT loss, validation, checkpoints |
| `src/vi_eval.py` | f0 accuracy (Praat), per-frequency error, accompaniment density, paired Wilcoxon + Holm |
| `src/vi_metrics.py` | SDR/SIR/SAR (museval, SiSEC 2018 protocol) + LSD |
| `results/` | CSVs and figures written by the notebooks |

## Split
86 train / 14 validation (official musdb validation list) / 50 test.
Hyperparameters are chosen on validation songs only; test songs are used once, for final scores.
