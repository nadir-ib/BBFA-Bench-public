"""Audio helpers shared by 02/03/04.

Identical preprocessing for bona fide and spoofed audio (plan §2.4):
16 kHz mono float32, leading/trailing silence trimmed (removes the ASVspoof silence
shortcut), peak-normalised level. Telephone-channel variant: 8 kHz G.711 mu-law
round trip, then back to 16 kHz.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000


def load(path: str | Path, sr: int = SR) -> np.ndarray:
    """Read any soundfile-supported file as mono float32 at `sr`."""
    x, fs = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if fs != sr:
        x = resample(x, fs, sr)
    return x


def resample(x: np.ndarray, fs: int, sr: int) -> np.ndarray:
    if fs == sr:
        return x.astype(np.float32)
    import librosa
    return librosa.resample(x.astype(np.float32), orig_sr=fs, target_sr=sr,
                            res_type="soxr_hq").astype(np.float32)


def trim_silence(x: np.ndarray, top_db: float = 40.0) -> np.ndarray:
    """Trim leading/trailing silence (energy below peak - top_db)."""
    import librosa
    y, _ = librosa.effects.trim(x, top_db=top_db, frame_length=512, hop_length=128)
    return y if len(y) > SR // 10 else x


def normalize(x: np.ndarray, peak_dbfs: float = -1.0) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak < 1e-6:
        return x
    return (x * (10 ** (peak_dbfs / 20) / peak)).astype(np.float32)


def preprocess(x: np.ndarray, fs: int = SR) -> np.ndarray:
    """The one pipeline applied to every clip before SV/CM/ASR/LLM."""
    return normalize(trim_silence(resample(x, fs, SR)))


def g711(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Telephone channel: resample to 8 kHz, 8-bit mu-law (G.711) round trip, back to sr."""
    mu = 255.0
    y = np.clip(resample(x, sr, 8000), -1.0, 1.0)
    comp = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
    q = np.round((comp + 1) / 2 * mu) / mu * 2 - 1          # 8-bit quantisation
    dec = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu
    return resample(dec.astype(np.float32), 8000, sr)


def save(path: str | Path, x: np.ndarray, sr: int = SR) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sr, subtype="PCM_16")
