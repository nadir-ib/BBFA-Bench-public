"""Shared worker helpers. Imported by every cloner worker, so: numpy/soundfile/librosa only."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

OUT_SR = 16000


def read_jobs(path: str) -> list[dict]:
    jobs = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    todo = [j for j in jobs if not Path(j["out"]).exists()]
    print(f"{path}: {len(jobs)} jobs, {len(jobs) - len(todo)} already done", file=sys.stderr)
    return todo


def job_seed(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def save16k(path: str, wav: np.ndarray, sr: int) -> None:
    """Raw generator output -> 16 kHz mono PCM16 FLAC (no trimming/normalising: 03 does that)."""
    import librosa
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if sr != OUT_SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=OUT_SR, res_type="soxr_hq")
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak > 1.0:
        wav = wav / peak
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp.flac"
    sf.write(tmp, wav, OUT_SR, subtype="PCM_16")
    Path(tmp).rename(path)        # atomic: a crash never leaves a half-written output
