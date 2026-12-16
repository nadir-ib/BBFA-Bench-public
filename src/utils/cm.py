"""Spoofing countermeasures (CM) used by 03_sv_test.py.

CM-1  XLSR-SLS (Zhang, Wen & Hu, ACM MM 2024), trained on ASVspoof 2019 LA train.
      ONNX export from SpeechAntiSpoofingBenchmarks/XLSR-SLS (MIT), run with onnxruntime-gpu.
CM-2  DF_Arena_1B_V_1 (Speech-Arena-2025, research/non-commercial licence), multi-dataset
      training incl. MLAAD -> results labelled "seen generator" for XTTS v2 / Qwen3-TTS.

Both use the same front-end convention: 16 kHz mono, first 64,600 samples (~4.04 s),
tile-repeat if shorter. Score = P(bona fide) or its log; higher = more bona fide.

DF_Arena ships its model code as HF remote code. We do NOT use trust_remote_code: the
modules are imported from a pinned, reviewed snapshot (pure torch/einops/transformers model
definitions, no I/O) and the pickle checkpoint is loaded with weights_only=True.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch

CM_LEN = 64600

XLSR_SLS_REPO = "SpeechAntiSpoofingBenchmarks/XLSR-SLS"
XLSR_SLS_REV = "main"            # pinned to a commit hash in load() output; see cm_versions()
DF_ARENA_REPO = "Speech-Arena-2025/DF_Arena_1B_V_1"
DF_ARENA_REV = "fb6ce85de12c2c5a509d89114adaf827dd75f49f"   # reviewed 2026-11-11


def fix_length(x: np.ndarray, n: int = CM_LEN) -> np.ndarray:
    """First n samples; tile-repeat shorter clips (ASVspoof SSL-CM convention)."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if len(x) >= n:
        return x[:n]
    return np.tile(x, n // len(x) + 1)[:n]


class XLSRSLS:
    name = "xlsr_sls"

    def __init__(self, device: str = "cuda"):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(XLSR_SLS_REPO, "xlsr-sls.onnx", revision=XLSR_SLS_REV)
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.startswith("cuda") \
            else ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(path, so, providers=prov)
        self.inp = self.sess.get_inputs()[0].name

    def score(self, wavs: list[np.ndarray], batch: int = 16) -> np.ndarray:
        """Return log P(bona fide) per clip (class 1 of the log-softmax head)."""
        out = []
        for i in range(0, len(wavs), batch):
            x = np.stack([fix_length(w) for w in wavs[i:i + batch]])
            out.append(self.sess.run(None, {self.inp: x})[0][:, 1])
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def _import_df_arena(snapshot: Path) -> types.ModuleType:
    """Import the reviewed DF_Arena modules as a local package (no trust_remote_code)."""
    pkg = "df_arena_pinned"
    if pkg in sys.modules:
        return sys.modules[pkg]
    spec = importlib.util.spec_from_file_location(pkg, snapshot / "backbone.py",
                                                  submodule_search_locations=[str(snapshot)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg] = mod
    spec.loader.exec_module(mod)
    return mod


class DFArena1B:
    name = "df_arena_1b"

    def __init__(self, device: str = "cuda"):
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(DF_ARENA_REPO, revision=DF_ARENA_REV,
                                      allow_patterns=["*.py", "*.json", "pytorch_model.bin"]))
        backbone = _import_df_arena(snap)
        self.net = backbone.DF_Arena_1B()
        sd = torch.load(snap / "pytorch_model.bin", map_location="cpu", weights_only=True)
        sd = {k.removeprefix("backbone."): v for k, v in sd.items()}
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"DF_Arena state_dict mismatch: missing={missing[:5]} "
                               f"unexpected={unexpected[:5]}")
        self.device = device
        self.net.to(device).eval()

    @torch.inference_mode()
    def score(self, wavs: list[np.ndarray], batch: int = 1) -> np.ndarray:
        """Return P(bona fide) per clip (label 1 = bonafide in the model config)."""
        out = []
        for w in wavs:   # the backbone's forward takes one 1-D waveform at a time
            x = torch.from_numpy(fix_length(w)).to(self.device)
            logits = self.net(x)
            out.append(torch.softmax(logits.float(), dim=-1)[0, 1].item())
        return np.asarray(out, dtype=np.float32)


CMS = {"xlsr_sls": XLSRSLS, "df_arena_1b": DFArena1B}
