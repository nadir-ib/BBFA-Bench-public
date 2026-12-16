"""Speaker-verification embedders used by 03_sv_test.py.

SV-1  SpeechBrain ECAPA-TDNN (spkrec-ecapa-voxceleb), comparable with SASV 2022 / ASVspoof 5.
SV-2  ESPnet ECAPA on a jointly fine-tuned WavLM-Large front-end
      (espnet/voxcelebs12_ecapa_wavlm_joint). CAM++ is deliberately not used: CosyVoice and
      Seed-VC use CAM++ internally, which would hand the attacker a white-box advantage.

Scoring: cosine between L2-normalised embeddings; speaker model = normalised mean of the
normalised enrolment embeddings.
"""
from __future__ import annotations

import contextlib
import os

import numpy as np
import torch

from . import config

MAX_SEC = 20    # longer clips are truncated (ASVspoof utterances are 1-10 s)


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


@contextlib.contextmanager
def _cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class ECAPA:
    name = "ecapa"

    def __init__(self, device: str = "cuda"):
        from speechbrain.inference.speaker import EncoderClassifier
        self.m = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(config.ROOT / "models/ecapa"),
            run_opts={"device": device})
        self.device = device

    @torch.inference_mode()
    def embed(self, wav: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(wav[: MAX_SEC * 16000]).unsqueeze(0).to(self.device)
        return _l2(self.m.encode_batch(x).squeeze().float().cpu().numpy())


class WavLMECAPA:
    name = "wavlm_ecapa"

    def __init__(self, device: str = "cuda"):
        from espnet2.bin.spk_inference import Speech2Embedding
        # The model config downloads WavLM-Large to ./hub: load from models/ so it lands in
        # models/hub (already cached there).
        (config.ROOT / "models").mkdir(exist_ok=True)
        with _cwd(config.ROOT / "models"):
            self.m = Speech2Embedding.from_pretrained(
                model_tag="espnet/voxcelebs12_ecapa_wavlm_joint", device=device)

    @torch.inference_mode()
    def embed(self, wav: np.ndarray) -> np.ndarray:
        e = self.m(wav[: MAX_SEC * 16000].astype(np.float32))
        return _l2(e.squeeze().float().cpu().numpy())


SV_MODELS = {"ecapa": ECAPA, "wavlm_ecapa": WavLMECAPA}


def speaker_model(enrol_embs: np.ndarray) -> np.ndarray:
    return _l2(_l2(enrol_embs).mean(0))
