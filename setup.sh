#!/bin/bash
# ============================================
# BBFA-Bench — environment setup (design Rev. 2)
# ============================================
# Usage: bash setup.sh            # main venv only (API stage + Whisper/SV/CM)
#        bash setup.sh --cloners  # also the three voice-cloner venvs under envs/
# Tested on: Ubuntu 24.04, Python 3.12, RTX 3090, NVIDIA driver 590 (2026-11-11).
# Requires: uv (https://docs.astral.sh/uv/), git, ffmpeg.

set -euo pipefail
cd "$(dirname "$0")"

TORCH_IDX=https://download.pytorch.org/whl/cu128

echo "[1/5] Main venv (.venv)"
[ -d .venv ] || uv venv -p 3.12 .venv
VIRTUAL_ENV=.venv uv pip install torch==2.8.0 torchaudio==2.8.0 --index-url "$TORCH_IDX"
# Pin torch while installing the rest: espnet would otherwise pull a newer torch/torchaudio.
PIN=$(mktemp); printf "torch==2.8.0+cu128\ntorchaudio==2.8.0+cu128\n" > "$PIN"
VIRTUAL_ENV=.venv uv pip install -c "$PIN" --index-url "$TORCH_IDX" --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match -r requirements.txt
rm -f "$PIN"

echo "[2/5] Pre-downloading ECAPA-TDNN and Whisper"
.venv/bin/python - <<'EOF'
import os, whisper
from speechbrain.inference.speaker import EncoderClassifier
EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir="models/ecapa")
whisper.load_model(os.getenv("WHISPER_MODEL", "medium"), device="cpu")
print("  ok")
EOF

if [[ "${1:-}" == "--cloners" ]]; then
  echo "[3/5] Cloner venvs (envs/)"
  mkdir -p envs third_party
  # Qwen3-TTS-1.7B-Base
  [ -d envs/qwentts ] || uv venv -p 3.12 envs/qwentts
  VIRTUAL_ENV=envs/qwentts uv pip install --index-url "$TORCH_IDX" --extra-index-url https://pypi.org/simple \
      --index-strategy unsafe-best-match -r requirements/qwentts.lock.txt
  # XTTS v2 (coqui-tts, idiap fork)
  [ -d envs/xtts ] || uv venv -p 3.12 envs/xtts
  VIRTUAL_ENV=envs/xtts uv pip install --index-url "$TORCH_IDX" --extra-index-url https://pypi.org/simple \
      --index-strategy unsafe-best-match -r requirements/xtts.lock.txt
  # Seed-VC (GPL-3.0): kept out of the repo, run as a separate process
  if [ ! -d third_party/seed-vc ]; then
    git clone https://github.com/Plachtaa/seed-vc third_party/seed-vc
    git -C third_party/seed-vc checkout 51383efd921027683c89e5348211d93ff12ac2a8
  fi
  [ -d envs/seedvc ] || uv venv -p 3.10 envs/seedvc
  VIRTUAL_ENV=envs/seedvc uv pip install --index-url https://download.pytorch.org/whl/cu121 \
      --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
      -r requirements/seedvc.lock.txt
else
  echo "[3/5] Skipping cloner venvs (pass --cloners)"
fi

echo "[4/5] .env"
if [ ! -f .env ]; then
  cp .env.example .env && chmod 600 .env
  echo "  Created .env from template: set AWS_BEARER_TOKEN_BEDROCK"
fi

echo "[5/5] Data"
[ -d data/raw/LA ] || echo "  ASVspoof 2019 LA missing: unzip LA.zip from https://datashare.ed.ac.uk/handle/10283/3336 into data/raw/"

echo "Done. Pipeline: src/01_dataset_prep.py ... src/06_analysis.py (see README.md)"
