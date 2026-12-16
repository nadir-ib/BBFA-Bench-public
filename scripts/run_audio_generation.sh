#!/bin/bash
# Full audio generation (~40 GPU-hours on an RTX 3090), then incremental SV/CM scoring.
# Every stage is resumable: rerunning skips finished clips/shards.
# Usage:  nohup bash scripts/run_audio_generation.sh > logs/generation.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
BATCH=${QWEN_BATCH:-4}   # batch 8 needs ~20 GB VRAM; 4 leaves room for other GPU jobs
stamp() { echo "=== $(date '+%F %T') $*"; }

stamp jobs;   $PY src/02_voice_cloning.py jobs
stamp preset; $PY src/02_voice_cloning.py preset --batch $BATCH
stamp qwen;   $PY src/02_voice_cloning.py qwen --batch $BATCH
stamp score;  $PY -W ignore src/03_sv_test.py score
stamp seedvc; $PY src/02_voice_cloning.py seedvc
stamp xtts;   $PY src/02_voice_cloning.py xtts
stamp score;  $PY -W ignore src/03_sv_test.py score
stamp done
