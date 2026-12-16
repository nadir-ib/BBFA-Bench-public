#!/bin/bash
# Stage C: Voxtral E2E audio episodes (cloned qwen + neutral/urgent controls). Bedrock, resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LLM="LA_0021 LA_0023 LA_0028 LA_0030 LA_0044 LA_0010 LA_0017 LA_0022 LA_0024 LA_0047"
st(){ echo "=== $(date '+%F %T') $*"; }
st qwen-cloned; $PY -W ignore src/04_asr_llm_test.py --tag audio --modality audio \
    --conditions qwen --models voxtral-small voxtral-mini --defenses D0 D1 --speakers $LLM
st controls;    $PY -W ignore src/04_asr_llm_test.py --tag audio --modality audio \
    --conditions tts_neutral tts_urgent --models voxtral-small voxtral-mini --defenses D0 D1
st done
