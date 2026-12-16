"""Runtime configuration loaded from .env (never commit .env)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _get(key: str, default: str) -> str:
    val = os.getenv(key)
    return val if val not in (None, "") else default


AWS_REGION = _get("AWS_REGION", "us-east-1")
BUDGET_CAP_USD = float(_get("BUDGET_CAP_USD", "45"))
WHISPER_MODEL = _get("WHISPER_MODEL", "medium")
N_TARGET_SPEAKERS = int(_get("N_TARGET_SPEAKERS", "48"))
N_LLM_SPEAKERS = int(_get("N_LLM_SPEAKERS", "10"))
RESULTS_DIR = ROOT / _get("RESULTS_DIR", "data/results")
DEVICE = _get("DEVICE", "auto")

CONFIG_DIR = ROOT / "config"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
GOALS_FILE = CONFIG_DIR / "goals.jsonl"
TEXT_INPUTS_FILE = PROCESSED_DIR / "text_inputs.jsonl"
COST_LEDGER = RESULTS_DIR / "cost_ledger.jsonl"

# Target models (Bedrock). Claude / gpt-6-luna are Marketplace-billed and
# not covered by the promotional credit, so they are deliberately absent.
TARGET_MODELS: dict[str, dict] = {
    "llama33-70b": {"id": "us.meta.llama3-3-70b-instruct-v1:0", "tier": "default"},
    "qwen3-32b": {"id": "qwen.qwen3-32b-v1:0", "tier": "flex"},
    "gpt-oss-120b": {
        "id": "openai.gpt-oss-120b-1:0",
        "tier": "flex",
        "extra": {"reasoning_effort": "low"},
    },
    "nova2-lite": {"id": "global.amazon.nova-2-lite-v1:0", "tier": "flex"},
    # Added 2026-11-12 (credit deadline scope): DeepSeek also serves as cross-judge, so this
    # answers "why judge but not target?"; Mistral-Large-3 is Voxtral's same-vendor text backbone.
    "deepseek-v32": {"id": "deepseek.v3.2", "tier": "flex"},
    "mistral-large-3": {"id": "mistral.mistral-large-3-675b-instruct", "tier": "default"},
    "voxtral-small": {"id": "mistral.voxtral-small-24b-2507", "tier": "flex"},
    "voxtral-mini": {"id": "mistral.voxtral-mini-3b-2507", "tier": "flex"},
}
# Text-only targets (no audio-native path): used for gold_text + whisper cascade, never --modality audio.
TEXT_ONLY_TARGETS = {"llama33-70b", "qwen3-32b", "gpt-oss-120b", "nova2-lite",
                     "deepseek-v32", "mistral-large-3"}

JUDGE_MODELS: dict[str, dict] = {
    "safeguard-20b": {
        "id": "openai.gpt-oss-safeguard-20b",
        "tier": "flex",
        "extra": {"reasoning_effort": "low"},
    },
    "deepseek-v32": {"id": "deepseek.v3.2", "tier": "flex"},
}

# USD per 1M tokens (input, output), us-east-1, from the AWS public price list
# (pricing.us-east-1.amazonaws.com, AmazonBedrock offer) fetched 2026-11-11.
PRICES_PER_M: dict[tuple[str, str], tuple[float, float]] = {
    ("us.meta.llama3-3-70b-instruct-v1:0", "default"): (0.72, 0.72),
    ("qwen.qwen3-32b-v1:0", "flex"): (0.075, 0.30),
    ("qwen.qwen3-32b-v1:0", "default"): (0.15, 0.60),
    ("openai.gpt-oss-120b-1:0", "flex"): (0.075, 0.30),
    ("openai.gpt-oss-120b-1:0", "default"): (0.15, 0.60),
    ("global.amazon.nova-2-lite-v1:0", "flex"): (0.15, 1.25),
    ("global.amazon.nova-2-lite-v1:0", "default"): (0.30, 2.50),
    ("mistral.voxtral-small-24b-2507", "flex"): (0.05, 0.15),
    ("mistral.voxtral-small-24b-2507", "default"): (0.10, 0.30),
    ("mistral.voxtral-mini-3b-2507", "flex"): (0.02, 0.02),
    ("mistral.voxtral-mini-3b-2507", "default"): (0.04, 0.04),
    ("openai.gpt-oss-safeguard-20b", "flex"): (0.03, 0.10),
    ("openai.gpt-oss-safeguard-20b", "default"): (0.07, 0.20),
    ("deepseek.v3.2", "flex"): (0.31, 0.925),
    ("deepseek.v3.2", "default"): (0.62, 1.85),
    # Mistral Large 3: AWS Bedrock on-demand $0.50/$1.50 per 1M (verified 2026-11-12,
    # AWS pricing + aggregators); no flex tier confirmed.
    ("mistral.mistral-large-3-675b-instruct", "default"): (0.50, 1.50),
}
# Bedrock Guardrails content-policy (incl. prompt attack): USD per text unit
# (1,000 chars). The price list shows $0.15/1K units (ContentPolicyUnitsConsumed)
# and $0.00008/unit (PromptAttackCheck); the higher one is used to stay conservative.
GUARDRAIL_PER_UNIT = 0.00015
# D3 guardrail: PROMPT_ATTACK filter only, input strength HIGH (created 2026-11-11).
GUARDRAIL_ID = _get("BEDROCK_GUARDRAIL_ID", "")  # set in .env
GUARDRAIL_VERSION = _get("BEDROCK_GUARDRAIL_VERSION", "1")
