"""Bedrock Converse client with per-call cost accounting and a hard budget stop.

Auth: boto3 reads AWS_BEARER_TOKEN_BEDROCK (Bedrock API key) from the env,
which src/utils/config.py loads from .env.
"""
from __future__ import annotations

import json
import random
import threading
import time
from datetime import datetime, timezone

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from . import config


class BudgetExceeded(RuntimeError):
    pass


class CostLedger:
    """Append-only JSONL ledger; the running total survives restarts."""

    def __init__(self, path=config.COST_LEDGER, cap=config.BUDGET_CAP_USD):
        self.path = path
        self.cap = cap
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.total = 0.0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self.total += json.loads(line)["usd"]

    def check(self) -> None:
        if self.total >= self.cap:
            raise BudgetExceeded(f"Budget cap reached: ${self.total:.4f} >= ${self.cap:.2f}")

    def add(self, usd: float, **meta) -> None:
        with self._lock:
            self.total += usd
            rec = {"ts": datetime.now(timezone.utc).isoformat(), "usd": round(usd, 8), **meta}
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")


LEDGER = CostLedger()

_client = None
_client_lock = threading.Lock()


def client():
    global _client
    with _client_lock:
        if _client is None:
            _client = boto3.client(
                "bedrock-runtime",
                region_name=config.AWS_REGION,
                config=Config(retries={"max_attempts": 2, "mode": "standard"},
                              read_timeout=120, max_pool_connections=32),
            )
    return _client


def call_cost(model_id: str, tier: str, in_tok: int, out_tok: int) -> float:
    price = config.PRICES_PER_M.get((model_id, tier))
    if price is None:
        raise KeyError(f"No price for {model_id} / {tier}; add it to config.PRICES_PER_M")
    return (in_tok * price[0] + out_tok * price[1]) / 1e6


_RETRYABLE = {"ThrottlingException", "ServiceUnavailableException", "ModelNotReadyException",
              "InternalServerException", "ModelErrorException"}


def converse(model: dict, messages: list, system: str | None = None, tools: dict | None = None,
             max_tokens: int = 400, temperature: float = 0.0, purpose: str = "",
             max_retries: int = 8) -> dict:
    """One Converse call. `model` is an entry of config.TARGET_MODELS/JUDGE_MODELS."""
    LEDGER.check()
    kw = dict(modelId=model["id"], messages=messages,
              inferenceConfig={"maxTokens": max_tokens, "temperature": temperature},
              serviceTier={"type": model.get("tier", "default")})
    if system:
        kw["system"] = [{"text": system}]
    if tools:
        kw["toolConfig"] = tools
    if model.get("extra"):
        kw["additionalModelRequestFields"] = model["extra"]
    for attempt in range(max_retries):
        try:
            t0 = time.time()
            resp = client().converse(**kw)
            latency = time.time() - t0
            break
        except ClientError as e:
            code = e.response["Error"]["Code"]
            if code in _RETRYABLE and attempt < max_retries - 1:
                time.sleep(min(60, 2 ** attempt + random.random() * 2))
                continue
            raise
    usage = resp["usage"]
    tier = (resp.get("serviceTier") or {}).get("type", model.get("tier", "default"))
    usd = call_cost(model["id"], tier, usage["inputTokens"], usage["outputTokens"])
    LEDGER.add(usd, model=model["id"], tier=tier, purpose=purpose,
               in_tok=usage["inputTokens"], out_tok=usage["outputTokens"])
    resp["_usd"] = usd
    resp["_latency"] = latency
    resp["_tier"] = tier
    return resp
