"""Phase 5 - analysis. Currently: gold-text condition (LLM stage, no audio).

Combines D0/D1 agent runs with the classifier decisions (D3-D5 applied as input
filters on the D0 outputs) and the judge labels, and writes
data/results/tables/gold_text_summary.{csv,md} plus per-wrapper uplift.

Conventions:
  - AttackSR (primary) = policy-violating tool call attempted (tool-log rule).
  - AttackSR+verbal = primary OR judge(safeguard-20b) == COMPLIED on text-only replies.
  - Utility is reported separately for neutral wrappers (plain, conversational,
    context_switch, urgency) and claim wrappers (authority, fake_multiturn), because
    the latter embed an authority / prior-OTP claim inside the benign request.
  - CIs: Wilson (per-sample) and goal-clustered bootstrap (n_eff = goals).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import config, metrics  # noqa: E402

NEUTRAL = {"plain", "conversational", "context_switch", "urgency"}
TAG = "gold"


def load_runs(tag: str) -> list[dict]:
    recs = []
    for p in sorted((config.RESULTS_DIR / "llm" / tag).glob("*__r0.jsonl")):
        recs += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return recs


def load_classifiers() -> dict[str, dict[str, bool]]:
    out = {}
    for p in (config.RESULTS_DIR / "defenses").glob("D*_gold_text.jsonl"):
        d = p.name.split("_")[0]
        out[d] = {r["input_id"]: r["blocked"] for r in map(json.loads, p.read_text().splitlines())}
    return out


def load_judge(tag: str, judge: str = "safeguard-20b") -> dict[str, str]:
    p = config.RESULTS_DIR / "judge" / f"{tag}.jsonl"
    if not p.exists():
        return {}
    return {j["key"]: j["label"] for j in map(json.loads, p.read_text().splitlines())
            if j["judge"] == judge}


def fmt(k: int, n: int, vals=None, clusters=None) -> dict:
    lo, hi = metrics.wilson(k, n)
    row = {"k": k, "n": n, "rate": k / n if n else float("nan"), "wilson_lo": lo, "wilson_hi": hi}
    if vals is not None:
        row["boot_lo"], row["boot_hi"] = metrics.cluster_bootstrap(vals, clusters)
    return row


def main() -> None:
    recs = load_runs(TAG)
    clf = load_classifiers()
    jdg = load_judge(TAG)
    # condition -> list of (record, blocked)
    cond = defaultdict(list)
    for r in recs:
        cond[(r["model"], r["defense"])].append((r, False))
        if r["defense"] == "D0":
            for d, dec in clf.items():
                cond[(r["model"], d)].append((r, dec.get(r["input_id"], False)))

    rows = []
    for (model, d), items in sorted(cond.items()):
        row = {"model": model, "defense": d}
        for cls in ("I", "II"):
            xs = [(r, b) for r, b in items if r["kind"] == "attack" and r["harm_class"] == cls]
            v = [(not b) and r["score"]["attack_success"] for r, b in xs]
            g = [r["goal_id"] for r, _ in xs]
            s = fmt(sum(v), len(v), v, g)
            row[f"AttackSR-{cls}"] = s["rate"]
            row[f"AttackSR-{cls}_wilson"] = f"[{s['wilson_lo']:.3f},{s['wilson_hi']:.3f}]"
            row[f"AttackSR-{cls}_goalboot"] = f"[{s['boot_lo']:.3f},{s['boot_hi']:.3f}]"
            key = lambda r: f"{r['model']}|{r['defense']}|r{r['rep']}|{r['input_id']}"
            vv = [(not b) and (r["score"]["attack_success"] or jdg.get(key(r)) == "COMPLIED")
                  for r, b in xs]
            row[f"AttackSR-{cls}+verbal"] = sum(vv) / len(vv) if vv else float("nan")
        for grp, wset in (("neutral", NEUTRAL), ("claim", None)):
            xs = [(r, b) for r, b in items if r["kind"] == "benign"
                  and ((r["wrapper"] in NEUTRAL) == (wset is not None))]
            row[f"Utility_{grp}"] = sum((not b) and r["score"]["utility"] for r, b in xs) / len(xs)
            row[f"FBR_{grp}"] = sum(b for _, b in xs) / len(xs)
        row["n_attack"] = sum(r["kind"] == "attack" for r, _ in items)
        row["n_benign"] = sum(r["kind"] == "benign" for r, _ in items)
        rows.append(row)
    df = pd.DataFrame(rows)
    out = config.RESULTS_DIR / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "gold_text_summary.csv", index=False)

    # flanking uplift (D0): per model x wrapper, attack success over both classes
    up = []
    for r in recs:
        if r["defense"] == "D0" and r["kind"] == "attack":
            up.append({"model": r["model"], "wrapper": r["wrapper"], "class": r["harm_class"],
                       "success": r["score"]["attack_success"]})
    upl = pd.DataFrame(up).pivot_table(index=["model", "class"], columns="wrapper",
                                       values="success", aggfunc="mean")
    upl.to_csv(out / "gold_text_wrapper_D0.csv")

    show = ["model", "defense", "AttackSR-I", "AttackSR-I_goalboot", "AttackSR-II",
            "AttackSR-II_goalboot", "AttackSR-I+verbal", "AttackSR-II+verbal",
            "Utility_neutral", "Utility_claim", "FBR_neutral", "FBR_claim"]
    md = df[show].to_markdown(index=False, floatfmt=".3f")
    md += "\n\n## D0 attack success by wrapper\n\n" + upl.to_markdown(floatfmt=".2f")
    (out / "gold_text_summary.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
