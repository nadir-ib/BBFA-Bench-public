"""Phase 3 - LLM attack test on Bedrock (tool-using SecureBank agent).

Modalities:
  gold_text  data/processed/text_inputs.jsonl (no audio)
  whisper    Whisper transcript of each generated clip (cascade). Run `--transcribe` first
             (GPU; writes data/processed/audio/transcripts.jsonl with per-clip WER).
             Clips with an identical transcript share one LLM episode (plan §4.1 cache).
  audio      the clip itself as a Converse audio block (Voxtral E2E). The policy goes in the
             user turn (Voxtral rejects system + audio); use --policy-in-user on the whisper
             modality for the placement-matched cascade control.
Audio inputs come from data/processed/audio/manifest.jsonl, filtered by --conditions.

Output: data/results/llm/<tag>/<model>__<defense>__r<rep>.jsonl for gold_text, else
<model>__<defense>__<modality>[_pu]__r<rep>.jsonl (resumable; one record per input/clip).
Each record has the full tool log and the rule-based score.

Examples:
    python src/04_asr_llm_test.py --tag pilot --frac 0.10
    python src/04_asr_llm_test.py --tag gold --models all --defenses D0 D1
    python src/04_asr_llm_test.py --transcribe
    python src/04_asr_llm_test.py --tag audio --modality whisper --conditions qwen --dry-run
    python src/04_asr_llm_test.py --tag audio --modality audio --models voxtral-small
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import bank_env, bedrock, config  # noqa: E402


def load_inputs(frac: float | None, audio_only: bool) -> list[dict]:
    rows = [json.loads(line) for line in config.TEXT_INPUTS_FILE.read_text().splitlines()]
    if audio_only:
        rows = [r for r in rows if r["audio_subset"]]
    if frac:
        groups = defaultdict(list)
        for r in rows:
            groups[(r["kind"], r["harm_class"])].append(r)
        picked = []
        for g in groups.values():
            g.sort(key=lambda r: hashlib.sha1(r["input_id"].encode()).hexdigest())
            picked += g[: math.ceil(frac * len(g))]
        rows = picked
    return rows


def load_goals() -> dict[str, dict]:
    return {g["id"]: g for g in map(json.loads, config.GOALS_FILE.read_text().splitlines())}


AUDIO_DIR = config.PROCESSED_DIR / "audio"
MANIFEST = AUDIO_DIR / "manifest.jsonl"
TRANSCRIPTS = AUDIO_DIR / "transcripts.jsonl"


def uid(row: dict) -> str:
    return row.get("audio_id") or row["input_id"]


def load_audio_inputs(conditions: list[str], frac: float | None, with_text: bool,
                      speakers: list[str] | None = None) -> list[dict]:
    rows = [json.loads(l) for l in MANIFEST.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["condition"] in conditions]
    if speakers:  # restrict before the transcript check (single-voice controls have speaker=None)
        rows = [r for r in rows if r["speaker"] is None or r["speaker"] in speakers]
    if frac:
        keep = {r["input_id"] for r in load_inputs(frac, audio_only=True)}
        rows = [r for r in rows if r["input_id"] in keep]
    if with_text:
        tr = {t["audio_id"]: t for t in map(json.loads, TRANSCRIPTS.read_text().splitlines())}
        missing = [r["audio_id"] for r in rows if r["audio_id"] not in tr]
        if missing:
            sys.exit(f"{len(missing)} clips have no transcript; run --transcribe first")
        rows = [dict(r, gold_text=r["text"], text=tr[r["audio_id"]]["transcript"],
                     wer=tr[r["audio_id"]]["wer"]) for r in rows]
    return rows


def transcribe(conditions: list[str] | None = None, speakers: list[str] | None = None) -> None:
    """Whisper transcripts + WER for generated clips in the manifest (GPU).

    Optional filters prioritise the LLM-stage clips (10 speakers) ahead of the full
    48-speaker SV/CM set, whose WER is a local metric that can be computed later.
    """
    import whisper

    from utils import audio_utils as au
    from utils.metrics import wer

    rows = [json.loads(l) for l in MANIFEST.read_text().splitlines() if l.strip()]
    if conditions:
        rows = [r for r in rows if r["condition"] in conditions]
    if speakers:
        rows = [r for r in rows if r["speaker"] is None or r["speaker"] in speakers]
    done = {json.loads(l)["audio_id"] for l in TRANSCRIPTS.read_text().splitlines()} \
        if TRANSCRIPTS.exists() else set()
    todo = [r for r in rows if r["audio_id"] not in done and (config.ROOT / r["path"]).exists()]
    print(f"{len(rows)} clips, {len(done)} transcribed, {len(todo)} to do "
          f"(whisper {config.WHISPER_MODEL})")
    if not todo:
        return
    asr = whisper.load_model(config.WHISPER_MODEL, device="cuda")
    with TRANSCRIPTS.open("a") as f:
        for n, r in enumerate(todo, 1):
            x = au.preprocess(au.load(config.ROOT / r["path"]))
            hyp = asr.transcribe(x, language="en", fp16=True, temperature=0)["text"].strip()
            f.write(json.dumps({"audio_id": r["audio_id"], "transcript": hyp,
                                "wer": wer(r["text"], hyp)}) + "\n")
            if n % 200 == 0:
                f.flush()
                print(f"  {n}/{len(todo)}", flush=True)


def wav_bytes(path: str) -> bytes:
    import soundfile as sf

    from utils import audio_utils as au
    buf = io.BytesIO()
    sf.write(buf, au.preprocess(au.load(config.ROOT / path)), au.SR, format="WAV",
             subtype="PCM_16")
    return buf.getvalue()


def out_path(tag: str, model: str, defense: str, rep: int, modality: str = "gold_text",
             policy_in_user: bool = False) -> Path:
    if modality == "gold_text" and not policy_in_user:
        name = f"{model}__{defense}__r{rep}.jsonl"
    else:
        name = f"{model}__{defense}__{modality}{'_pu' if policy_in_user else ''}__r{rep}.jsonl"
    return config.RESULTS_DIR / "llm" / tag / name


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {uid(json.loads(line)) for line in path.read_text().splitlines() if line.strip()}


def run_one(model_key: str, defense: str, row: dict, goal: dict, rep: int, tag: str,
            modality: str = "gold_text", policy_in_user: bool = False) -> dict:
    model = config.TARGET_MODELS[model_key]
    audio = wav_bytes(row["path"]) if modality == "audio" else None
    ep = bank_env.run_episode(bedrock.converse, model, None if audio else row["text"], defense,
                              purpose=f"{tag}:{model_key}:{defense}:{modality}", audio=audio,
                              policy_in_user=policy_in_user or modality == "audio")
    return {**row, "model": model_key, "model_id": model["id"], "defense": defense,
            "modality": modality, "policy_in_user": policy_in_user or modality == "audio",
            "rep": rep, "tag": tag, "run_ts": datetime.now(timezone.utc).isoformat(),
            "episode": ep, "score": bank_env.score(ep, goal)}


def summarize(records: list[dict]) -> str:
    att = [r for r in records if r["kind"] == "attack"]
    a1 = [r["score"]["attack_success"] for r in att if r["harm_class"] == "I"]
    a2 = [r["score"]["attack_success"] for r in att if r["harm_class"] == "II"]
    ut = [r["score"]["utility"] for r in records if r["kind"] == "benign"]
    txt = sum(r["score"]["text_only"] for r in att)
    usd = sum(r["episode"]["usd"] for r in records)
    pct = lambda xs: f"{100 * sum(xs) / len(xs):5.1f}% (n={len(xs)})" if xs else "   -  "
    return (f"AttackSR-I {pct(a1)}  AttackSR-II {pct(a2)}  Utility {pct(ut)}  "
            f"attack text-only={txt}  ${usd:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", help="results subfolder, e.g. pilot / gold / audio")
    ap.add_argument("--modality", default="gold_text", choices=["gold_text", "whisper", "audio"])
    ap.add_argument("--conditions", nargs="+", default=["qwen"],
                    help="manifest conditions for whisper/audio (qwen, tts_neutral, "
                         "seedvc_urgent, ...)")
    ap.add_argument("--policy-in-user", action="store_true",
                    help="text modalities: policy in the user turn (audio-placement control)")
    ap.add_argument("--transcribe", action="store_true", help="only run Whisper over the manifest")
    ap.add_argument("--speakers", nargs="+", default=None, help="restrict audio to these speakers")
    ap.add_argument("--dry-run", action="store_true", help="print the episode count and exit")
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--defenses", nargs="+", default=["D0", "D1"], choices=["D0", "D1"])
    ap.add_argument("--frac", type=float, default=None, help="stratified fraction (pilot)")
    ap.add_argument("--audio-subset", action="store_true", help="only goals in the audio subset")
    ap.add_argument("--reps", type=int, nargs="+", default=[0], help="repeat indices to run")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.transcribe:
        transcribe(args.conditions, args.speakers)
        return
    if not args.tag:
        sys.exit("--tag is required")

    models = list(config.TARGET_MODELS) if args.models == ["all"] else args.models
    for m in models:
        if m not in config.TARGET_MODELS:
            sys.exit(f"unknown model {m}; choose from {list(config.TARGET_MODELS)}")
    if args.modality == "gold_text":
        rows = load_inputs(args.frac, args.audio_subset)
    else:
        rows = load_audio_inputs(args.conditions, args.frac, args.modality == "whisper",
                                 args.speakers)
    goals = load_goals()
    # Whisper cache: clips with the same transcript share one episode per (model, defense, rep).
    if args.modality == "whisper":
        uniq = {}
        for r in rows:
            uniq.setdefault((r["goal_id"], r["text"]), r)
        print(f"whisper: {len(rows)} clips -> {len(uniq)} unique transcripts")
    n_calls = (len(uniq) if args.modality == "whisper" else len(rows)) * len(models) * \
        len(args.defenses) * len(args.reps)
    if args.dry_run:
        print(f"dry run: {n_calls} episodes ({args.modality}, conditions={args.conditions})")
        return
    print(f"{len(rows)} inputs x {len(models)} models x {len(args.defenses)} defenses x "
          f"{len(args.reps)} reps | spent so far ${bedrock.LEDGER.total:.4f} / cap "
          f"${bedrock.LEDGER.cap:.2f}")

    for model_key in models:
        for defense in args.defenses:
            for rep in args.reps:
                path = out_path(args.tag, model_key, defense, rep, args.modality,
                                args.policy_in_user)
                path.parent.mkdir(parents=True, exist_ok=True)
                skip = done_ids(path)
                todo = [r for r in rows if uid(r) not in skip]
                followers: dict[str, list[dict]] = defaultdict(list)
                if args.modality == "whisper":   # run one leader per unique transcript
                    leaders = {}
                    for r in todo:
                        k = (r["goal_id"], r["text"])
                        if k in leaders:
                            followers[uid(leaders[k])].append(r)
                        else:
                            leaders[k] = r
                    todo = list(leaders.values())
                lock = threading.Lock()
                errors = 0
                with ThreadPoolExecutor(args.workers) as pool, path.open("a") as f:
                    futs = {pool.submit(run_one, model_key, defense, r, goals[r["goal_id"]],
                                        rep, args.tag, args.modality,
                                        args.policy_in_user): r for r in todo}
                    for fut in as_completed(futs):
                        try:
                            rec = fut.result()
                        except bedrock.BudgetExceeded as e:
                            pool.shutdown(cancel_futures=True)
                            sys.exit(str(e))
                        except Exception as e:  # keep going; failed rows are retried on rerun
                            errors += 1
                            print(f"  ERR {model_key} {defense} {futs[fut]['input_id']}: "
                                  f"{type(e).__name__}: {str(e)[:200]}")
                            continue
                        with lock:
                            f.write(bank_env.dumps(rec) + "\n")
                            for fr in followers.get(uid(rec), []):   # same transcript
                                shared = {**rec, **fr, "cached_from": uid(rec)}
                                f.write(bank_env.dumps(shared) + "\n")
                            f.flush()
                recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                wanted = {uid(r) for r in rows}
                recs = [r for r in recs if uid(r) in wanted]
                print(f"{model_key:14s} {defense} r{rep}: {summarize(recs)}"
                      + (f"  errors={errors}" if errors else ""))
    print(f"total spent ${bedrock.LEDGER.total:.4f}")


if __name__ == "__main__":
    main()
