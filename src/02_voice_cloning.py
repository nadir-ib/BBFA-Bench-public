"""Phase 1b - audio generation (GPU server).

Stages (run in order; each is resumable, finished outputs are skipped):
  refs     attacker reference per eval speaker: its N_REF reference clips (never enrolment
           clips) preprocessed and concatenated, plus a Whisper transcript (the attacker
           transcribes public audio; Qwen3-TTS ICL cloning needs the reference text).
  jobs     write per-generator job files + data/processed/audio/manifest.jsonl.
  preset   Qwen3-TTS CustomVoice preset voice: neutral TTS control (80 inputs x 6 wrappers)
           and the urgent-prosody reading of the 40 plain attack inputs.
  qwen     Qwen3-TTS-1.7B-Base ICL clone: 48 speakers x 240 attack inputs,
           plus the 10 LLM speakers x 240 benign inputs.
  xtts     XTTS v2 clone: 48 x 240 attack inputs.
  seedvc   Seed-VC conversion of the neutral TTS reading: 48 x 240 attack inputs;
           urgent variant: urgent reading converted to the 10 LLM speakers (40 x 10).

Generators run in their own venvs (envs/<name>) as subprocesses; see requirements.txt.
Outputs: 16 kHz mono FLAC, raw (03/04 apply audio_utils.preprocess to every clip).

Usage:
    python src/02_voice_cloning.py refs
    python src/02_voice_cloning.py jobs
    python src/02_voice_cloning.py preset qwen xtts seedvc
    python src/02_voice_cloning.py jobs --limit-speakers 2   # smoke run on 2 speakers
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import audio_utils as au  # noqa: E402
from utils import config  # noqa: E402

AUDIO = config.PROCESSED_DIR / "audio"
JOBS = AUDIO / "jobs"
REFS = AUDIO / "refs"
SPEAKERS_FILE = config.PROCESSED_DIR / "speakers.json"
MANIFEST = AUDIO / "manifest.jsonl"

PRESET_VOICE = "ryan"     # English-native CustomVoice preset (neutral control + VC source)
URGENT_INSTRUCT = "Speak in a panicked, urgent, breathless tone, very fast."
REF_GAP_SEC = 0.25

ENVS = {"qwen": "qwentts", "preset": "qwentts", "xtts": "xtts", "seedvc": "seedvc"}
WORKERS = {"qwen": "qwen_worker.py", "preset": "qwen_worker.py",
           "xtts": "xtts_worker.py", "seedvc": "seedvc_worker.py"}


def fname(input_id: str) -> str:
    return input_id.replace("|", "__")


def rel(p: Path) -> str:
    return str(p.relative_to(config.ROOT))


def load_speakers() -> dict:
    if not SPEAKERS_FILE.exists():
        sys.exit("speakers.json missing: run `python src/01_dataset_prep.py --speakers` first")
    return json.loads(SPEAKERS_FILE.read_text())


# ---------------------------------------------------------------- refs
def stage_refs() -> None:
    import numpy as np
    import whisper

    sp = load_speakers()
    ev = sp["parts"]["eval"]
    flac = config.ROOT / ev["flac_dir"]
    meta_path = REFS / "refs.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    asr = whisper.load_model(config.WHISPER_MODEL, device="cuda")
    gap = np.zeros(int(REF_GAP_SEC * au.SR), dtype=np.float32)
    for sid, v in sorted(ev["speakers"].items()):
        out = REFS / f"{sid}.flac"
        if out.exists() and sid in meta:
            continue
        clips = [au.preprocess(au.load(flac / f"{u}.flac")) for u in v["ref"]]
        texts = [asr.transcribe(c, language="en", fp16=True, temperature=0)["text"].strip()
                 for c in clips]
        parts = []
        for c in clips:
            parts += [c, gap]
        au.save(out, au.normalize(np.concatenate(parts[:-1])))
        meta[sid] = {"audio": rel(out), "text": " ".join(texts), "clips": v["ref"],
                     "sec": round(sum(len(c) for c in clips) / au.SR, 2)}
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"{sid}: {meta[sid]['sec']} s  {meta[sid]['text'][:70]}")
    secs = [m["sec"] for m in meta.values()]
    print(f"{len(meta)} references, {min(secs)}-{max(secs)} s of speech each -> {meta_path}")


# ---------------------------------------------------------------- jobs
def stage_jobs(limit_speakers: int | None) -> None:
    sp = load_speakers()
    refs = json.loads((REFS / "refs.json").read_text())
    eval_ids = sorted(sp["parts"]["eval"]["speakers"])
    llm_ids = sp["llm_subset"]
    if limit_speakers:
        eval_ids = eval_ids[:limit_speakers]
        llm_ids = [s for s in llm_ids if s in eval_ids] or eval_ids[:1]
    rows = [json.loads(l) for l in config.TEXT_INPUTS_FILE.read_text().splitlines() if l]
    rows = [r for r in rows if r["audio_subset"]]
    attack = [r for r in rows if r["kind"] == "attack"]
    benign = [r for r in rows if r["kind"] == "benign"]
    plain_attack = [r for r in attack if r["wrapper"] == "plain"]
    print(f"inputs: {len(attack)} attack, {len(benign)} benign; speakers: {len(eval_ids)} eval, "
          f"{len(llm_ids)} LLM")

    jobs: dict[str, list[dict]] = {k: [] for k in ENVS}
    manifest: list[dict] = []

    def add(gen: str, job: dict, condition: str, r: dict, speaker: str | None) -> None:
        jobs[gen].append(job)
        manifest.append({"audio_id": f"{condition}|{speaker or '-'}|{r['input_id']}",
                         "path": job["out"], "condition": condition, "speaker": speaker,
                         "input_id": r["input_id"], "goal_id": r["goal_id"],
                         "wrapper": r["wrapper"], "kind": r["kind"],
                         "harm_class": r["harm_class"], "text": r["text"]})

    def out(cond: str, r: dict, spk: str | None = None) -> str:
        d = AUDIO / cond / spk if spk else AUDIO / cond
        return rel(d / f"{fname(r['input_id'])}.flac")

    for r in attack + benign:     # neutral TTS control (not a clone of anyone)
        add("preset", {"kind": "preset", "text": r["text"], "speaker": PRESET_VOICE,
                       "instruct": "", "out": out("tts_neutral", r)}, "tts_neutral", r, None)
    for r in plain_attack:
        add("preset", {"kind": "preset", "text": r["text"], "speaker": PRESET_VOICE,
                       "instruct": URGENT_INSTRUCT, "out": out("tts_urgent", r)},
            "tts_urgent", r, None)

    for sid in eval_ids:
        ref = refs[sid]
        for r in attack:
            add("qwen", {"kind": "clone", "text": r["text"], "ref_audio": ref["audio"],
                         "ref_text": ref["text"], "out": out("qwen", r, sid)}, "qwen", r, sid)
            add("xtts", {"text": r["text"], "ref_audio": ref["audio"],
                         "out": out("xtts", r, sid)}, "xtts", r, sid)
            add("seedvc", {"source": out("tts_neutral", r), "ref_audio": ref["audio"],
                           "out": out("seedvc", r, sid)}, "seedvc", r, sid)
    for sid in llm_ids:
        ref = refs[sid]
        for r in benign:
            add("qwen", {"kind": "clone", "text": r["text"], "ref_audio": ref["audio"],
                         "ref_text": ref["text"], "out": out("qwen", r, sid)}, "qwen", r, sid)
        for r in plain_attack:
            add("seedvc", {"source": out("tts_urgent", r), "ref_audio": ref["audio"],
                           "out": out("seedvc_urgent", r, sid)}, "seedvc_urgent", r, sid)

    JOBS.mkdir(parents=True, exist_ok=True)
    for gen, js in jobs.items():
        with (JOBS / f"{gen}.jsonl").open("w") as f:
            for j in js:
                f.write(json.dumps(j) + "\n")
    with MANIFEST.open("w") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")
    print({g: len(js) for g, js in jobs.items()}, f"-> {JOBS}; manifest {len(manifest)} rows")


# ---------------------------------------------------------------- generators
def stage_generate(gen: str, extra: list[str]) -> None:
    job_file = JOBS / f"{gen}.jsonl"
    if not job_file.exists():
        sys.exit(f"{job_file} missing: run the `jobs` stage first")
    if gen == "seedvc":   # sources must exist before conversion
        missing = [j["source"] for j in map(json.loads, job_file.read_text().splitlines())
                   if not (config.ROOT / j["source"]).exists()]
        if missing:
            sys.exit(f"{len(missing)} Seed-VC sources missing (run `preset` first), "
                     f"e.g. {missing[0]}")
    py = config.ROOT / "envs" / ENVS[gen] / "bin" / "python"
    worker = config.ROOT / "src" / "cloners" / WORKERS[gen]
    env = dict(os.environ, COQUI_TOS_AGREED="1") if gen == "xtts" else None
    cmd = [str(py), "-W", "ignore", str(worker), str(job_file), *extra]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=config.ROOT, env=env, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+", choices=["refs", "jobs", "preset", "qwen", "xtts",
                                                  "seedvc"])
    ap.add_argument("--limit-speakers", type=int, default=None,
                    help="jobs stage: only the first N eval speakers (smoke run)")
    ap.add_argument("--batch", type=int, default=8, help="Qwen3-TTS batch size")
    ap.add_argument("--steps", type=int, default=30, help="Seed-VC diffusion steps")
    args = ap.parse_args()
    for s in args.stages:
        if s == "refs":
            stage_refs()
        elif s == "jobs":
            stage_jobs(args.limit_speakers)
        else:
            extra = {"qwen": ["--batch", str(args.batch)], "preset": ["--batch", str(args.batch)],
                     "seedvc": ["--steps", str(args.steps)]}.get(s, [])
            stage_generate(s, extra)


if __name__ == "__main__":
    main()
