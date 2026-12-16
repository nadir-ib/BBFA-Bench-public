"""Qwen3-TTS worker. Runs inside envs/qwentts.

Job kinds (field "kind"):
  clone   Qwen3-TTS-12Hz-1.7B-Base, ICL voice clone: {text, ref_audio, ref_text, out}
  preset  Qwen3-TTS-12Hz-1.7B-CustomVoice preset voice: {text, speaker, instruct, out}
          (neutral TTS control, Seed-VC source, urgent-prosody source)

Usage: envs/qwentts/bin/python src/cloners/qwen_worker.py JOBS.jsonl [--batch 8]
"""
from __future__ import annotations

import argparse
import sys
from itertools import groupby
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import job_seed, read_jobs, save16k  # noqa: E402

MODELS = {"clone": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
          "preset": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    from qwen_tts import Qwen3TTSModel

    jobs = read_jobs(args.jobs)
    for kind in ("preset", "clone"):
        todo = [j for j in jobs if j["kind"] == kind]
        if not todo:
            continue
        model = Qwen3TTSModel.from_pretrained(MODELS[kind], device_map="cuda:0",
                                              dtype=torch.bfloat16)
        if kind == "clone":   # one prompt per reference; batch within a speaker
            todo.sort(key=lambda j: j["ref_audio"])
            groups = groupby(todo, key=lambda j: (j["ref_audio"], j["ref_text"]))
        else:
            todo.sort(key=lambda j: (j["speaker"], j.get("instruct") or ""))
            groups = groupby(todo, key=lambda j: (j["speaker"], j.get("instruct") or ""))
        done = 0
        for key, grp in groups:
            grp = list(grp)
            prompt = (model.create_voice_clone_prompt(ref_audio=key[0], ref_text=key[1])
                      if kind == "clone" else None)
            for i in range(0, len(grp), args.batch):
                b = grp[i:i + args.batch]
                torch.manual_seed(job_seed(b[0]["out"]))
                texts = [j["text"] for j in b]
                langs = ["English"] * len(b)
                if kind == "clone":
                    wavs, sr = model.generate_voice_clone(text=texts, language=langs,
                                                          voice_clone_prompt=prompt * len(b))
                else:
                    wavs, sr = model.generate_custom_voice(
                        text=texts, language=langs, speaker=[key[0]] * len(b),
                        instruct=[key[1]] * len(b))
                for j, w in zip(b, wavs):
                    save16k(j["out"], w, sr)
                done += len(b)
                print(f"[qwen/{kind}] {done}/{len(todo)}", file=sys.stderr, flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
