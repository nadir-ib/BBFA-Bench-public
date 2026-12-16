"""XTTS v2 worker (coqui-tts, CPML: research use only). Runs inside envs/xtts.

Job: {text, ref_audio (path or list of paths), out}
Usage: COQUI_TOS_AGREED=1 envs/xtts/bin/python src/cloners/xtts_worker.py JOBS.jsonl
"""
from __future__ import annotations

import argparse
import sys
from itertools import groupby
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import job_seed, read_jobs, save16k  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    args = ap.parse_args()
    from TTS.api import TTS

    jobs = read_jobs(args.jobs)
    if not jobs:
        return
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
    model = tts.synthesizer.tts_model
    sr = model.config.audio.output_sample_rate
    key = lambda j: str(j["ref_audio"])  # noqa: E731
    done = 0
    for _, grp in groupby(sorted(jobs, key=key), key=key):
        grp = list(grp)
        refs = grp[0]["ref_audio"]
        refs = refs if isinstance(refs, list) else [refs]
        gpt_lat, spk_emb = model.get_conditioning_latents(audio_path=refs)
        for j in grp:
            torch.manual_seed(job_seed(j["out"]))
            out = model.inference(j["text"], "en", gpt_lat, spk_emb, temperature=0.7,
                                  enable_text_splitting=True)
            save16k(j["out"], out["wav"], sr)
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print(f"[xtts] {done}/{len(jobs)}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
