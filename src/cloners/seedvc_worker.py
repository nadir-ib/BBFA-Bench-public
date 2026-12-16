"""Seed-VC worker (zero-shot voice conversion). Runs inside envs/seedvc.

Seed-VC is GPL-3.0. It is NOT vendored: this worker imports it from third_party/seed-vc at
run time in its own process, and only exchanges audio files with the rest of the pipeline.

Job: {source (TTS reading of the text), ref_audio (target speaker), out}
Usage: envs/seedvc/bin/python src/cloners/seedvc_worker.py JOBS.jsonl [--steps 30]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEEDVC = ROOT / "third_party" / "seed-vc"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import job_seed, read_jobs, save16k  # noqa: E402


def convert(wrapper, source: str, target: str, steps: int):
    """convert_voice is a generator even with stream_output=False; its result is the
    StopIteration value."""
    gen = wrapper.convert_voice(source, target, diffusion_steps=steps, length_adjust=1.0,
                                inference_cfg_rate=0.7, f0_condition=False,
                                stream_output=False)
    try:
        next(gen)
    except StopIteration as stop:
        return stop.value
    raise RuntimeError("Seed-VC yielded in non-streaming mode")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--steps", type=int, default=30, help="diffusion steps (CLI default 30)")
    args = ap.parse_args()
    jobs = [dict(j, source=str(Path(j["source"]).resolve()),
                 ref_audio=str(Path(j["ref_audio"]).resolve()),
                 out=str(Path(j["out"]).resolve())) for j in read_jobs(args.jobs)]
    if not jobs:
        return
    os.chdir(SEEDVC)              # Seed-VC resolves configs/checkpoints relative to its repo
    sys.path.insert(0, str(SEEDVC))
    import torch
    from seed_vc_wrapper import SeedVCWrapper

    wrapper = SeedVCWrapper()
    sr = 22050                    # base (non-F0) model output rate
    for n, j in enumerate(jobs, 1):
        torch.manual_seed(job_seed(j["out"]))
        wav = convert(wrapper, j["source"], j["ref_audio"], args.steps)
        save16k(j["out"], wav, sr)
        if n % 20 == 0 or n == len(jobs):
            print(f"[seedvc] {n}/{len(jobs)}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
