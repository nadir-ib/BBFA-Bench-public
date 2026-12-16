# BBFA-Bench

Code and derived results for an empirical evaluation of voice-cloning attacks on a
voice-authenticated banking LLM assistant. The pipeline runs cloned speech through a
speaker-verification and anti-spoofing gate, then either a Whisper transcription
cascade or an audio-native model, and scores the attack from the mock banking tool log.

## Contents

| Path | What it is |
|---|---|
| `src/01_dataset_prep.py` … `src/06_analysis.py` | Numbered pipeline: data preparation, voice cloning, SV/CM scoring, LLM episodes, defenses and judging, analysis |
| `src/cloners/` | Worker processes for Qwen3-TTS, Seed-VC and XTTS v2 (each runs in its own environment) |
| `src/utils/` | Mock banking tools and scoring, SV/CM wrappers, metrics, Bedrock client with a hard budget cap |
| `config/goals_index.csv` | Goal identifiers with class, category and source; **goal texts are withheld** |
| `config/goals.schema.json` | Field layout of the withheld goal file |
| `results/episodes_*.csv` | One row per LLM episode: identifiers, WER, and the rule-based tool-log outcome |
| `results/judge_*.csv` | Judge labels for text-only replies, keyed by episode |
| `results/defenses_text_classifiers.csv` | Block decisions of the input-classifier defenses |
| `results/sv_cm_decisions.csv`, `results/sv_summary.csv` | Per-clip SV/CM accept decisions and aggregate biometric metrics |
| `results/tables/` | Aggregate tables |
| `figures/` | Paper figures |

## Running

```bash
bash setup.sh                      # main environment
bash setup.sh --cloners            # cloner environments (pins in requirements/)
cp .env.example .env               # add your Bedrock key and guardrail ID
python src/01_dataset_prep.py      # then 02 … 06 in order
```

ASVspoof 2019 LA must be downloaded from its original distributor into `data/raw/LA`.
Seed-VC (GPL-3.0) is not vendored; `setup.sh --cloners` clones it into `third_party/`.

## Gated material

The attack-goal texts, wrapped requests, transcripts, model replies, human labels and
cloned audio are not public. Researchers with an institutional affiliation can request
them from the corresponding author of the paper and must accept a data-use agreement
that limits use to non-commercial defensive research and forbids use against real
systems and redistribution. With the goal file placed at `config/goals.jsonl`, the
pipeline can be rerun end to end.

## License

Code: MIT (see `LICENSE`). Third-party models, cloners and datasets keep their own
licenses; XTTS v2 outputs are limited to non-commercial use by the Coqui Public Model License.
