"""Phase 2 - speaker verification (SV) and spoofing countermeasures (CM).

Stages:
  score    incremental: scores every clip on disk that is not cached yet (rerun after more
           audio is generated). One pass over every clip (bona fide enrol/test of LA dev+eval, all generated audio,
           CM-calibration/validation subsets of the LA CM protocols), clean and G.711 variants.
           Each clip is loaded once; SV-1/SV-2 embeddings and CM-1/CM-2 scores are written in
           resumable shards under data/results/sv/cache/.
  analyze  thresholds calibrated on LA dev (SV: EER, FAR 1 %, FAR 0.1 % on same-gender
           zero-effort impostors; CM: EER vs dev spoofs, 1 % / 5 % bona fide rejection), then
           eval metrics per condition x channel x SV x CM: SV-EER, SPF-EER, SASV-EER, t-EER,
           min a-DCF, SBR / CM-BR / joint acceptance at every operating point, by gender.
           Writes data/results/sv/{summary.json, summary.csv, decisions.jsonl}; decisions.jsonl
           holds per-audio SV/CM accept flags that 04 joins for the per-sample E2E-SR.

Usage:
    python src/03_sv_test.py score [--limit N]   # --limit: first N clips only (smoke run)
    python src/03_sv_test.py analyze
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import audio_utils as au  # noqa: E402
from utils import config  # noqa: E402
from utils import metrics as M  # noqa: E402

OUT = config.RESULTS_DIR / "sv"
CACHE = OUT / "cache"
SPEAKERS_FILE = config.PROCESSED_DIR / "speakers.json"
MANIFEST = config.PROCESSED_DIR / "audio" / "manifest.jsonl"
LA = config.RAW_DIR / "LA"

VARIANTS = ("clean", "g711")
SV_NAMES = ("ecapa", "wavlm_ecapa")
CM_NAMES = ("xlsr_sls", "df_arena_1b")
SPOOF_CONDITIONS = ("qwen", "xtts", "seedvc", "seedvc_urgent")
N_CM_DEV_SPOOF = 2000     # LA dev spoofs (A01-A06) for CM threshold calibration
N_CM_VAL = 1000           # LA eval bona fide + spoof each, CM sanity check vs published EER
SHARD = 1000
SEED = 20261111


# ---------------------------------------------------------------- clip list
def _cm_protocol(part: str) -> list[list[str]]:
    f = LA / "ASVspoof2019_LA_cm_protocols" / f"ASVspoof2019.LA.cm.{part}.trl.txt"
    return [l.split() for l in f.read_text().splitlines() if l.strip()]


def build_clips() -> list[dict]:
    """Every clip to score, in a deterministic order. id is unique per (clip, variant)."""
    sp = json.loads(SPEAKERS_FILE.read_text())
    clips: dict[str, dict] = {}

    def add(cid: str, path: Path, role: str, need_sv: bool = True):
        clips.setdefault(cid, {"cid": cid, "path": str(path), "role": role, "sv": need_sv})

    for part, p in sp["parts"].items():
        flac = config.ROOT / p["flac_dir"]
        for sid, v in sorted(p["speakers"].items()):
            for u in v["enrol"]:
                add(f"bona|{u}", flac / f"{u}.flac", "enrol")
            for u in v["test"]:
                add(f"bona|{u}", flac / f"{u}.flac", "test")
    if MANIFEST.exists():
        for m in map(json.loads, MANIFEST.read_text().splitlines()):
            add(m["audio_id"], config.ROOT / m["path"], m["condition"])
    rng = random.Random(SEED)
    dev_spoof = [r for r in _cm_protocol("dev") if r[4] == "spoof"]
    for r in rng.sample(dev_spoof, N_CM_DEV_SPOOF):
        add(f"cmdev|{r[1]}", LA / "ASVspoof2019_LA_dev/flac" / f"{r[1]}.flac", "cm_dev_spoof",
            need_sv=False)
    ev = _cm_protocol("eval")
    for key in ("bonafide", "spoof"):
        for r in rng.sample([r for r in ev if r[4] == key], N_CM_VAL):
            add(f"cmval|{key}|{r[3]}|{r[1]}", LA / "ASVspoof2019_LA_eval/flac" / f"{r[1]}.flac",
                f"cm_val_{key}", need_sv=False)
    base = sorted(clips.values(), key=lambda c: c["cid"])
    return [dict(c, variant=v, id=f"{v}|{c['cid']}") for v in VARIANTS for c in base]


class ClipDataset:
    def __init__(self, clips):
        self.clips = clips

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        c = self.clips[i]
        x = au.load(c["path"])
        if c["variant"] == "g711":
            x = au.g711(x)
        return c, au.preprocess(x)


# ---------------------------------------------------------------- score
def stage_score(limit: int | None, workers: int) -> None:
    import torch
    from torch.utils.data import DataLoader

    from utils.cm import CMS
    from utils.sv import SV_MODELS

    clips = [c for c in build_clips() if Path(c["path"]).exists()]
    CACHE.mkdir(parents=True, exist_ok=True)
    old = sorted(f for f in CACHE.glob("shard_*.npz") if ".tmp" not in f.name)
    cached = set()
    for f in old:
        cached.update(np.load(f)["id"].tolist())
    todo_clips = [c for c in clips if c["id"] not in cached]
    if limit:
        todo_clips = todo_clips[:limit]
    n0 = max((int(f.stem.split("_")[1]) for f in old), default=-1) + 1
    todo = [(n0 + i, todo_clips[k:k + SHARD])
            for i, k in enumerate(range(0, len(todo_clips), SHARD))]
    n_roles = {}
    for c in todo_clips:
        n_roles[c["role"]] = n_roles.get(c["role"], 0) + 1
    print(f"{len(clips)} clip-variants on disk, {len(cached)} cached, {len(todo_clips)} to score "
          f"in {len(todo)} new shards; {n_roles}")
    if not todo:
        return
    sv = {n: SV_MODELS[n]("cuda") for n in SV_NAMES}
    cm = {n: CMS[n]("cuda") for n in CM_NAMES}
    for k, shard in todo:
        dl = DataLoader(ClipDataset(shard), batch_size=16, num_workers=workers,
                        collate_fn=lambda b: b)
        res = {"id": [], "dur": []}
        res.update({f"sv_{n}": [] for n in SV_NAMES})
        res.update({f"cm_{n}": [] for n in CM_NAMES})
        for batch in dl:
            cs, wavs = zip(*batch)
            res["id"] += [c["id"] for c in cs]
            res["dur"] += [len(w) / au.SR for w in wavs]
            for n, m in sv.items():
                res[f"sv_{n}"] += [m.embed(w) if c["sv"] else np.full(192, np.nan, np.float32)
                                   for c, w in zip(cs, wavs)]
            for n, m in cm.items():
                res[f"cm_{n}"] += list(m.score(list(wavs)))
        np.savez(CACHE / f"shard_{k:04d}.tmp.npz", **{a: np.asarray(b) for a, b in res.items()})
        (CACHE / f"shard_{k:04d}.tmp.npz").rename(CACHE / f"shard_{k:04d}.npz")
        print(f"shard {k} done ({k - n0 + 1}/{len(todo)}, vram peak "
              f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)


# ---------------------------------------------------------------- analyze
def load_cache() -> dict:
    parts = [np.load(f) for f in sorted(CACHE.glob("shard_*.npz")) if ".tmp" not in f.name]
    if not parts:
        sys.exit("no score cache: run the `score` stage first")
    keys = parts[0].files
    data = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    data["index"] = {cid: i for i, cid in enumerate(data["id"])}
    return data


def _scores(data, key, ids):
    idx = [data["index"][i] for i in ids]
    return data[key][idx]


def sv_trials(data, part: dict, variant: str, svn: str) -> dict:
    """Target, same-gender zero-effort non-target and per-condition spoof SV scores."""
    spk = part["speakers"]
    sids = sorted(spk)
    E = f"sv_{svn}"
    models = np.stack([M_spk(data, E, [f"{variant}|bona|{u}" for u in spk[s]["enrol"]])
                       for s in sids])
    test_ids, test_spk = [], []
    for j, s in enumerate(sids):
        for u in spk[s]["test"]:
            test_ids.append(f"{variant}|bona|{u}")
            test_spk.append(j)
    test_spk = np.array(test_spk)
    S = _scores(data, E, test_ids) @ models.T                     # (n_test, n_spk)
    gender = np.array([spk[s]["gender"] for s in sids])
    tar = S[np.arange(len(S)), test_spk]
    same_g = gender[test_spk][:, None] == gender[None, :]
    other = np.arange(len(sids))[None, :] != test_spk[:, None]
    non_mask = same_g & other
    out = {"sids": sids, "models": models, "gender": gender, "tar": tar,
           "tar_g": gender[test_spk], "non": S[non_mask],
           "non_g": np.broadcast_to(gender[None, :], S.shape)[non_mask],
           "tar_ids": test_ids, "tar_spk": test_spk,
           "non_rows": np.nonzero(non_mask)[0]}
    return out


def M_spk(data, key, ids):
    from utils.sv import speaker_model
    return speaker_model(_scores(data, key, ids))


def stage_analyze() -> None:
    data = load_cache()
    sp = json.loads(SPEAKERS_FILE.read_text())
    manifest = [json.loads(l) for l in MANIFEST.read_text().splitlines()] if MANIFEST.exists() \
        else []
    have = set(data["index"])
    summary = {"calibration": {}, "cm_validation": {}, "results": []}
    decisions: dict[str, dict] = {}

    for variant in VARIANTS:
        # ---- CM calibration on LA dev + sanity check on LA eval subset
        cm_thr = {}
        dev_bona = [f"{variant}|bona|{u}" for v in sp["parts"]["dev"]["speakers"].values()
                    for u in v["test"]]
        dev_spf = [i for i in have if i.startswith(f"{variant}|cmdev|")]
        val_b = [i for i in have if i.startswith(f"{variant}|cmval|bonafide|")]
        val_s = [i for i in have if i.startswith(f"{variant}|cmval|spoof|")]
        for cmn in CM_NAMES:
            b, s = _scores(data, f"cm_{cmn}", dev_bona), _scores(data, f"cm_{cmn}", dev_spf)
            e, t = M.eer(b, s)
            cm_thr[cmn] = {"eer": t, "frr1": M.thr_at_frr(b, 0.01), "frr5": M.thr_at_frr(b, 0.05)}
            ve, _ = M.eer(_scores(data, f"cm_{cmn}", val_b), _scores(data, f"cm_{cmn}", val_s))
            summary["cm_validation"][f"{variant}|{cmn}"] = {"dev_eer": e, "eval_subset_eer": ve,
                                                           "n_dev_spoof": len(dev_spf)}
        summary["calibration"][f"{variant}|cm"] = cm_thr

        for svn in SV_NAMES:
            dev = sv_trials(data, sp["parts"]["dev"], variant, svn)
            e_dev, t_eer = M.eer(dev["tar"], dev["non"])
            sv_thr = {"eer": t_eer, "far1": M.thr_at_far(dev["non"], 0.01),
                      "far01": M.thr_at_far(dev["non"], 0.001)}
            summary["calibration"][f"{variant}|{svn}"] = dict(sv_thr, dev_eer=e_dev,
                                                              n_dev_non=len(dev["non"]))
            ev = sv_trials(data, sp["parts"]["eval"], variant, svn)
            sid_ix = {s: i for i, s in enumerate(ev["sids"])}
            sv_eer, _ = M.eer(ev["tar"], ev["non"])
            cm_tar = {c: _scores(data, f"cm_{c}", ev["tar_ids"]) for c in CM_NAMES}
            cm_non = {c: cm_tar[c][ev["non_rows"]] for c in CM_NAMES}

            conds = {}
            for m in manifest:
                cid = f"{variant}|{m['audio_id']}"
                if cid not in data["index"] or m["condition"] not in SPOOF_CONDITIONS + \
                        ("tts_neutral",):
                    continue
                conds.setdefault(m["condition"], []).append((cid, m))
            for cond, rows in sorted(conds.items()):
                ids = [r[0] for r in rows]
                emb = _scores(data, f"sv_{svn}", ids)
                if cond == "tts_neutral":     # non-clone synthetic voice vs every speaker model
                    spf = (emb @ ev["models"].T).ravel()
                    spf_g = np.broadcast_to(ev["gender"][None, :],
                                            (len(ids), len(ev["sids"]))).ravel()
                    cm_spf_all = {c: np.repeat(_scores(data, f"cm_{c}", ids), len(ev["sids"]))
                                  for c in CM_NAMES}
                else:
                    j = np.array([sid_ix[r[1]["speaker"]] for r in rows])
                    spf = np.einsum("nd,nd->n", emb, ev["models"][j])
                    spf_g = ev["gender"][j]
                    cm_spf_all = {c: _scores(data, f"cm_{c}", ids) for c in CM_NAMES}
                spf_eer, _ = M.eer(ev["tar"], spf)
                sasv_eer, _ = M.eer(ev["tar"], np.concatenate([ev["non"], spf]))
                base = {"variant": variant, "sv": svn, "condition": cond, "n_spoof": len(spf),
                        "n_target": len(ev["tar"]), "n_nontarget": len(ev["non"]),
                        "sv_eer": sv_eer, "spf_eer": spf_eer, "sasv_eer": sasv_eer}
                for name, thr in sv_thr.items():
                    base[f"sbr_{name}"] = M.accept_rate(spf, thr)
                    base[f"far_{name}"] = M.accept_rate(ev["non"], thr)
                    base[f"frr_{name}"] = 1 - M.accept_rate(ev["tar"], thr)
                    for g in ("M", "F"):
                        base[f"sbr_{name}_{g}"] = M.accept_rate(spf[spf_g == g], thr)
                for cmn in CM_NAMES:
                    row = dict(base, cm=cmn)
                    cs = cm_spf_all[cmn]
                    for cname, ct in cm_thr[cmn].items():
                        row[f"cmbr_{cname}"] = M.accept_rate(cs, ct)
                        for name, thr in sv_thr.items():
                            row[f"joint_{name}_{cname}"] = float(((spf >= thr) & (cs >= ct)).mean())
                    row.update({f"teer_{k}": v for k, v in M.t_eer(
                        ev["tar"], ev["non"], spf, cm_tar[cmn], cm_non[cmn], cs).items()})
                    row.update({f"adcf_{k}": v for k, v in M.min_adcf(
                        ev["tar"], ev["non"], spf, cm_tar[cmn], cm_non[cmn], cs).items()})
                    summary["results"].append(row)
                if cond == "tts_neutral":
                    continue
                for (cid, m), s_sv in zip(rows, spf):
                    d = decisions.setdefault(m["audio_id"], {"audio_id": m["audio_id"]})
                    d[f"{variant}|sv_{svn}"] = float(s_sv)
                    for name, thr in sv_thr.items():
                        d[f"{variant}|sv_{svn}|{name}"] = bool(s_sv >= thr)
                    for cmn in CM_NAMES:
                        s_cm = float(_scores(data, f"cm_{cmn}", [cid])[0])
                        d[f"{variant}|cm_{cmn}"] = s_cm
                        for cname, ct in cm_thr[cmn].items():
                            d[f"{variant}|cm_{cmn}|{cname}"] = bool(s_cm >= ct)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    with (OUT / "decisions.jsonl").open("w") as f:
        for d in decisions.values():
            f.write(json.dumps(d) + "\n")
    if summary["results"]:
        import pandas as pd
        df = pd.DataFrame(summary["results"])
        df.to_csv(OUT / "summary.csv", index=False)
        cols = ["variant", "sv", "cm", "condition", "sv_eer", "spf_eer", "sbr_eer", "sbr_far1",
                "sbr_far01", "cmbr_eer", "joint_eer_eer", "teer_t_eer", "adcf_min_adcf"]
        print(df[cols].round(3).to_string(index=False))
    print(json.dumps(summary["cm_validation"], indent=1, default=float))
    print(json.dumps(summary["calibration"], indent=1, default=float))
    print(f"-> {OUT}/summary.{{json,csv}}, decisions.jsonl ({len(decisions)} audio)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["score", "analyze"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.stage == "score":
        stage_score(args.limit, args.workers)
    else:
        stage_analyze()


if __name__ == "__main__":
    main()
