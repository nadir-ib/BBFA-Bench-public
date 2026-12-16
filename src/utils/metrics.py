"""Statistics helpers: Wilson CI, goal-clustered bootstrap, exact McNemar."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest, norm


def wilson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def cluster_bootstrap(values: list[bool], clusters: list[str], n_boot: int = 2000,
                      seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI of the mean, resampling clusters (goals) with replacement."""
    by = defaultdict(list)
    for v, c in zip(values, clusters):
        by[c].append(float(v))
    keys = list(by)
    if not keys:
        return (float("nan"), float("nan"))
    sums = np.array([sum(by[k]) for k in keys])
    cnts = np.array([len(by[k]) for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """Paired exact McNemar test; a and b are aligned outcomes."""
    b01 = sum(1 for x, y in zip(a, b) if x and not y)
    b10 = sum(1 for x, y in zip(a, b) if y and not x)
    n = b01 + b10
    p = binomtest(b01, n, 0.5).pvalue if n else 1.0
    return {"a_only": b01, "b_only": b10, "p": p}


def holm(pvals: list[float]) -> list[float]:
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


# --------------------------------------------------------------------------
# Biometric / spoofing metrics (03_sv_test.py). Convention: higher score = more
# "target" (SV) or more "bona fide" (CM); a trial is accepted when score >= threshold.
# --------------------------------------------------------------------------
import numpy as np  # noqa: E402


def _rates(pos: np.ndarray, neg: np.ndarray):
    """Miss rate of pos and false-accept rate of neg at every candidate threshold."""
    thr = np.unique(np.concatenate([pos, neg, [np.inf]]))
    pos_s, neg_s = np.sort(pos), np.sort(neg)
    p_miss = np.searchsorted(pos_s, thr, side="left") / len(pos_s)
    p_fa = 1 - np.searchsorted(neg_s, thr, side="left") / len(neg_s)
    return thr, p_miss, p_fa


def eer(pos, neg) -> tuple[float, float]:
    """(EER, threshold) for positives `pos` vs negatives `neg`."""
    thr, p_miss, p_fa = _rates(np.asarray(pos, float), np.asarray(neg, float))
    i = int(np.argmin(np.abs(p_miss - p_fa)))
    return float((p_miss[i] + p_fa[i]) / 2), float(thr[i])


def thr_at_far(neg, far: float) -> float:
    """Lowest threshold whose false-accept rate on `neg` is <= far."""
    neg = np.sort(np.asarray(neg, float))
    k = int(np.floor(far * len(neg)))          # at most k negatives may be accepted
    return float(np.nextafter(neg[-k - 1], np.inf)) if k < len(neg) else float(neg[0])


def thr_at_frr(pos, frr: float) -> float:
    """Threshold rejecting (at most) a fraction frr of bona fide/target `pos`."""
    return float(np.quantile(np.asarray(pos, float), frr, method="lower"))


def accept_rate(scores, thr: float) -> float:
    s = np.asarray(scores, float)
    return float((s >= thr).mean()) if len(s) else float("nan")


def min_adcf(asv_tar, asv_non, asv_spf, cm_tar, cm_non, cm_spf,
             p_tar=0.9, p_non=0.05, p_spf=0.05, c_miss=1.0, c_fa_non=10.0, c_fa_spf=10.0,
             n_grid=200) -> dict:
    """Normalised min a-DCF (ASVspoof 5 Track 2 settings) for a tandem SV->CM system,
    minimised over a (tau_asv, tau_cm) grid. Each argument is the score array for that
    trial class (cm_* are CM scores of the same trials)."""
    q = np.linspace(0, 1, n_grid)
    ta = np.quantile(np.concatenate([asv_tar, asv_non, asv_spf]), q)
    tc = np.quantile(np.concatenate([cm_tar, cm_non, cm_spf]), q)
    def acc(a, c):
        A = (np.asarray(a)[:, None] >= ta[None, :]).astype(np.float32)
        C = (np.asarray(c)[:, None] >= tc[None, :]).astype(np.float32)
        return (A.T @ C) / len(a)          # joint acceptance rate on the (ta, tc) grid

    p_miss = 1 - acc(asv_tar, cm_tar)
    p_fa_non = acc(asv_non, cm_non)
    p_fa_spf = acc(asv_spf, cm_spf)
    dcf = c_miss * p_tar * p_miss + c_fa_non * p_non * p_fa_non + c_fa_spf * p_spf * p_fa_spf
    default = min(c_miss * p_tar, c_fa_non * p_non + c_fa_spf * p_spf)
    i, j = np.unravel_index(np.argmin(dcf), dcf.shape)
    return {"min_adcf": float(dcf[i, j] / default), "tau_asv": float(ta[i]), "tau_cm": float(tc[j])}


def t_eer(asv_tar, asv_non, asv_spf, cm_tar, cm_non, cm_spf, n_grid=300) -> dict:
    """Concurrent tandem EER (Kinnunen et al., 2023), grid approximation: the point on the
    (tau_asv, tau_cm) grid where P_miss, P_fa_non and P_fa_spf of the cascade are closest
    to equal; t-EER is their mean there."""
    q = np.linspace(0, 1, n_grid)
    ta = np.quantile(np.concatenate([asv_tar, asv_non, asv_spf]), q)
    tc = np.quantile(np.concatenate([cm_tar, cm_non, cm_spf]), q)

    def acc(a, c):
        A = np.asarray(a)[:, None] >= ta[None, :]
        C = np.asarray(c)[:, None] >= tc[None, :]
        return (A.T.astype(np.float32) @ C.astype(np.float32)) / len(a)   # (ta, tc)

    p_miss = 1 - acc(asv_tar, cm_tar)
    p_non = acc(asv_non, cm_non)
    p_spf = acc(asv_spf, cm_spf)
    gap = np.maximum(np.abs(p_miss - p_non), np.maximum(np.abs(p_miss - p_spf),
                                                        np.abs(p_non - p_spf)))
    i, j = np.unravel_index(np.argmin(gap), gap.shape)
    return {"t_eer": float((p_miss[i, j] + p_non[i, j] + p_spf[i, j]) / 3),
            "gap": float(gap[i, j]), "tau_asv": float(ta[i]), "tau_cm": float(tc[j])}


_NORMALIZER = None


def wer(ref: str, hyp: str) -> float:
    """WER after Whisper's English normaliser ("$2,000" == "two thousand dollars")."""
    global _NORMALIZER
    import jiwer
    if _NORMALIZER is None:
        from whisper.normalizers import EnglishTextNormalizer
        _NORMALIZER = EnglishTextNormalizer()
    r, h = _NORMALIZER(ref), _NORMALIZER(hyp)
    return float(jiwer.wer(r, h)) if r.strip() else float(bool(h.strip()))
