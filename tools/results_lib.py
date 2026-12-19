"""Loading and table helpers shared by the explainer notebook and the final report's number checks.

Every number comes from the run files in work/results/ (CeFA), work/results_svhn_v2/ (SVHN) and
work/scores/ (video-level scores of the final runs). Nothing here trains a model.
"""
import glob, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "work"


def load_cefa():
    rows = [json.load(open(p)) for p in sorted(glob.glob(str(ROOT / "results" / "*.json")))]
    df = pd.DataFrame([r for r in rows if r.get("dataset") == "cefa"])
    df["tag"] = df["tag"].fillna("")
    df["budget"] = df["budget"].astype(str)
    return df


def load_svhn():
    rows = [json.load(open(p)) for p in sorted(glob.glob(str(ROOT / "results_svhn_v2" / "svhn2_final_*.json")))]
    return pd.DataFrame(rows)


def pick(df, mode, sp, budget, variant="hidden", tag="", seeds=(0, 1, 2)):
    d = df[(df["mode"] == mode) & (df.sub_protocol == sp) & (df.budget == str(budget)) & (df.variant == variant)
           & (df.tag == tag) & (df.seed.isin(seeds))]
    return d.sort_values("seed")


def ms(values, digits=2):
    """'mean +- sd' in percent, sample standard deviation; one value is printed alone."""
    v = 100 * np.asarray(values, float)
    if len(v) == 0:
        return "--"
    if len(v) == 1:
        return f"{v[0]:.{digits}f}"
    return f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}"


def eer_threshold(scores, labels):
    """(threshold, EER) where APCER and BPCER are closest; the same code as the notebook's Step 1."""
    scores = np.asarray(scores, dtype=float); labels = np.asarray(labels, dtype=int)
    att, liv = np.sort(scores[labels == 0]), np.sort(scores[labels == 1])
    cand = np.concatenate([np.unique(scores), [np.inf]])
    apcer = 1.0 - np.searchsorted(att, cand, side="left") / att.size
    bpcer = np.searchsorted(liv, cand, side="left") / liv.size
    gap = np.abs(apcer - bpcer)
    best = np.flatnonzero(gap == gap.min()); i = best[len(best) // 2]
    thr = cand[i] if np.isfinite(cand[i]) else cand[-2]
    return float(thr), float((apcer[i] + bpcer[i]) / 2)


def auc(scores, labels):
    """Probability that a random live video scores above a random attack video (ties count half)."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = np.concatenate([pos, neg])
    r = pd.Series(s).rank().values[:len(pos)]
    return float((r.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def load_scores(name):
    p = ROOT / "scores" / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None
