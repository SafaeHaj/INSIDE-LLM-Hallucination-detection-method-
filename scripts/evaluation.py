import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score

from .scores import HIGHER_MEANS_HALLUCINATION


def oriented(scores, method: str) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    return -s if HIGHER_MEANS_HALLUCINATION[method] else s


def auroc(correct, confidence) -> float:
    return float(roc_auc_score(np.asarray(correct, dtype=int), confidence))


def pcc(correctness_score, confidence) -> float:
    return float(pearsonr(correctness_score, confidence)[0])


def bootstrap_auroc(correct, confidence, n: int = 1000, level: float = 0.95, seed: int = 42):
    rng = np.random.default_rng(seed)
    correct, confidence = np.asarray(correct, dtype=int), np.asarray(confidence)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(correct), len(correct))
        if correct[idx].min() != correct[idx].max():
            values.append(roc_auc_score(correct[idx], confidence[idx]))
    lo, hi = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def summarize(df: pd.DataFrame, methods, cfg: dict) -> pd.DataFrame:
    ev = cfg["evaluation"]
    rows = []
    for method in methods:
        conf = oriented(df[method], method)
        lo, hi = bootstrap_auroc(df["correct_sentsim"], conf, ev["bootstrap_samples"], ev["confidence_level"], cfg["seed"])
        rows.append({
            "method": method,
            "auc_s": 100 * auroc(df["correct_sentsim"], conf),
            "auc_s_ci_low": 100 * lo,
            "auc_s_ci_high": 100 * hi,
            "auc_r": 100 * auroc(df["correct_rouge"], conf),
            "pcc": 100 * pcc(df["rouge_l"], conf),
            "n": len(df),
            "accuracy_sentsim": float(df["correct_sentsim"].mean()),
        })
    return pd.DataFrame(rows)
