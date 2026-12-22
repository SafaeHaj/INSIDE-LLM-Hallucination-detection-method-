"""Statistics of the failure analysis. All uncertainty comes from one cluster bootstrap.

Questions about the same CoQA story are not independent, so whole stories are resampled. The same
resamples are used for every statistic, which makes differences between methods or groups paired.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata


class ClusterBootstrap:
    def __init__(self, clusters, n: int = 2000, level: float = 0.95, seed: int = 42):
        codes, names = pd.factorize(np.asarray(clusters))
        rng = np.random.default_rng(seed)
        draws = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=n)
        self.weights = draws[:, codes]  # how often each row appears in each resample
        self.level = level

    def replicate(self, statistic, *arrays, mask=None) -> np.ndarray:
        """statistic(*arrays) on every resample, restricted to mask; NaN where it is undefined."""
        rows = np.arange(self.weights.shape[1]) if mask is None else np.flatnonzero(mask)
        arrays = [np.asarray(a)[rows] for a in arrays]
        out = np.empty(len(self.weights))
        for b, w in enumerate(self.weights[:, rows]):
            idx = np.repeat(np.arange(len(rows)), w)
            out[b] = statistic(*(a[idx] for a in arrays)) if len(idx) else np.nan
        return out

    def interval(self, replicates: np.ndarray) -> tuple[float, float]:
        """Percentile interval; undefined if more than 5 % of the resamples are."""
        valid = replicates[np.isfinite(replicates)]
        if len(valid) < 0.95 * len(replicates):
            return float("nan"), float("nan")
        lo, hi = np.quantile(valid, [(1 - self.level) / 2, (1 + self.level) / 2])
        return float(lo), float(hi)


def risk_auroc(wrong, risk) -> float:
    """P(a wrong answer has a higher risk score than a correct one); ties count one half."""
    wrong = np.asarray(wrong, dtype=bool)
    n1, n0 = wrong.sum(), (~wrong).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(risk)[wrong].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def stratified_auroc(wrong, risk, strata) -> float:
    """AUROC over the (wrong, correct) pairs that share a stratum.

    It asks whether the score still ranks answers once the stratifying variable is held fixed: 0.5
    is chance. Every pair has equal weight, so a stratum weighs (wrong x correct) of its rows.
    """
    wrong, risk, strata = np.asarray(wrong, dtype=bool), np.asarray(risk), np.asarray(strata)
    concordant = pairs = 0.0
    for s in np.unique(strata):
        m = strata == s
        n = float(wrong[m].sum() * (~wrong[m]).sum())
        if n:
            concordant += n * risk_auroc(wrong[m], risk[m])
            pairs += n
    return concordant / pairs if pairs else float("nan")


def spearman(x, y) -> float:
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def partial_spearman(x, y, controls) -> float:
    """Rank correlation of x and y after removing what the controls (rows x variables) explain linearly in ranks."""
    ranks = np.column_stack([np.ones(len(x)), *(rankdata(c) for c in np.asarray(controls, dtype=float).T)])
    residual = lambda v: v - ranks @ np.linalg.lstsq(ranks, v, rcond=None)[0]
    rx, ry = residual(rankdata(x)), residual(rankdata(y))
    if rx.std() < 1e-9 or ry.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def informative_rows(wrong, strata) -> int:
    """Rows whose stratum holds both classes: the only ones a stratified AUROC uses."""
    table = pd.DataFrame({"wrong": np.asarray(wrong, dtype=bool), "strata": np.asarray(strata)})
    return int((table.groupby("strata")["wrong"].transform("nunique") == 2).sum())


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values; NaN entries were not tested and are not counted."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p), np.nan)
    tested = np.flatnonzero(np.isfinite(p))
    order = tested[np.argsort(p[tested])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def bootstrap_p(estimate: float, replicates: np.ndarray) -> float:
    """Two-sided p-value of estimate = 0, from the bootstrap standard error (normal approximation)."""
    valid = replicates[np.isfinite(replicates)]
    if not np.isfinite(estimate) or len(valid) < 0.95 * len(replicates) or valid.std() == 0:
        return float("nan")
    return float(2 * norm.sf(abs(estimate) / valid.std(ddof=1)))


def gmean_threshold(wrong, risk) -> float:
    """Threshold maximising sqrt(TPR * (1 - FPR)), as in the paper; risk above it means 'flag'."""
    wrong, risk = np.asarray(wrong, dtype=bool), np.asarray(risk, dtype=float)
    if wrong.all() or not wrong.any():
        raise ValueError("A threshold needs both correct and wrong answers")
    values = np.unique(risk)
    candidates = np.concatenate([[values[0] - 1], (values[:-1] + values[1:]) / 2])
    flagged = risk[None, :] > candidates[:, None]
    gmean = np.sqrt(flagged[:, wrong].mean(1) * (1 - flagged[:, ~wrong].mean(1)))
    return float(candidates[np.argmax(gmean)])


def cross_fitted_flags(wrong, risk, clusters, folds: int = 5, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Flag each question with a threshold chosen on the other folds; clusters are never split."""
    wrong, risk = np.asarray(wrong, dtype=bool), np.asarray(risk, dtype=float)
    codes, names = pd.factorize(np.asarray(clusters))
    folds = min(folds, len(names))
    fold = (np.random.default_rng(seed).permutation(len(names)) % folds)[codes]
    thresholds = np.empty(len(risk))
    for f in range(folds):
        thresholds[fold == f] = gmean_threshold(wrong[fold != f], risk[fold != f])
    return risk > thresholds, thresholds


def overlap_coefficient(a, b, bins: int = 20) -> float:
    """Shared area of two histograms on common bins: 1 = identical, 0 = disjoint."""
    edges = np.histogram_bin_edges(np.concatenate([a, b]), bins)
    pa, pb = np.histogram(a, edges)[0] / len(a), np.histogram(b, edges)[0] / len(b)
    return float(np.minimum(pa, pb).sum())


def quantile_groups(values: pd.Series, q: int) -> pd.Series:
    """Quantile bins labelled with their actual range. Ties are never split, so heavily tied values
    (many one-word answers) give fewer and unequal bins, which the group sizes then show."""
    bins = pd.qcut(values, q, duplicates="drop") if values.nunique() > 1 else pd.Series([0] * len(values), index=values.index)
    ranges = values.groupby(bins, observed=True).agg(["min", "max"])
    labels = {b: f"{r['min']:g}" if r["min"] == r["max"] else f"{r['min']:g}-{r['max']:g}" for b, r in ranges.iterrows()}
    ordered = pd.Categorical([labels[b] for b in bins], categories=list(labels.values()), ordered=True)
    return pd.Series(ordered, index=values.index)
