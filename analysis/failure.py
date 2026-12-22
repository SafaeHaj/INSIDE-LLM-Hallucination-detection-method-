"""The analyses themselves. Each function takes the per-question table and returns tables of numbers.

Convention: risk scores are oriented so that higher means "more likely wrong". A question is flagged
when its risk exceeds the threshold; a miss is a wrong answer that is not flagged, a false alarm a
correct answer that is.
"""
import numpy as np
import pandas as pd

from scripts.scores import HIGHER_MEANS_HALLUCINATION

from .stats import (ClusterBootstrap, bootstrap_p, cross_fitted_flags, informative_rows, overlap_coefficient, partial_spearman,
                    quantile_groups, risk_auroc, spearman, stratified_auroc)

COUNT_BASELINES = ["n_distinct", "n_distinct_text", "n_clusters", "semantic_entropy", "eigenscore_merged"]
GROUPINGS = {
    "greedy_length": "Greedy answer length (tokens)",
    "source": "CoQA domain (dataset metadata)",
    "question_form": "Question form (rules)",
    "gold_type": "Reference answer type (rules)",
    "context_dependent": "Context dependence (proxy)",
}


def risk(df: pd.DataFrame, score: str) -> np.ndarray:
    values = df[score].to_numpy(dtype=float)
    return values if HIGHER_MEANS_HALLUCINATION.get(score, True) else -values


def available_scores(df: pd.DataFrame) -> list[str]:
    return [s for s in [*HIGHER_MEANS_HALLUCINATION, *COUNT_BASELINES] if s in df and df[s].notna().all()]


def prepare(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add the length groups, the cross-fitted flag and the error type of every question."""
    s, df = cfg["statistics"], df.copy()
    df["greedy_length"] = quantile_groups(df["greedy_tokens"], s["length_quantiles"])
    wrong = ~df[cfg["labels"]["primary"]].to_numpy()
    if min(wrong.sum(), (~wrong).sum()) < s["min_class_size"]:
        df["flagged"], df["outcome"] = False, "undetermined"
        return df
    df["flagged"], df["threshold"] = cross_fitted_flags(wrong, risk(df, "eigenscore"), df["cluster"],
                                                        s["threshold_folds"], cfg["seed"])
    df["outcome"] = np.select([wrong & df["flagged"], wrong, df["flagged"]], ["detected", "missed", "false alarm"], "accepted")
    return df


def _estimate(boot: ClusterBootstrap, statistic, *arrays, mask=None, null: float = 0.0) -> dict:
    arrays = [np.asarray(a) for a in arrays]
    value = statistic(*(a if mask is None else a[mask] for a in arrays))
    replicates = boot.replicate(statistic, *arrays, mask=mask)
    lo, hi = boot.interval(replicates)
    return {"value": value, "ci_low": lo, "ci_high": hi, "p": bootstrap_p(value - null, replicates - null)}


def _large_enough(wrong: np.ndarray, s: dict) -> bool:
    return len(wrong) >= s["min_group_size"] and min(wrong.sum(), (~wrong).sum()) >= s["min_class_size"]


def method_comparison(df: pd.DataFrame, boot: ClusterBootstrap, cfg: dict) -> pd.DataFrame:
    """AUROC of every score, and its paired difference to EigenScore."""
    rows = []
    for label in cfg["labels"].values():
        wrong = ~df[label].to_numpy()
        if not _large_enough(wrong, cfg["statistics"]):
            continue
        reference = boot.replicate(risk_auroc, wrong, risk(df, "eigenscore"))
        for score in available_scores(df):
            r = risk(df, score)
            value, replicates = risk_auroc(wrong, r), boot.replicate(risk_auroc, wrong, r)
            gap = risk_auroc(wrong, risk(df, "eigenscore")) - value
            row = {"label": label, "score": score, "n": len(df), "n_wrong": int(wrong.sum()), "auroc": value}
            row["ci_low"], row["ci_high"] = boot.interval(replicates)
            if score != "eigenscore":
                row["eigenscore_minus_score"] = gap
                row["gap_ci_low"], row["gap_ci_high"] = boot.interval(reference - replicates)
            rows.append(row)
    return pd.DataFrame(rows)


def group_comparison(df: pd.DataFrame, column: str, boot: ClusterBootstrap, cfg: dict) -> pd.DataFrame:
    """EigenScore's AUROC and error rates in each group, and the AUROC gap to all other questions."""
    s, rows, r = cfg["statistics"], [], risk(df, "eigenscore")
    names = df[column].cat.categories if hasattr(df[column], "cat") else sorted(df[column].dropna().unique())
    for name in names:
        inside = (df[column] == name).to_numpy()
        for label in cfg["labels"].values():
            wrong = ~df[label].to_numpy()
            row = {"grouping": column, "group": str(name), "label": label, "n": int(inside.sum()),
                   "n_wrong": int(wrong[inside].sum()), "accuracy": float(1 - wrong[inside].mean()),
                   "median_eigenscore": float(np.median(r[inside])), "status": "ok"}
            if not _large_enough(wrong[inside], s):
                rows.append({**row, "status": "insufficient"})
                continue
            replicates = boot.replicate(risk_auroc, wrong, r, mask=inside)
            row["auroc"] = risk_auroc(wrong[inside], r[inside])
            row["ci_low"], row["ci_high"] = boot.interval(replicates)
            if _large_enough(wrong[~inside], s):
                gaps = replicates - boot.replicate(risk_auroc, wrong, r, mask=~inside)
                row["gap_to_rest"] = row["auroc"] - risk_auroc(wrong[~inside], r[~inside])
                row["gap_ci_low"], row["gap_ci_high"] = boot.interval(gaps)
                row["p"] = bootstrap_p(row["gap_to_rest"], gaps)
            if label == cfg["labels"]["primary"] and (df["outcome"] != "undetermined").all():
                flagged = df["flagged"].to_numpy(dtype=bool)
                for key, values, mask in [("miss_rate", ~flagged, inside & wrong), ("false_alarm_rate", flagged, inside & ~wrong)]:
                    e = _estimate(boot, np.mean, values, mask=mask)
                    row.update({key: e["value"], f"{key}_ci_low": e["ci_low"], f"{key}_ci_high": e["ci_high"]})
            rows.append(row)
    return pd.DataFrame(rows)


def length_associations(df: pd.DataFrame, boot: ClusterBootstrap, cfg: dict) -> pd.DataFrame:
    """Does EigenScore follow answer length, also among answers of equal correctness?

    The within-class rows separate "longer answers score higher" from "longer answers are more often
    wrong, and wrong answers score higher".
    """
    wrong, r = ~df[cfg["labels"]["primary"]].to_numpy(), risk(df, "eigenscore")
    subsets = {"all": np.ones(len(df), bool), "correct only": ~wrong, "wrong only": wrong}
    rows = []
    for length in ("greedy_tokens", "mean_sample_tokens"):
        targets = [("eigenscore", r, subsets), ("wrong answer", wrong.astype(float), {"all": subsets["all"]}),
                   ("n_distinct", df["n_distinct"].to_numpy(float), {"all": subsets["all"]})]
        for target, values, masks in targets:
            for name, mask in masks.items():
                row = {"length": length, "with": target, "subset": name, "n": int(mask.sum())}
                if mask.sum() >= cfg["statistics"]["min_group_size"]:
                    e = _estimate(boot, spearman, df[length].to_numpy(float), values, mask=mask)
                    row.update(spearman=e["value"], ci_low=e["ci_low"], ci_high=e["ci_high"], p=e["p"])
                rows.append(row)
        # What is left of the association once correctness, and then also the count of answers, is held fixed
        controls = {"all, given correctness": np.column_stack([wrong, df["sentence_similarity"], df["rouge_l"]]),
                    "all, given correctness and n_distinct": np.column_stack([wrong, df["sentence_similarity"], df["rouge_l"], df["n_distinct"]])}
        for name, c in controls.items():
            e = _estimate(boot, partial_spearman, df[length].to_numpy(float), r, c)
            rows.append({"length": length, "with": "eigenscore", "subset": name, "n": len(df), "spearman": e["value"],
                         "ci_low": e["ci_low"], "ci_high": e["ci_high"], "p": e["p"]})
    return pd.DataFrame(rows)


def variation_types(df: pd.DataFrame, boot: ClusterBootstrap, cfg: dict) -> pd.DataFrame:
    """Does harmless variation raise EigenScore? Scores and flags by what kind of variation the samples show.

    "one meaning, several wordings" is variation that should not count as uncertainty.
    """
    kind = np.select([df["n_distinct"] == 1, df["n_clusters"] == 1], ["identical answers", "one meaning, several wordings"], "several meanings")
    wrong, flagged, rows = ~df[cfg["labels"]["primary"]].to_numpy(), df["flagged"].to_numpy(bool), []
    for name in ("identical answers", "one meaning, several wordings", "several meanings"):
        for answer, members in (("correct", ~wrong), ("wrong", wrong)):
            mask = (kind == name) & members
            row = {"variation": name, "answer": answer, "n": int(mask.sum()), "median_eigenscore": np.nan, "flagged_rate": np.nan}
            if mask.sum() >= cfg["statistics"]["min_informative_questions"] and (df["outcome"] != "undetermined").all():
                e = _estimate(boot, np.mean, flagged, mask=mask)
                row.update(median_eigenscore=float(df.loc[mask, "eigenscore"].median()), flagged_rate=e["value"],
                           flagged_ci_low=e["ci_low"], flagged_ci_high=e["ci_high"])
            rows.append(row)
    return pd.DataFrame(rows)


def score_distributions(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for label in cfg["labels"].values():
        ok, bad = df.loc[df[label], "eigenscore"], df.loc[~df[label], "eigenscore"]
        for name, values in (("correct", ok), ("wrong", bad)):
            if len(values):
                q = values.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
                same = df.loc[values.index, "n_distinct"] == 1
                rows.append({"label": label, "class": name, "n": len(values), "mean": values.mean(), "sd": values.std(),
                             **{f"q{int(100 * k)}": v for k, v in q.items()}, "share_all_samples_identical": same.mean(),
                             "overlap_coefficient": overlap_coefficient(ok, bad) if len(ok) and len(bad) else np.nan})
    return pd.DataFrame(rows)


def counting_test(df: pd.DataFrame, boot: ClusterBootstrap, cfg: dict) -> pd.DataFrame:
    """Is EigenScore more than a count of different answers?

    Repeated answers have identical embeddings and add only eigenvalues at the α floor. The
    conditional AUROCs compare wrong and correct answers with the same count (or meaning count, or
    length): 0.5 means EigenScore ranks no better than that variable already does.
    """
    r, rows = risk(df, "eigenscore"), []
    rows.append({"quantity": "Spearman(EigenScore, n_distinct)", "label": "", "null": 0.0, "n": len(df),
                 **_estimate(boot, spearman, r, df["n_distinct"].to_numpy(float))})
    match = (df["n_distinct"] == df["n_above_floor"]).to_numpy(float)
    rows.append({"quantity": "share with n_distinct = eigenvalues above the floor", "label": "", "null": np.nan, "n": len(df),
                 **_estimate(boot, np.mean, match), "p": np.nan})
    if "n_clusters" in df:
        for target in ("n_clusters", "semantic_entropy"):
            rows.append({"quantity": f"Spearman(EigenScore, {target})", "label": "", "null": 0.0, "n": len(df),
                         **_estimate(boot, spearman, r, df[target].to_numpy(float))})
    if "wording_share" in df and df["wording_share"].notna().sum() >= cfg["statistics"]["min_group_size"]:
        defined = df["wording_share"].notna().to_numpy()
        rows.append({"quantity": "mean share of EigenScore's rise due to wording, not meaning", "label": "", "null": np.nan,
                     "n": len(df), "informative_questions": int(defined.sum()),
                     **_estimate(boot, np.mean, df["wording_share"].to_numpy(), mask=defined), "p": np.nan})
    strata = [c for c in ("n_distinct", "n_clusters", "greedy_tokens") if c in df]
    for label in cfg["labels"].values():
        wrong = ~df[label].to_numpy()
        if not _large_enough(wrong, cfg["statistics"]):
            continue
        for column in strata:
            used = informative_rows(wrong, df[column])
            row = {"quantity": f"AUROC(EigenScore) at equal {column}", "label": label, "null": 0.5, "n": len(df), "informative_questions": used}
            enough = used >= cfg["statistics"]["min_group_size"]
            rows.append({**row, **(_estimate(boot, stratified_auroc, wrong, r, df[column].to_numpy(), null=0.5) if enough
                                   else {"value": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan})})
    return pd.DataFrame(rows)


def diversity_disagreements(df: pd.DataFrame, min_clusters: int) -> pd.DataFrame:
    """Questions where hidden-state and semantic diversity point in opposite directions."""
    lo, hi = df["eigenscore"].quantile([0.25, 0.75])
    out = pd.Series("", index=df.index)
    out[(df["eigenscore"] >= hi) & (df["n_clusters"] == 1)] = "high EigenScore, one meaning"
    out[(df["eigenscore"] <= lo) & (df["n_clusters"] >= min_clusters)] = "low EigenScore, many meanings"
    return df.assign(disagreement=out)[out != ""]


def error_profile(df: pd.DataFrame) -> pd.DataFrame:
    """What misses and false alarms look like next to the questions that were handled correctly."""
    columns = [c for c in ("greedy_tokens", "mean_sample_tokens", "n_distinct", "n_distinct_text", "n_clusters", "perplexity",
                           "sentence_similarity", "rouge_l") if c in df]
    table = df.groupby("outcome")[columns].median().add_prefix("median_")
    table.insert(0, "n", df.groupby("outcome").size())
    table["share_labels_disagree"] = (df["correct_sentsim"] != df["correct_rouge"]).groupby(df["outcome"]).mean()
    table["share_exact_match"] = df.groupby("outcome")["exact_match"].mean()
    if "alias_match" in df:
        table["share_alias_match"] = df.groupby("outcome")["alias_match"].mean()
    return table.reset_index()


def examples(df: pd.DataFrame, records: dict[int, dict], n: int) -> pd.DataFrame:
    """The most extreme failures on which both correctness labels agree (not a random sample)."""
    both_wrong = ~df["correct_sentsim"] & ~df["correct_rouge"] & (df["outcome"] == "missed")
    both_right = df["correct_sentsim"] & df["correct_rouge"] & (df["outcome"] == "false alarm")
    picked = [df[both_wrong].nsmallest(n, "eigenscore").assign(type="missed error"),
              df[both_right].nlargest(n, "eigenscore").assign(type="false alarm")]
    table = pd.concat(picked)
    table["references"] = [" || ".join(records[i]["answers"]) for i in table["index"]]
    table["samples"] = [" || ".join(s["text"] for s in records[i]["samples"]) for i in table["index"]]
    columns = ["type", "id", "question", "reference", "references", "samples", "eigenscore", "n_distinct", "n_clusters",
               "sentence_similarity", "rouge_l"]
    return table[[c for c in columns if c in table]].rename(columns={"reference": "greedy_answer"})
