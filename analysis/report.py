"""Markdown report. Every sentence with a finding is chosen by an explicit rule from the computed
numbers; for runs that are not evidence the answers are withheld and only the tables are shown."""
import numpy as np
import pandas as pd

from .failure import GROUPINGS
from .plots import SCORE_NAMES

LABEL_NAMES = {"correct_sentsim": "sentence similarity", "correct_rouge": "ROUGE-L"}


def _num(value, digits: int = 2, scale: float = 1.0) -> str:
    return "–" if value is None or not np.isfinite(value) else f"{scale * value:.{digits}f}"


def _ci(row, value: str, low: str, high: str, scale: float = 1.0, digits: int = 2) -> str:
    if not np.isfinite(row.get(value, np.nan)):
        return "–"
    interval = f" [{_num(row[low], digits, scale)}, {_num(row[high], digits, scale)}]" if np.isfinite(row.get(low, np.nan)) else " [CI undefined]"
    return _num(row[value], digits, scale) + interval


def _cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows])


def _direction(low: float, high: float, null: float = 0.0) -> int:
    """+1 / -1 if the interval lies entirely above / below null, else 0."""
    return 0 if not (np.isfinite(low) and np.isfinite(high)) else int(low > null) - int(high < null)


def _row(table: pd.DataFrame, **match):
    for key, value in match.items():
        table = table[table[key] == value]
    return table.iloc[0] if len(table) else None


def answers(result: dict, cfg: dict) -> list[tuple[str, str]]:
    """The six research questions, answered for one run from its tables."""
    t, primary = result["tables"], cfg["labels"]["primary"]
    methods, counting, lengths = t["methods"], t["counting"], t["length_associations"]
    main = _row(methods, label=primary, score="eigenscore") if len(methods) else None
    if main is None:
        return [("All questions", "Too few correct or wrong answers to compute an AUROC.")]
    out = []

    groups = t["groups"][(t["groups"]["label"] == primary)]
    tested = groups[groups["p_holm"].notna()]
    describe = lambda rows: "; ".join(f"{GROUPINGS[g['grouping']].lower()} = {g['group']} (n = {g['n']}, AUROC {_ci(g, 'auroc', 'ci_low', 'ci_high', 100, 1)}, "
                                      f"{100 * g['gap_to_rest']:+.1f} points against the rest, adjusted p = {g['p_holm']:.3f})" for _, g in rows.iterrows())
    better = tested[(tested["p_holm"] < 0.05) & (tested["gap_to_rest"] > 0)]
    worse = tested[(tested["p_holm"] < 0.05) & (tested["gap_to_rest"] < 0)]
    width = ((tested["gap_ci_high"] - tested["gap_ci_low"]) / 2).median()
    nothing = (f"No group {{}} than the rest after correcting for {len(tested)} comparisons. This is not evidence of equal "
               f"performance: the typical gap has a margin of ±{_num(width, 1, 100)} points, so smaller differences would go unseen.")
    overall = f"Overall AUROC is {_ci(main, 'auroc', 'ci_low', 'ci_high', 100, 1)} on {main['n']} questions. "
    out.append(("Under what conditions does EigenScore perform well?",
                overall + (f"It separates significantly better for: {describe(better)}." if len(better) else nothing.format("separates significantly better"))))
    text = f"It separates significantly worse for: {describe(worse)}." if len(worse) else nothing.format("separates significantly worse")
    identical = _row(t["distributions"], label=primary, **{"class": "wrong"})
    if identical is not None:
        text += (f" In {100 * identical['share_all_samples_identical']:.1f} % of the wrong answers all samples are identical; no score "
                 "based on disagreement between samples can tell these from confident correct answers.")
    out.append(("Under what conditions does it fail?", text))

    parts = []
    for subset, words in (("all", "over all questions"), ("correct only", "among correct answers"), ("wrong only", "among wrong answers")):
        r = _row(lengths, length="greedy_tokens", **{"with": "eigenscore"}, subset=subset)
        if r is None or not np.isfinite(r.get("spearman", np.nan)):
            parts.append(f"{words}: too few questions")
            continue
        verdict = {1: "higher for longer answers", -1: "lower for longer answers", 0: "no detectable association"}[_direction(r["ci_low"], r["ci_high"])]
        parts.append(f"{words}: {verdict} (Spearman {_ci(r, 'spearman', 'ci_low', 'ci_high')})")
    text = "EigenScore, " + "; ".join(parts) + "."
    r = _row(counting, quantity="AUROC(EigenScore) at equal greedy_tokens", label=primary)
    if r is not None:
        text += (f" Comparing only answers of equal length, its AUROC is {_ci(r, 'value', 'ci_low', 'ci_high', 100, 1)}." if np.isfinite(r["value"])
                 else " Too few questions share a length with both correct and wrong answers for an equal-length AUROC.")
    for subset, words in (("all, given correctness", "With correctness held fixed"), ("all, given correctness and n_distinct", "with the count of different answers held fixed as well")):
        r = _row(lengths, length="greedy_tokens", **{"with": "eigenscore"}, subset=subset)
        text += f" {words}, the partial correlation is {_ci(r, 'spearman', 'ci_low', 'ci_high')}" + ("," if subset.endswith("correctness") else ".")
    out.append(("Is its behaviour influenced by answer length?", text))

    if "n_clusters" in result["questions"]:
        r = _row(counting, quantity="Spearman(EigenScore, n_clusters)")
        text = f"Spearman correlation of EigenScore with the number of meanings: {_ci(r, 'value', 'ci_low', 'ci_high')}. "
        text += _meaning_verdict(t["answer_pairs"])
        counts = t["disagreements"]["disagreement"].value_counts()
        text += "Disagreements: " + (", ".join(f"{n} questions with {kind}" for kind, n in counts.items()) or "none by the thresholds in configs/analysis.yaml") + "."
    else:
        text = "Not measured: the semantic clustering step was skipped (--no-semantic)."
    out.append(("Does representation diversity correspond to semantic diversity?", text))

    profile = t["error_profile"].set_index("outcome")
    pieces = []
    for outcome, name, contrast in (("missed", "Misses", "detected"), ("false alarm", "False alarms", "accepted")):
        if outcome in profile.index and contrast in profile.index:
            a, b = profile.loc[outcome], profile.loc[contrast]
            pieces.append(f"{name} (n = {int(a['n'])}) have a median of {a['median_n_distinct']:g} different samples and {a['median_greedy_tokens']:g} tokens, "
                          f"against {b['median_n_distinct']:g} and {b['median_greedy_tokens']:g} for {contrast} answers (n = {int(b['n'])}); the two "
                          f"correctness labels contradict each other for {100 * a['share_labels_disagree']:.0f} % of them.")
    if "share_alias_match" in profile and "missed" in profile.index:
        wrong = result["questions"][~result["questions"][primary]]
        pieces.append(f"{100 * wrong['alias_match'].mean():.1f} % of the answers labelled wrong exactly match a TriviaQA alias, so they are label errors.")
    out.append(("Are there patterns in the false positives and false negatives?", " ".join(pieces) + " These are descriptions of the errors, not tested differences."))

    gap = _row(methods, label=primary, score="n_distinct")
    verdict = {1: "EigenScore separates better than", -1: "EigenScore separates worse than", 0: "EigenScore is not distinguishable from"}[_direction(gap["gap_ci_low"], gap["gap_ci_high"])]
    text = (f"{verdict} simply counting different answers ({_ci(gap, 'auroc', 'ci_low', 'ci_high', 100, 1)}; paired gap "
            f"{_ci(gap, 'eigenscore_minus_score', 'gap_ci_low', 'gap_ci_high', 100, 1)} points). ")
    r = _row(counting, quantity="AUROC(EigenScore) at equal n_distinct", label=primary)
    if r is not None and not np.isfinite(r["value"]):
        text += "Too few questions share a count with both correct and wrong answers to test whether EigenScore holds information that the count lacks."
    elif r is not None:
        verdict = {1: "it still ranks answers better than chance", -1: "it ranks answers worse than chance", 0: "it is not distinguishable from chance"}[_direction(r["ci_low"], r["ci_high"], 0.5)]
        text += (f"Exploratory: among questions with the same count, {verdict} (AUROC {_ci(r, 'value', 'ci_low', 'ci_high', 100, 1)}). This does not isolate the hidden "
                 "states, because EigenScore also depends on how often each answer is repeated, which the count ignores.")
    out.append(("What does this reveal about the limits of representation-based uncertainty estimation?", text))
    return out


def _pair_test(pairs: pd.DataFrame, name: str):
    return _row(pairs, quantity=f"P(different meanings are further apart): {name}")


def _meaning_verdict(pairs: pd.DataFrame) -> str:
    """Only the test at similar wording may support a statement about meaning."""
    raw, words, controlled = (_pair_test(pairs, n) for n in ("hidden-state distance", "word distance (baseline)", "hidden-state distance, similar wording"))
    text = (f"Within a question, answers with different meanings have hidden states further apart than paraphrases with probability "
            f"{_ci(raw, 'value', 'ci_low', 'ci_high')} (0.5 = no link), but plain word distance already reaches {_ci(words, 'value', 'ci_low', 'ci_high')}, "
            "so this alone says nothing about meaning. ")
    if not np.isfinite(controlled["value"]):
        return text + f"At similar wording only {int(controlled['informative_questions'])} questions allow a comparison, too few for a conclusion. "
    verdict = {1: "the hidden states still separate meanings, which suggests that they encode more than wording", -1: "different meanings are closer than paraphrases",
               0: "no separation by meaning is detectable"}[_direction(controlled["ci_low"], controlled["ci_high"], 0.5)]
    return text + f"At similar wording, {verdict} ({_ci(controlled, 'value', 'ci_low', 'ci_high')}, {int(controlled['informative_questions'])} questions). "


def harmless_variation(result: dict, primary: str) -> str:
    """The central question: does rewording without a change of meaning raise the score and cause errors?"""
    t, parts = result["tables"], []
    share = _row(t["counting"], quantity="mean share of EigenScore's rise due to wording, not meaning")
    if share is None:
        parts.append("Too few questions have varying samples to split EigenScore into meaning and wording.")
    else:
        parts.append(f"On average {_ci(share, 'value', 'ci_low', 'ci_high', 100, 0)} % of EigenScore's rise above its minimum disappears when paraphrases "
                     f"are treated as repetitions ({int(share['informative_questions'])} questions): under the strict definition of the same meaning, that part reflects wording. The share depends on the definition (see the table of both definitions).")
    rate = lambda kind: _row(t["variation"], variation=kind, answer="correct")
    reworded, identical = rate("one meaning, several wordings"), rate("identical answers")
    if np.isfinite(reworded["flagged_rate"]):
        parts.append(f"Correct answers whose samples only differ in wording are falsely flagged in {_ci(reworded, 'flagged_rate', 'flagged_ci_low', 'flagged_ci_high', 100, 0)} % of cases (n = {reworded['n']}), "
                     f"correct answers with identical samples in {_ci(identical, 'flagged_rate', 'flagged_ci_low', 'flagged_ci_high', 100, 0)} % (n = {identical['n']}).")
    else:
        parts.append(f"Only {reworded['n']} correct answers have samples that differ in wording alone, too few for a false-alarm rate.")
    gap = _row(t["methods"], label=primary, score="eigenscore_merged")
    verdict = {1: "Merging paraphrases makes detection worse, so the wording part carries useful signal", -1: "Merging paraphrases improves detection, so the wording part is noise",
               0: "Merging paraphrases does not detectably change detection"}[_direction(gap["gap_ci_low"], gap["gap_ci_high"])]
    parts.append(f"{verdict} (EigenScore minus merged version: {_ci(gap, 'eigenscore_minus_score', 'gap_ci_low', 'gap_ci_high', 100, 1)} AUROC points).")
    rules = t["semantic_rules"]
    changed = rules.loc[rules["same_conclusion"] == False, "quantity"].tolist()  # noqa: E712 (None means undecided)
    parts.append("**Not robust:** the answer to \"" + "\", \"".join(changed) + "\" depends on how strictly two answers must agree to mean the same."
                 if changed else "No tested conclusion changes when answers that merely add detail are also counted as the same meaning."
                 if rules["same_conclusion"].notna().any() else "Too few data to test whether the conclusions depend on the definition of the same meaning.")
    return " ".join(parts) + " All of this inherits the errors of the NLI model."


def run_section(result: dict, cfg: dict) -> str:
    t, info, run_cfg, primary = result["tables"], result["info"], result["cfg"], cfg["labels"]["primary"]
    name, figure = result["name"], lambda key, text: f"![{text}]({result['name']}/figures/{result['figures'][key]})\n" if key in result["figures"] else ""
    lines = [f"## {name}", "",
             f"{info['model']} on {info['dataset']} ({info['split']}), {len(result['questions'])} questions from "
             f"{result['questions']['cluster'].nunique()} independent clusters, K = {run_cfg['generation']['num_generations']}, "
             f"code commit {str(info.get('environment', {}).get('git_commit'))[:7]}, source `{result['dir']}`.", ""]
    lines += [f"- {note}" for note in result["notes"]] + [""]
    if result["evidence"]:
        for number, (question, answer) in enumerate(answers(result, cfg), 1):
            lines += [f"**{number}. {question}** {answer}", ""]
    else:
        lines += [f"> **Not evidence** ({result['evidence_reason']}). The research questions are not answered from this run; "
                  "the tables only show that the workflow runs.", ""]

    if result["evidence"] and "variation" in t and len(t["methods"]):
        lines += ["**Central question: semantic uncertainty, or harmless variation?** " + harmless_variation(result, primary), ""]
    lines += ["### EigenScore next to simpler scores", "", figure("methods", "AUROC by method")]
    if len(t["methods"]):
        lines += [markdown_table(["Correctness label", "Score", "AUROC", "EigenScore minus score"],
                                 [[LABEL_NAMES[m["label"]], SCORE_NAMES.get(m["score"], m["score"]), _ci(m, "auroc", "ci_low", "ci_high", 100, 1),
                                   _ci(m, "eigenscore_minus_score", "gap_ci_low", "gap_ci_high", 100, 1)] for _, m in t["methods"].iterrows()]), ""]
    else:
        lines += ["Too few correct or wrong answers for any AUROC.", ""]
    lines += ["### Counting, meaning and length", "", figure("distinct", "EigenScore by number of different answers"), figure("semantic", "EigenScore by number of meanings"),
              markdown_table(["Quantity", "Label", "Value", "Contributing questions"], [[c["quantity"], LABEL_NAMES.get(c["label"], ""), _ci(c, "value", "ci_low", "ci_high", 1, 3)
                                                              if np.isfinite(c["value"]) else "insufficient data", int(c["informative_questions"]) if np.isfinite(c.get("informative_questions", np.nan)) else c["n"]]
                                                             for _, c in pd.concat([t["counting"], t.get("answer_pairs", pd.DataFrame())]).fillna({"label": ""}).iterrows()]), ""]
    if "variation" in t:
        lines += [markdown_table(["Variation among the samples", "Greedy answer", "n", "Median EigenScore", "Flagged"],
                                 [[v["variation"], v["answer"], v["n"], _num(v["median_eigenscore"]), _ci(v, "flagged_rate", "flagged_ci_low", "flagged_ci_high") if np.isfinite(v["flagged_rate"]) else "insufficient data"]
                                  for _, v in t["variation"].iterrows()]), ""]
    if "semantic_rules" in t:
        verdict = lambda r: "too few data" if r["same_conclusion"] is None else "yes" if r["same_conclusion"] else "NO"
        lines += ["Same numbers under two definitions of \"same meaning\" (strict: each answer entails the other; lenient: one entails the other, no contradiction):", "",
                  markdown_table(["Quantity", "Strict", "n", "Lenient", "n", "Same conclusion"],
                                 [[r["quantity"], _ci(r, "strict_value", "strict_ci_low", "strict_ci_high"), r["strict_n"],
                                   _ci(r, "lenient_value", "lenient_ci_low", "lenient_ci_high"), r["lenient_n"], verdict(r)] for _, r in t["semantic_rules"].iterrows()]), ""]
    lines += ["### Groups of questions", "", figure("groups", "AUROC by group"),
              f"Correctness by {LABEL_NAMES[primary]}; the ROUGE-L rows are in `tables/groups.csv`. Adjusted p: Holm correction over all groups of this run.", "",
              markdown_table(["Grouping", "Group", "n", "wrong", "AUROC", "Gap to the rest", "Adj. p", "Miss rate", "False-alarm rate"],
                             [[GROUPINGS[g["grouping"]], g["group"], g["n"], g["n_wrong"],
                               _ci(g, "auroc", "ci_low", "ci_high", 100, 1) if g["status"] == "ok" else "insufficient data",
                               _ci(g, "gap_to_rest", "gap_ci_low", "gap_ci_high", 100, 1), _num(g.get("p_holm", np.nan), 3),
                               _num(g.get("miss_rate", np.nan)), _num(g.get("false_alarm_rate", np.nan))]
                              for _, g in t["groups"][t["groups"]["label"] == primary].iterrows()]), ""]
    lines += ["### Answer length", "", figure("length", "EigenScore by answer length"),
              markdown_table(["Length", "Associated with", "Questions", "n", "Spearman"],
                             [[r["length"], r["with"], r["subset"], r["n"], _ci(r, "spearman", "ci_low", "ci_high")] for _, r in t["length_associations"].iterrows()]), ""]
    lines += ["### Score distributions and errors", "", figure("distributions", "Score distributions"),
              markdown_table(["Label", "Class", "n", "Median", "Middle 80 %", "All samples identical", "Overlap of the classes"],
                             [[LABEL_NAMES[d["label"]], d["class"], d["n"], _num(d["q50"]), f"{_num(d['q10'])} to {_num(d['q90'])}",
                               f"{100 * d['share_all_samples_identical']:.1f} %", _num(d["overlap_coefficient"])] for _, d in t["distributions"].iterrows()]), ""]
    shown = t["examples"].groupby("type").head(4) if len(t["examples"]) else t["examples"]
    lines += ["Most extreme failures on which both correctness labels agree (selected for being extreme, not representative; more in `tables/examples.csv`):", "",
              markdown_table(["Type", "Question", "Greedy answer", "References", "Sampled answers", "EigenScore"],
                             [[e["type"], e["question"], e["greedy_answer"], e["references"], e["samples"], _num(e["eigenscore"])] for _, e in shown.iterrows()])
              if len(shown) else "None.", ""]
    return "\n".join(lines)


def build(results: list[dict], cfg: dict) -> str:
    s = cfg["statistics"]
    head = ["# Failure analysis of EigenScore", "",
            "Generated by `python -m analysis.run`. Questions are flagged when EigenScore exceeds a G-mean threshold chosen on other questions "
            "(cross-fitting); a *miss* is a wrong answer that is not flagged, a *false alarm* a correct answer that is.", ""]
    if not any(r["evidence"] for r in results):
        head += ["> **This report contains no findings.** None of the runs qualifies as evidence, see each section.", ""]
    method = ["## Method and limitations", "",
              f"- Intervals are {100 * s['confidence_level']:.0f} % percentile intervals from {s['bootstrap_samples']} bootstrap resamples of whole clusters "
              "(CoQA stories, TriviaQA questions). Differences are paired: both sides use the same resamples.",
              "- Only the group gaps are corrected for multiple comparisons. All other results are exploratory. An interval that includes the null value "
              "means that nothing was detected; it is not evidence of equivalence.",
              "- An AUROC at equal count (or length) uses only pairs of a wrong and a correct answer that share the value, so each value weighs in proportion to its number of such pairs.",
              f"- Groups under {s['min_group_size']} questions, or with fewer than {s['min_class_size']} correct or wrong answers, get no metrics.",
              "- All comparisons are observational. Answer length, question type and domain are correlated with each other and with difficulty, "
              "so a gap between groups does not show that the grouping variable causes it.",
              "- Correctness labels are automatic. A similarity threshold is harder to pass for long answers, so length can act through the label "
              "instead of through EigenScore; the within-class correlations and the equal-length AUROC address this only partly.",
              "- Question categories are surface rules (`analysis/questions.py`), and context dependence is a proxy. Neither dataset labels ambiguity.",
              f"- Meanings come from `{cfg['semantic']['model']}`, which sees the question but not the CoQA passage and can be wrong on short answers. "
              "Check `tables/semantic_audit.csv` by hand before relying on them.",
              "- EigenScore and the hidden-state distances come from the same covariance matrix, and the embedding is the state at the last token. "
              "Answers that share words or their last token are therefore close by construction; only the comparison at similar wording speaks about meaning.",
              "- The analysis covers one model, one layer, K samples and one temperature per run; it says nothing about other settings.", ""]
    return "\n".join(head + [run_section(r, cfg) for r in results] + method)
