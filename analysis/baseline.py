"""Does EigenScore beat simply counting the different sampled answers?

    python -m analysis.baseline <run without clipping> --fc <run with clipping>
    python -m analysis.baseline <run>                          # no feature clipping run available
    python -m analysis.baseline <debug run> --allow-debug      # check the workflow, not evidence

The baseline is the number of different answers among the K samples of a question. Two samples are the
same answer if their texts are equal after, in this order: lower-casing, deleting ASCII punctuation,
deleting the words a/an/the, and collapsing white space. Paraphrases ("NYC", "New York") stay different and an
empty answer counts as an answer. exact_count is a robustness check without normalisation: two samples
are the same only if their token ids are equal (stop token excluded).

Feature clipping changes the sampled answers, so EigenScore + FC is also compared with the count over
its own samples. Otherwise more varied samples could pass for a better score.

Results go to notebooks/outputs/baseline_comparison/<timestamp>/. Run folders are only read.
"""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.io_utils import git_state, load_embeddings, write_json
from scripts.paths import OUTPUTS

from . import load
from .report import _ci, markdown_table
from .run import load_settings
from .stats import ClusterBootstrap, risk_auroc

METHODS = {"eigenscore": "EigenScore", "count": "Distinct answers", "exact_count": "Distinct answers (exact tokens)",
           "eigenscore_fc": "EigenScore + FC", "count_fc": "Distinct answers (FC samples)"}
COMPARISONS = [  # the first is the research question, the others are secondary
    ("eigenscore", "count"), ("eigenscore", "exact_count"), ("eigenscore_fc", "eigenscore"),
    ("eigenscore_fc", "count"), ("eigenscore_fc", "count_fc")]
LABELS = {"correct_sentsim": "sentence similarity", "correct_rouge": "ROUGE-L"}


def distinct_answers(texts: list[str]) -> int:
    return len({load.normalize_text(t) for t in texts})


def load_scores(run_dir: Path, clipping: bool, floor_factor: float) -> tuple[dict, pd.DataFrame, list[str]]:
    run = load.load_run_dir(run_dir)
    notes = load.validate(run)
    if bool(run["cfg"].get("feature_clipping", {}).get("enabled")) != clipping:
        raise load.RunIntegrityError(f"{run_dir} was expected to have feature clipping {'on' if clipping else 'off'}")
    df, more = load.question_table(run, floor_factor)
    texts = {r["index"]: [s["text"] for s in r["samples"]] for r in run["records"]}
    df["count"] = [distinct_answers(texts[i]) for i in df["index"]]
    return run, df.rename(columns={"n_distinct": "exact_count"}), notes + more + [check_samples(run)]


def check_samples(run: dict) -> str:
    """EigenScore reads the embeddings, the count reads the texts: make sure both describe the same samples.

    Equal token ids must have equal hidden states. A tolerance of 2 % allows for rounding between the rows of
    a GPU batch; hidden states of another question differ by far more.
    """
    checked = mismatched = 0
    for record in run["records"]:
        z = load_embeddings(run["dir"], record["index"]).astype(float)
        first, worst = {}, None
        for i, sample in enumerate(record["samples"]):
            j = first.setdefault(tuple(sample["token_ids"]), i)
            if j != i:
                worst = max(worst or 0.0, np.abs(z[i] - z[j]).max() / np.abs(z[j]).max())
        checked += worst is not None
        mismatched += worst is not None and worst > 0.02
    if mismatched > 0.05 * checked:
        raise load.RunIntegrityError(f"In {mismatched} of {checked} questions equal sampled answers have different embeddings: "
                                     "texts and embeddings do not belong together")
    return f"Texts and hidden states describe the same samples: consistent in {checked - mismatched} of {checked} questions with repeated answers."


def check_pairing(run: dict, run_fc: dict) -> list[str]:
    """Both runs must have the same questions, seeds and greedy answers; only clipped samples may differ."""
    records, clipped = ({str(r["id"]): r for r in x["records"]} for x in (run, run_fc))
    shared = [i for i in records if i in clipped]
    for field in ("question", "answers", "seed"):
        different = sum(records[i][field] != clipped[i][field] for i in shared)
        if different:
            raise load.RunIntegrityError(f"{different} questions have a different '{field}' in the two runs, so they cannot be paired")
    if any(records[i]["reference"]["token_ids"] != clipped[i]["reference"]["token_ids"] for i in shared):
        raise load.RunIntegrityError("Greedy answers differ between the two runs, so they cannot be paired")
    samples = lambda r: [s["token_ids"] for s in r["samples"]]
    unclipped = [i for i in shared if not clipped[i]["clipping_active"]]
    same = sum(samples(records[i]) == samples(clipped[i]) for i in unclipped)
    changed = sum(samples(records[i]) != samples(clipped[i]) for i in shared if clipped[i]["clipping_active"])
    notes = [f"Same question, reference answers, seed and greedy answer in both runs: {len(shared)} of {max(len(records), len(clipped))} questions.",
             f"Before clipping starts the samples must be identical: true for {same} of {len(unclipped)} questions.",
             f"Clipping was active for {len(shared) - len(unclipped)} questions and changed the samples of {changed}."]
    if same < len(unclipped):
        notes.append("**Warning:** some samples differ without clipping, so the FC difference also contains sampling noise "
                     "(for example two different GPUs).")
    return notes


def join_clipping(base: tuple, clipped: tuple) -> tuple[pd.DataFrame, list[str]]:
    """Add the FC scores to the questions of the base run; refuse pairs that are not comparable."""
    (run, df, _), (run_fc, df_fc, _) = base, clipped
    for section in ("model", "dataset", "generation", "eigenscore", "seed"):
        if run["cfg"].get(section) != run_fc["cfg"].get(section):
            raise load.RunIntegrityError(f"The two runs differ in their '{section}' settings")
    checks = check_pairing(run, run_fc)
    both = df.merge(df_fc[["id", "reference", *LABELS, "eigenscore", "count"]], on="id", suffixes=("", "_fc"), validate="one_to_one")
    if not all((both[c] == both[f"{c}_fc"]).all() for c in ("reference", *LABELS)):
        raise load.RunIntegrityError("Greedy answers or correctness labels differ between the two runs, so they cannot be paired")
    checks.append(f"Correctness labels are identical for all {len(both)} paired questions.")
    dropped = max(len(df), len(df_fc)) - len(both)
    return both, checks + ([f"{dropped} questions without a valid score in both runs were excluded."] if dropped else [])


def verdict(low: float, high: float) -> str:
    """Only an interval that excludes 0 supports a direction. A point estimate never does."""
    if not (np.isfinite(low) and np.isfinite(high)):
        return "insufficient data"
    return "higher" if low > 0 else "lower" if high < 0 else "inconclusive"


def compare(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """AUROCs and paired AUROC differences; every number uses the same questions and the same resamples."""
    s, methods, gaps = cfg["statistics"], [], []
    boot = ClusterBootstrap(df["cluster"], s["bootstrap_samples"], s["confidence_level"], cfg["seed"])
    available = [m for m in METHODS if m in df]
    for label in LABELS:
        wrong = ~df[label].to_numpy(bool)
        sizes = {"label": label, "n": len(df), "n_wrong": int(wrong.sum()), "n_correct": int((~wrong).sum())}
        enough = len(df) >= s["min_group_size"] and min(sizes["n_wrong"], sizes["n_correct"]) >= s["min_class_size"]
        value, replicates = {}, {}
        for m in available:
            risk = df[m].to_numpy(float)
            value[m] = risk_auroc(wrong, risk) if enough else np.nan
            replicates[m] = boot.replicate(risk_auroc, wrong, risk) if enough else np.full(s["bootstrap_samples"], np.nan)
            low, high = boot.interval(replicates[m])
            methods.append({"method": m, **sizes, "auroc": value[m], "ci_low": low, "ci_high": high})
        for a, b in COMPARISONS:
            if a in available and b in available:
                low, high = boot.interval(replicates[a] - replicates[b])
                gaps.append({"method": a, "minus": b, **sizes, "difference": value[a] - value[b], "ci_low": low, "ci_high": high,
                             "verdict": verdict(low, high)})
    return pd.DataFrame(methods), pd.DataFrame(gaps)


def draw(methods: pd.DataFrame, gaps: pd.DataFrame, label: str, evidence: bool, directory: Path) -> None:
    from .plots import CORRECT, INK, MUTED, STYLE, _save, plt

    m, g = methods[methods["label"] == label], gaps[gaps["label"] == label]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.42 * max(len(m), len(g)) + 1.5), layout="constrained")
        panels = [(axes[0], m, "auroc", [METHODS[x] for x in m["method"]], 50, "AUROC, 95 % CI (dashed: chance)"),
                  (axes[1], g, "difference", [f"{METHODS[a]}\nminus {METHODS[b]}" for a, b in zip(g["method"], g["minus"])], 0,
                   "AUROC difference in points, paired 95 % CI (dashed: no difference)")]
        for ax, table, column, names, reference, xlabel in panels:
            for y, (_, row) in enumerate(table.iterrows()):
                if np.isfinite(row["ci_low"]):
                    solid = row.get("verdict") != "inconclusive"  # hollow marker: the interval includes 0
                    ax.plot([100 * row["ci_low"], 100 * row["ci_high"]], [y, y], color=CORRECT, linewidth=2)
                    ax.plot(100 * row[column], y, "o", markersize=8, color=CORRECT, markerfacecolor=CORRECT if solid else "white", markeredgewidth=1.8)
                else:
                    ax.text(reference, y, " insufficient data", va="center", color=MUTED)
            ax.axvline(reference, color=MUTED, linewidth=1.3, dashes=(4, 3), zorder=0)
            ax.set_yticks(range(len(table)), names)
            ax.set_ylim(len(table) - 0.5, -0.5)
            ax.set_xlabel(xlabel)
            ax.tick_params(length=0)
            ax.grid(axis="x")
        axes[1].set_title("Hollow = inconclusive", color=MUTED, fontsize=9)
        n = m.iloc[0]
        title = f"n = {n['n']} questions: {n['n_wrong']} wrong, {n['n_correct']} correct ({LABELS[label]})"
        fig.suptitle(title if evidence else "DEBUG RUN, NOT EVIDENCE. " + title, x=0.01, ha="left", color=INK, fontsize=11)
        _save(fig, directory, "comparison")


def answer(gaps: pd.DataFrame, label: str) -> str:
    row = gaps[(gaps["label"] == label) & (gaps["method"] == "eigenscore") & (gaps["minus"] == "count")].iloc[0]
    size = f"{_ci(row, 'difference', 'ci_low', 'ci_high', 100, 1)} AUROC points"
    return {"higher": f"**Yes, on this run.** EigenScore separates wrong from correct answers better than the count ({size}).",
            "lower": f"**No.** EigenScore separates worse than the count ({size}).",
            "inconclusive": f"**Inconclusive.** The interval of the difference includes 0 ({size}). This does not show that the two are equal: "
                            "any difference inside the interval remains possible.",
            "insufficient data": "**Cannot be answered:** too few questions, or too few correct or wrong answers."}[row["verdict"]]


def build_report(methods, gaps, cfg, info: dict) -> str:
    primary, s = cfg["labels"]["primary"], cfg["statistics"]
    lines = ["# EigenScore against counting distinct answers", "",
             f"{info['model']} on {info['dataset']}, K = {info['k']} samples, {info['clusters']} independent clusters.", ""]
    if info["evidence"]:
        lines += [f"**Does EigenScore improve on the count?** {answer(gaps, primary)}", ""]
    else:
        lines += [f"> **Not evidence** ({info['reason']}). The research question is not answered; the numbers only show that the workflow runs.", ""]
    lines += ["Data checks:", ""] + [f"- {note}" for note in info["notes"]] + ["", "![Comparison](comparison.png)", "",
              markdown_table(["Correctness label", "Method", "AUROC [95 % CI]", "n", "wrong (positive)", "correct (negative)"],
                             [[LABELS[r["label"]], METHODS[r["method"]], _ci(r, "auroc", "ci_low", "ci_high", 100, 1), r["n"], r["n_wrong"], r["n_correct"]]
                              for _, r in methods.iterrows()]), "",
              markdown_table(["Correctness label", "Comparison", "Difference [paired 95 % CI]", "First method is"],
                             [[LABELS[r["label"]], f"{METHODS[r['method']]} minus {METHODS[r['minus']]}", _ci(r, "difference", "ci_low", "ci_high", 100, 1),
                               r["verdict"] if info["evidence"] else "not evidence"] for _, r in gaps.iterrows()]), ""]
    if not info["clipping"]:
        lines += ["EigenScore with feature clipping is missing: no run with clipping was given.", ""]
    lines += ["## Method and limitations", "",
              f"- The main comparison is EigenScore minus distinct answers with the {LABELS[primary]} label; it was chosen before the count was computed on LLaMA-2. "
              "The others are secondary and exploratory, and their intervals are not corrected for multiple comparisons.",
              f"- Intervals: {s['bootstrap_samples']} bootstrap resamples (seed {cfg['seed']}) of whole clusters, since CoQA questions about one story are not independent. "
              "Differences are paired: both methods are scored on the same resampled questions.",
              "- \"Inconclusive\" means that the interval includes 0: no improvement was detected. It is not evidence of equivalence; no equivalence margin was set in advance.",
              "- Distinct answers: lower-cased, without punctuation and a/an/the, white space collapsed. Paraphrases count as different answers.",
              "- The count has at most K values, so it has many ties; a tie counts one half in the AUROC.",
              "- Correctness labels are automatic, and the result holds for one model, dataset, layer, K and temperature.",
              "- Clipping starts only once its memory bank is full, so the first questions of an FC run are not clipped.", ""]
    return "\n".join(lines)


def analyse(run_dir: Path, fc_dir: Path | None, cfg: dict, output_root: Path | None = None, allow_debug: bool = False) -> Path:
    factor = cfg["eigenvalues"]["floor_factor"]
    base = load_scores(run_dir, False, factor)
    run, df, notes = base
    evidence, reason = load.is_evidence(run, cfg["evidence"])
    if not evidence and not allow_debug:
        raise SystemExit(f"{run_dir} cannot support findings: {reason}. Use --allow-debug to check the workflow on it anyway.")
    if fc_dir is not None:
        clipped = load_scores(fc_dir, True, factor)
        df, more = join_clipping(base, clipped)
        notes = notes + [f"FC run: {n}" for n in clipped[2]] + more
    methods, gaps = compare(df, cfg)
    info = {"model": run["info"]["model"], "dataset": run["info"]["dataset"], "k": run["cfg"]["generation"]["num_generations"],
            "clusters": int(df["cluster"].nunique()), "evidence": evidence, "reason": reason, "notes": notes, "clipping": fc_dir is not None}

    out = (output_root or OUTPUTS / "baseline_comparison") / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    methods.to_csv(out / "auroc.csv", index=False)
    gaps.to_csv(out / "differences.csv", index=False)
    df[["id", "cluster", *LABELS, *[m for m in METHODS if m in df]]].to_csv(out / "questions.csv", index=False)
    draw(methods, gaps, cfg["labels"]["primary"], evidence, out)
    write_json({**info, "run": str(run_dir), "fc_run": str(fc_dir) if fc_dir else None, "statistics": cfg["statistics"], "seed": cfg["seed"],
                "analysis_code": git_state()}, out / "info.json")
    (out / "report.md").write_text(build_report(methods, gaps, cfg, info), encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="run folder without feature clipping")
    parser.add_argument("--fc", type=Path, help="run folder of the same questions with feature clipping")
    parser.add_argument("--allow-debug", action="store_true", help="accept runs that are too small or use a debug model")
    args = parser.parse_args()
    print(f"Report: {analyse(args.run_dir, args.fc, load_settings(), allow_debug=args.allow_debug) / 'report.md'}")


if __name__ == "__main__":
    main()
