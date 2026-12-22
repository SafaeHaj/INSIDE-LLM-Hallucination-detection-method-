"""Summarise the LLaMA-2-7B runs against the paper; reads notebooks/outputs/ only.

    python -I cloud/analyze_runs.py [<repository root>] [--json <file>] [--claim-run <run folder>]

--claim-run applies the plan of run 05 to another folder than the newest merged run, e.g. one shard.

- 01-03: AUROC tables side by side with INSIDE: Table 6 (LLaMA-2-7B) for CoQA, Table 1 (LLaMA-7B, the
  paper has no LLaMA-2 row) for TriviaQA, Table 2 (LLaMA-7B) for feature clipping, and the no-clipping
  half of run 03 against run 01 (same protocol, same seeds).
- The brief's success criterion: EigenScore's AUROC on CoQA exceeds the best baseline's by more than
  the bootstrap confidence interval. Reported two ways: the paired bootstrap of the AUROC difference
  (the same resampled questions for both methods) has a 95 % interval above 0, and, stricter, the
  two methods' own 95 % intervals from metrics.csv do not overlap.
- 05, the claim on 4,000 CoQA questions (half of the dev set), tested as planned before the run
  (README, Remarks): the paired bootstrap over questions with 10,000 resamples decides. Reported next
  to it, without changing the verdict: the stricter readings, a bootstrap over stories (questions on
  the same story are not independent), ROUGE-L labels, the questions that run 01 did not see, and
  whether the first 500 questions, the questions of run 01, reproduce it.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.dont_write_bytecode = True
args = sys.argv[1:]
JSON_OUT = CLAIM_DIR = None
if "--json" in args:
    i = args.index("--json")
    JSON_OUT = Path(args[i + 1])
    del args[i:i + 2]
if "--claim-run" in args:
    i = args.index("--claim-run")
    CLAIM_DIR = Path(args[i + 1]).resolve()
    del args[i:i + 2]
REPO = Path(args[0]).resolve() if args else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.compare import METHOD_NAMES, load_table, side_by_side  # noqa: E402
from scripts.evaluation import oriented  # noqa: E402

OUT = REPO / "notebooks" / "outputs"
N_BOOT, SEED = 1000, 42
CLAIM_RUN, CLAIM_QUESTIONS, CLAIM_BOOT = "coqa_llama2_claim", 4000, 10000
CLAIM_BASELINES = ["perplexity", "ln_entropy", "lexical_similarity"]
SIDE_COLUMNS = ["method", "auc_s_paper", "auc_s_ours", "auc_s_ci_low", "auc_s_ci_high", "auc_r_paper",
                "auc_r_ours", "pcc_paper", "pcc_ours", "pcc", "pcc_s"]
pd.set_option("display.width", 200)


def rel(path):
    return path.relative_to(REPO).as_posix()


def runs(name):
    """(run_dir, run_info) of a run name, oldest first."""
    found = []
    for d in sorted((OUT / name).glob("*/")):
        if (d / "run_info.json").exists() and (d / "metrics.csv").exists():
            found.append((d, json.loads((d / "run_info.json").read_text())))
    return found


def full_run(name, n=500):
    candidates = [d for d, info in runs(name) if info["n_questions"] == n]
    return candidates[-1] if candidates else None


def paired_bootstrap(y, a, b, n=N_BOOT, groups=None):
    """AUROC(a) - AUROC(b) in points, with a 95 % interval. Each resample draws questions, or with
    groups (the CoQA story of each question) whole groups, and is the same for both methods."""
    rng = np.random.default_rng(SEED)
    members = None
    if groups is not None:
        codes, _ = pd.factorize(pd.Series(groups))
        members = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
    diffs = []
    for _ in range(n):
        if members is None:
            idx = rng.integers(0, len(y), len(y))
        else:
            idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        if y[idx].min() != y[idx].max():
            diffs.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return 100 * (roc_auc_score(y, a) - roc_auc_score(y, b)), 100 * lo, 100 * hi


def print_side_by_side(title, run_dir, ours, table, model, dataset):
    sbs = side_by_side(ours, table, model, dataset)
    print(f"\n## {title}\nrun: {rel(run_dir)}")
    print(sbs[[c for c in SIDE_COLUMNS if c in sbs.columns]].round(1).to_string(index=False))
    print(f"accuracy (sentence similarity > 0.9): {ours['accuracy_sentsim'].iloc[0]:.3f}, "
          f"(ROUGE-L > 0.5): {ours['accuracy_rouge'].iloc[0]:.3f}, n = {int(ours['n'].iloc[0])}")


def runs_01_to_03(report):
    r01, r02 = full_run("coqa_llama2_main"), full_run("triviaqa_llama2_contrast")
    r03_off, r03_on = full_run("coqa_llama2_feature_clipping_fc_off"), full_run("coqa_llama2_feature_clipping_fc_on")

    for title, run_dir, table, model, dataset in [
        ("01 CoQA vs INSIDE Table 6 (LLaMA-2-7B)", r01, "inside_table6_more_llms.csv", "LLaMA-2-7B", "coqa"),
        ("02 TriviaQA vs INSIDE Table 1 (LLaMA-7B, no LLaMA-2 row in the paper)", r02, "inside_table1_main.csv", "LLaMA-7B", "triviaqa"),
    ]:
        if run_dir is None:
            print(f"\n## {title}: no full run")
            continue
        ours = pd.read_csv(run_dir / "metrics.csv")
        print_side_by_side(title, run_dir, ours, table, model, dataset)
        df = pd.read_csv(run_dir / "scores.csv")
        y = df["correct_sentsim"].astype(int).to_numpy()
        by_method = ours.set_index("method")
        baselines = [m for m in ours["method"] if m != "eigenscore"]
        best = by_method.loc[baselines, "auc_s"].idxmax()
        print("AUROC(EigenScore) - AUROC(baseline), sentence-similarity labels, paired bootstrap 95 % CI:")
        rows = []
        for m in baselines:
            point, lo, hi = paired_bootstrap(y, oriented(df["eigenscore"], "eigenscore"), oriented(df[m], m))
            rows.append({"baseline": METHOD_NAMES[m], "diff": point, "ci_low": lo, "ci_high": hi,
                         "best_baseline": m == best, "paired_ci_above_0": lo > 0,
                         "own_cis_disjoint": by_method.loc["eigenscore", "auc_s_ci_low"] > by_method.loc[m, "auc_s_ci_high"]})
        diff_table = pd.DataFrame(rows)
        print(diff_table.round(1).to_string(index=False))
        report[dataset] = {"run": rel(run_dir), "best_baseline": best,
                           "metrics": ours.round(2).to_dict("records"),
                           "eigenscore_minus_baselines": diff_table.round(2).to_dict("records")}

    if r03_off is not None and r03_on is not None:
        off, on = pd.read_csv(r03_off / "metrics.csv"), pd.read_csv(r03_on / "metrics.csv")
        df_off, df_on = pd.read_csv(r03_off / "scores.csv"), pd.read_csv(r03_on / "scores.csv")
        print(f"\n## 03 feature clipping\nruns: {rel(r03_off)} | {rel(r03_on)}")
        same_greedy = bool((df_off["reference"].fillna("") == df_on["reference"].fillna("")).all())
        active = int(df_on["clipping_active"].sum())
        info_on = json.loads((r03_on / "run_info.json").read_text())
        clipped = info_on.get("clipped_feature_fraction")
        print("greedy answers identical with and without clipping:", same_greedy)
        print("questions with clipping active:", active, "of", len(df_on), "| fraction of LM-head features clipped:", clipped)
        paper_fc = load_table("inside_table2_feature_clipping.csv")
        y = df_off["correct_sentsim"].astype(int).to_numpy()
        rows = []
        for m in off["method"]:
            point, lo, hi = paired_bootstrap(y, oriented(df_on[m], m), oriented(df_off[m], m))
            name = METHOD_NAMES[m]
            # Table 2 names EigenScore with clipping (INSIDE's default) "EigenScore", without "EigenScore (w/o FC)"
            name_off, name_on = (name + " (w/o FC)", name) if m == "eigenscore" else (name, name + " + FC")
            rows_coqa = paper_fc[(paper_fc["model"] == "LLaMA-7B") & (paper_fc["dataset"] == "CoQA")]
            paper_off = rows_coqa[rows_coqa["method"] == name_off]["auc_s"]
            paper_on = rows_coqa[rows_coqa["method"] == name_on]["auc_s"]
            rows.append({"method": name, "auc_s_no_fc": off.set_index("method").loc[m, "auc_s"],
                         "auc_s_fc": on.set_index("method").loc[m, "auc_s"], "delta": point, "ci_low": lo, "ci_high": hi,
                         "paper_no_fc (LLaMA-7B)": paper_off.iloc[0] if len(paper_off) else np.nan,
                         "paper_fc (LLaMA-7B)": paper_on.iloc[0] if len(paper_on) else np.nan})
        fc = pd.DataFrame(rows)
        print(fc.round(1).to_string(index=False))
        report["feature_clipping"] = {"runs": [rel(r03_off), rel(r03_on)],
                                      "greedy_identical": same_greedy, "questions_clipped": active,
                                      "clipped_feature_fraction": clipped, "auc_s": fc.round(2).to_dict("records")}
        if r01 is not None:
            s01 = pd.read_csv(r01 / "scores.csv")
            same = bool((s01["id"].values == df_off["id"].values).all()
                        and (s01["reference"].fillna("").values == df_off["reference"].fillna("").values).all())
            max_diff = {m: float(np.nanmax(np.abs(s01[m].values - df_off[m].values))) for m in off["method"]}
            print("run 03 without clipping vs run 01: same questions and greedy answers:", same, "| max |score diff|:", max_diff)
            report["rerun_01_vs_03_off"] = {"same_questions_and_greedy": same, "max_abs_score_diff": max_diff}
    return r01


def claim(report, r01):
    """05: the brief's success criterion on 4,000 CoQA questions, as planned before the run."""
    found = [d for d, info in runs(CLAIM_RUN) if info["n_questions"] == CLAIM_QUESTIONS]
    if CLAIM_DIR is None and not found:
        print(f"\n## 05 the claim on {CLAIM_QUESTIONS} CoQA questions: no merged run yet")
        return
    run_dir = CLAIM_DIR or found[-1]
    ours = pd.read_csv(run_dir / "metrics.csv")
    by_method = ours.set_index("method")
    df = pd.read_csv(run_dir / "scores.csv")
    print_side_by_side(f"05 The claim on {len(df)} CoQA questions vs INSIDE Table 6 (LLaMA-2-7B)", run_dir, ours,
                       "inside_table6_more_llms.csv", "LLaMA-2-7B", "coqa")

    y_s = df["correct_sentsim"].astype(int).to_numpy()
    y_r = df["correct_rouge"].astype(int).to_numpy()
    conf = {m: oriented(df[m], m) for m in CLAIM_BASELINES + ["eigenscore"]}
    best = max(CLAIM_BASELINES, key=lambda m: by_method.loc[m, "auc_s"])
    rows = []
    for m in CLAIM_BASELINES:
        point, lo, hi = paired_bootstrap(y_s, conf["eigenscore"], conf[m], n=CLAIM_BOOT)
        rows.append({"baseline": METHOD_NAMES[m], "best_baseline": m == best, "diff": point, "ci_low": lo, "ci_high": hi,
                     "paired_ci_above_0": lo > 0,
                     "eigenscore_above_baseline_ci": by_method.loc["eigenscore", "auc_s"] > by_method.loc[m, "auc_s_ci_high"],
                     "own_cis_disjoint": by_method.loc["eigenscore", "auc_s_ci_low"] > by_method.loc[m, "auc_s_ci_high"]})
    table = pd.DataFrame(rows)
    primary = table[table["best_baseline"]].iloc[0]
    met = bool(primary["paired_ci_above_0"])
    print(f"AUCs(EigenScore) - AUCs(baseline), paired bootstrap over questions, {CLAIM_BOOT} resamples, 95 % CI:")
    print(table.round(2).to_string(index=False))
    print(f"\nPLANNED TEST: EigenScore - {METHOD_NAMES[best]} (best baseline) = {primary['diff']:+.2f} points, "
          f"95 % CI {primary['ci_low']:+.2f} to {primary['ci_high']:+.2f}, n = {len(df)}: "
          f"criterion {'MET' if met else 'NOT MET'}")

    stories = df["id"].astype(str).str.rsplit("_", n=1).str[0]
    s01 = pd.read_csv(r01 / "scores.csv") if r01 is not None else None
    # the run starts with the questions of run 01 unless it is a shard that starts later
    pilot = len(s01) if s01 is not None and list(df["id"].head(len(s01))) == list(s01["id"]) else 0
    checks = {
        f"stories resampled ({stories.nunique()} stories)": paired_bootstrap(
            y_s, conf["eigenscore"], conf[best], n=CLAIM_BOOT, groups=stories),
        "ROUGE-L labels (AUCr)": paired_bootstrap(y_r, conf["eigenscore"], conf[best], n=CLAIM_BOOT),
    }
    if pilot:
        checks[f"questions {pilot + 1}-{len(df)}, not in run 01"] = paired_bootstrap(
            y_s[pilot:], conf["eigenscore"][pilot:], conf[best][pilot:], n=CLAIM_BOOT)
        checks[f"questions 1-{pilot}, those of run 01"] = paired_bootstrap(
            y_s[:pilot], conf["eigenscore"][:pilot], conf[best][:pilot], n=CLAIM_BOOT)
    print(f"\nChecks, EigenScore - {METHOD_NAMES[best]} (they do not change the verdict):")
    for name, (point, lo, hi) in checks.items():
        print(f"  {name}: {point:+.2f} ({lo:+.2f} to {hi:+.2f})")

    reproduction = None
    if pilot:
        head = df.head(len(s01))
        same = bool((s01["id"].values == head["id"].values).all()
                    and (s01["reference"].fillna("").values == head["reference"].fillna("").values).all()
                    and (s01["correct_sentsim"].values == head["correct_sentsim"].values).all())
        max_diff = {m: float(np.nanmax(np.abs(s01[m].values - head[m].values))) for m in CLAIM_BASELINES + ["eigenscore"]}
        reproduction = {"run_01": rel(r01), "same_questions_greedy_and_labels": same, "max_abs_score_diff": max_diff}
        print(f"\nfirst {len(s01)} questions vs run 01: same questions, greedy answers and labels: {same}; "
              f"max |score diff|: {max_diff}")

    report["claim"] = {
        "run": rel(run_dir), "n_questions": len(df), "stories": int(stories.nunique()), "best_baseline": best,
        "bootstrap_resamples": CLAIM_BOOT, "criterion_met": met,
        "planned_test": {k: (bool(v) if isinstance(v, (bool, np.bool_)) else round(float(v), 3) if isinstance(v, float) else v)
                         for k, v in primary.items()},
        "eigenscore_minus_baselines": table.round(3).to_dict("records"),
        "checks": {k: {"diff": round(p, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)} for k, (p, lo, hi) in checks.items()},
        "metrics": ours.round(3).to_dict("records"),
        "reproduces_run_01": reproduction,
    }


def main():
    report = {}
    r01 = runs_01_to_03(report)
    claim(report, r01)
    if JSON_OUT:
        JSON_OUT.write_text(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
