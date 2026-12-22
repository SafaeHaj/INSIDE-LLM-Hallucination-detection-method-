"""Failure analysis of finished runs. Reads run folders, never writes to them.

    python -m analysis.run notebooks/outputs/coqa_llama2_main/<timestamp>
    python -m analysis.run <coqa run> <triviaqa run>          # one report, one section per run
    python -m analysis.run <run> --no-semantic                # skip the NLI model
    python -m analysis.run <debug run> --allow-debug          # check the workflow on a non-evidence run

Results go to notebooks/outputs/failure_analysis/<timestamp>/: report.md, and per run the tables
(CSV), figures (PNG, PDF) and findings.json.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scripts.io_utils import git_state, load_embeddings, write_json
from scripts.paths import CONFIGS, OUTPUTS

from . import failure, load, report, semantic
from .questions import add_question_categories
from .stats import ClusterBootstrap, bootstrap_p, holm


def load_settings(path: Path = CONFIGS / "analysis.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


PAIR_TESTS = [  # name, value that should be larger for different meanings, what is held fixed within a question
    ("hidden-state distance", "distance", ()),
    ("word distance (baseline)", "word_distance", ()),
    ("hidden-state distance, same last-token status", "distance", ("same_last_token",)),
    ("hidden-state distance, similar wording", "distance", ("wording",)),
]


def pair_tests(pairs: pd.DataFrame, clusters: pd.Series, cfg: dict) -> pd.DataFrame:
    """Within a question, is a pair with different meanings further apart than an equivalent pair?

    Only the last test speaks about meaning: it compares pairs whose wording differs about equally.
    clusters maps a question index to the cluster that is resampled.
    """
    s, rows = cfg["statistics"], []
    for name, value, within in PAIR_TESTS:
        table = semantic.pair_concordance(pairs, value, within)
        table = table[table["comparisons"] > 0]
        row = {"quantity": f"P(different meanings are further apart): {name}", "null": 0.5, "n": len(pairs),
               "informative_questions": len(table), "value": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan}
        if len(table) >= s["min_informative_questions"]:
            row["value"] = table["concordant"].sum() / table["comparisons"].sum()
            boot = ClusterBootstrap(clusters.loc[table["index"]], s["bootstrap_samples"], s["confidence_level"], cfg["seed"])
            with np.errstate(invalid="ignore", divide="ignore"):
                replicates = (boot.weights @ table["concordant"].to_numpy()) / (boot.weights @ table["comparisons"].to_numpy())
            row["ci_low"], row["ci_high"] = boot.interval(replicates)
            row["p"] = bootstrap_p(row["value"] - 0.5, replicates - 0.5)
        rows.append(row)
    return pd.DataFrame(rows)


def _add_semantics(df: pd.DataFrame, clusters: list[dict], run_dir: Path, alpha: float) -> pd.DataFrame:
    by_index = {row["index"]: {**semantic.semantic_measures(row["clusters"]),
                               **semantic.eigenscore_parts(load_embeddings(run_dir, row["index"]), row["clusters"], alpha)}
                for row in clusters}
    return pd.concat([df, pd.DataFrame([by_index[i] for i in df["index"]])], axis=1)


def compare_rules(strict: dict, lenient: dict, cfg: dict) -> pd.DataFrame:
    """The numbers behind every semantic conclusion, under both definitions of "same meaning"."""
    primary, rows = cfg["labels"]["primary"], []

    def find(table, value, low, high, null, **match):
        for key, wanted in match.items():
            table = table[table[key] == wanted] if key in table else table.iloc[:0]
        if not len(table):
            return {"value": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n": 0, "direction": np.nan}
        r = table.iloc[0]
        lo, hi = r.get(low, np.nan), r.get(high, np.nan)
        informative = r.get("informative_questions", np.nan)
        return {"value": r[value], "ci_low": lo, "ci_high": hi, "n": int(informative if np.isfinite(informative) else r["n"]),
                "direction": np.nan if null is None or not np.isfinite(lo) else int(lo > null) - int(hi < null)}

    wanted = [("share of EigenScore's rise due to wording", "counting", ("value", "ci_low", "ci_high", None),
               {"quantity": "mean share of EigenScore's rise due to wording, not meaning"}),
              ("AUROC gap: EigenScore minus paraphrases merged", "methods", ("eigenscore_minus_score", "gap_ci_low", "gap_ci_high", 0.0),
               {"label": primary, "score": "eigenscore_merged"}),
              ("AUROC gap: EigenScore minus count of meanings", "methods", ("eigenscore_minus_score", "gap_ci_low", "gap_ci_high", 0.0),
               {"label": primary, "score": "n_clusters"}),
              ("hidden states separate meanings at similar wording", "answer_pairs", ("value", "ci_low", "ci_high", 0.5),
               {"quantity": "P(different meanings are further apart): hidden-state distance, similar wording"}),
              ("false-alarm rate: one meaning, several wordings", "variation", ("flagged_rate", "flagged_ci_low", "flagged_ci_high", None),
               {"variation": "one meaning, several wordings", "answer": "correct"})]
    for name, table, columns, match in wanted:
        a, b = (find(t[table], *columns, **match) for t in (strict, lenient))
        rows.append({"quantity": name, **{f"strict_{k}": v for k, v in a.items()}, **{f"lenient_{k}": v for k, v in b.items()},
                     "same_conclusion": a["direction"] == b["direction"] if np.isfinite([a["direction"], b["direction"]]).all() else None})
    return pd.DataFrame(rows)


def analyse_run(run_dir: Path, cfg: dict, out: Path, use_semantic: bool = True, allow_debug: bool = False, nli=None) -> dict:
    run = load.load_run_dir(run_dir)
    notes = load.validate(run)
    evidence, reason = load.is_evidence(run, cfg["evidence"])
    if not evidence and not allow_debug:
        raise SystemExit(f"{run_dir} cannot support findings: {reason}. Use --allow-debug to check the workflow on it anyway.")

    df, more = load.question_table(run, cfg["eigenvalues"]["floor_factor"])
    notes += more
    df, more = load.add_dataset_metadata(df, run["cfg"])
    notes += more
    records = {r["index"]: r for r in run["records"]}
    df = add_question_categories(df, [records[i]["answers"][0] for i in df["index"]])

    tables, s = {}, cfg["statistics"]
    (out / "tables").mkdir(parents=True)
    if use_semantic:
        c = cfg["semantic"]
        if nli is not None:
            nli_rows = semantic.cluster_run(run["records"], nli)
        else:
            cache = out.parent.parent / "nli_cache" / f"{load.generations_hash(run_dir)}_{c['model'].replace('/', '--')}_{c['revision'][:8]}_labels.jsonl"
            nli_rows = semantic.cached_clusters(run["records"], c, cache)
        alpha = run["cfg"]["eigenscore"]["alpha"]
        clusters = semantic.with_clusters(nli_rows, "strict")
        lenient = semantic.with_clusters(nli_rows, "lenient")
        lenient_df = _add_semantics(df, lenient, run_dir, alpha)
        df = _add_semantics(df, clusters, run_dir, alpha)
        pairs = semantic.answer_pairs(run, clusters)
        tables["answer_pairs"] = pair_tests(pairs[pairs["index"].isin(df["index"])], df.set_index("index")["cluster"], cfg)
        tables["semantic_audit"] = semantic.audit_sample(run["records"], clusters, c["audit_pairs"], cfg["seed"])
        tables["disagreements"] = failure.diversity_disagreements(df, c["high_diversity_clusters"])

    df = failure.prepare(df, cfg)
    boot = ClusterBootstrap(df["cluster"], s["bootstrap_samples"], s["confidence_level"], cfg["seed"])
    tables["methods"] = failure.method_comparison(df, boot, cfg)
    groups = pd.concat([failure.group_comparison(df, c, boot, cfg) for c in failure.GROUPINGS if c in df], ignore_index=True)
    groups["p_holm"] = np.nan
    if "p" in groups:
        primary = groups["label"] == cfg["labels"]["primary"]
        groups.loc[primary, "p_holm"] = holm(groups.loc[primary, "p"])
    tables["groups"] = groups
    tables["length_associations"] = failure.length_associations(df, boot, cfg)
    tables["distributions"] = failure.score_distributions(df, cfg)
    tables["counting"] = failure.counting_test(df, boot, cfg)
    if use_semantic:
        tables["variation"] = failure.variation_types(df, boot, cfg)
        lenient_df = failure.prepare(lenient_df, cfg)
        lenient_pairs = semantic.answer_pairs(run, lenient)
        lenient_tables = {"variation": failure.variation_types(lenient_df, boot, cfg), "methods": failure.method_comparison(lenient_df, boot, cfg),
                          "counting": failure.counting_test(lenient_df, boot, cfg),
                          "answer_pairs": pair_tests(lenient_pairs[lenient_pairs["index"].isin(df["index"])], df.set_index("index")["cluster"], cfg)}
        tables["semantic_rules"] = compare_rules(tables, lenient_tables, cfg)
        pairs.to_csv(out / "tables" / "answer_pairs_raw.csv", index=False)
    tables["error_profile"] = failure.error_profile(df)
    tables["examples"] = failure.examples(df, records, cfg["report"]["examples_per_type"])

    from .plots import draw_all  # matplotlib is only needed here

    df.to_csv(out / "tables" / "questions.csv", index=False)
    for name, table in tables.items():
        table.to_csv(out / "tables" / f"{name}.csv", index=False)
    if use_semantic:
        semantic.dump_clusters(clusters, out / "tables" / "semantic_clusters.jsonl")
    result = {"name": out.name, "dir": Path(run_dir), "cfg": run["cfg"], "info": run["info"], "evidence": evidence,
              "evidence_reason": reason, "notes": notes, "questions": df, "tables": tables,
              "figures": draw_all(df, tables, cfg, out.name, out / "figures")}
    findings = {"run": str(run_dir), "generations_sha256": load.generations_hash(run_dir), "evidence": evidence, "evidence_reason": reason,
                "notes": notes, "analysis_config": cfg, "analysis_code": git_state(),
                **{name: json.loads(tables[name].to_json(orient="records"))
                   for name in ("methods", "groups", "length_associations", "distributions", "counting", "error_profile", "answer_pairs", "variation", "semantic_rules") if name in tables}}
    write_json(findings, out / "findings.json")
    return result


def analyse(run_dirs: list[Path], cfg: dict, output_root: Path | None = None, **options) -> Path:
    names = [load.load_run_dir(d)["cfg"]["run"]["name"] for d in run_dirs]
    if len(set(names)) < len(names):
        raise ValueError(f"Each run may appear once per report, got {names}")
    root = (output_root or OUTPUTS / "failure_analysis") / datetime.now().strftime("%Y%m%d-%H%M%S")
    results = [analyse_run(d, cfg, root / name, **options) for d, name in zip(run_dirs, names)]
    (root / "report.md").write_text(report.build(results, cfg), encoding="utf-8")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+", type=Path, help="run folders, notebooks/outputs/<run name>/<timestamp>")
    parser.add_argument("--no-semantic", action="store_true", help="skip the NLI clustering (analysis C)")
    parser.add_argument("--allow-debug", action="store_true", help="accept runs that are too small or use a debug model")
    args = parser.parse_args()
    root = analyse(args.run_dirs, load_settings(), use_semantic=not args.no_semantic, allow_debug=args.allow_debug)
    print(f"Report: {root / 'report.md'}")


if __name__ == "__main__":
    main()
