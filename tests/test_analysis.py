"""Tests of the failure analysis. The run folders built here are artificial and exist only to check
the code against known answers; nothing in them is experimental evidence."""
import copy
import json

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import roc_auc_score

from analysis import failure, load, report, semantic, stats
from analysis import run as analysis_run
from analysis.questions import context_dependent, gold_type, question_form
from scripts import io_utils, scores
from scripts.evaluation import auroc, oriented

K, D = 6, 32


class FakeNLI:
    """Entailment by a lookup of synonyms, so that clustering has a known answer."""

    synonyms = {"nyc": "new york", "big apple": "new york"}

    def labels(self, pairs):
        meaning = lambda text: self.synonyms.get(text.split("? ")[-1].lower(), text.split("? ")[-1].lower())
        return ["entailment" if meaning(a) == meaning(b) else "neutral" for a, b in pairs]


@pytest.fixture
def cfg():
    cfg = analysis_run.load_settings()
    cfg["statistics"].update(bootstrap_samples=100, min_group_size=20, min_class_size=5)
    cfg["evidence"]["min_questions"] = 50
    return cfg


def write_run(path, n=80, model="llama2-7b", seed=0):
    """A complete run folder: wrong answers get more diverse samples."""
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True)
    run_cfg = {"run": {"name": path.name}, "model": {"key": model, "hidden_size": D, "precision": "fp16"},
               "dataset": {"key": "coqa", "n_questions": n}, "generation": {"num_generations": K},
               "eigenscore": {"alpha": 1e-3}, "seed": 42}
    (path / "config.yaml").write_text(yaml.safe_dump(run_cfg))
    (path / "run_info.json").write_text(json.dumps({"model": model, "dataset": "coqa", "split": "dev", "environment": {}}))
    words, rows = ["new york", "NYC", "Paris", "Big Apple", "Rome", "Oslo"], []
    for i in range(n):
        wrong = i % 2 == 0
        n_distinct = int(np.clip(rng.integers(2, 5) + 2 * wrong, 1, K))
        chosen = [j % n_distinct for j in range(K)]
        vectors = rng.normal(size=(n_distinct, D))
        z = np.stack([vectors[c] for c in chosen]).astype(np.float32)
        generation = lambda c, length: {"text": words[c], "token_ids": [10 + c] * length + [2], "token_logprobs": [-0.1] * (length + 1),
                                        "token_logsumexp": [1.0] * (length + 1), "stopped": True}
        length = 1 + i % 4
        io_utils.append_jsonl({"index": i, "id": f"story{i // 2}_{i % 2}", "seed": i, "question": "Where is it?" if i % 3 else "How many?",
                               "answers": ["new york"], "clipping_active": False, "reference": generation(4 * wrong, length),
                               "samples": [generation(c, length) for c in chosen]}, path / "generations.jsonl")
        io_utils.save_embeddings(path, i, z)
        rows.append({"id": f"story{i // 2}_{i % 2}", "reference": words[4 * wrong], "rouge_l": 0.0 if wrong else 1.0,
                     "sentence_similarity": 0.2 if wrong else 1.0, "correct_rouge": not wrong, "correct_sentsim": not wrong,
                     "perplexity": rng.random(), "lexical_similarity": rng.random(), "eigenscore": scores.eigenscore(z)})
    pd.DataFrame(rows).to_csv(path / "scores.csv", index=False)
    return path


@pytest.fixture
def no_metadata(monkeypatch):
    monkeypatch.setattr(load, "add_dataset_metadata", lambda df, cfg: (df, ["no metadata in tests"]))


# --- statistics

def test_risk_auroc_matches_sklearn_and_the_pipeline():
    rng = np.random.default_rng(0)
    wrong, risk = rng.random(200) < 0.4, rng.integers(0, 10, 200).astype(float)  # many ties
    assert stats.risk_auroc(wrong, risk) == pytest.approx(roc_auc_score(wrong, risk))
    assert stats.risk_auroc(wrong, risk) == pytest.approx(auroc(~wrong, oriented(risk, "eigenscore")))
    assert np.isnan(stats.risk_auroc([True, True], [1, 2]))


def test_stratified_auroc_removes_what_the_strata_explain():
    rng = np.random.default_rng(1)
    strata = rng.integers(0, 5, 4000)
    wrong = rng.random(4000) < 0.1 + 0.2 * strata
    risk = strata + 0.01 * rng.random(4000)  # only knows the stratum
    assert stats.risk_auroc(wrong, risk) > 0.75
    assert stats.stratified_auroc(wrong, risk, strata) == pytest.approx(0.5, abs=0.04)
    assert np.isnan(stats.stratified_auroc([True, False], [1.0, 2.0], [0, 1]))


def test_bootstrap_resamples_whole_clusters_and_is_reproducible():
    clusters = np.repeat(np.arange(30), 4)
    boot = stats.ClusterBootstrap(clusters, n=50, seed=1)
    assert all((boot.weights[:, clusters == c] == boot.weights[:, [np.argmax(clusters == c)]]).all() for c in range(30))
    np.testing.assert_array_equal(boot.weights, stats.ClusterBootstrap(clusters, n=50, seed=1).weights)
    # perfectly correlated copies must not narrow the interval, unlike a bootstrap over rows
    values = np.repeat(np.random.default_rng(0).normal(size=30), 4)
    clustered = np.subtract(*stats.ClusterBootstrap(clusters, 500).interval(stats.ClusterBootstrap(clusters, 500).replicate(np.mean, values)))
    naive = np.subtract(*stats.ClusterBootstrap(np.arange(120), 500).interval(stats.ClusterBootstrap(np.arange(120), 500).replicate(np.mean, values)))
    assert abs(clustered) > 1.5 * abs(naive)


def test_interval_is_undefined_when_many_resamples_are():
    boot = stats.ClusterBootstrap(np.arange(10), n=100)
    assert np.isnan(boot.interval(np.r_[np.full(10, np.nan), np.zeros(90)])).all()


def test_holm_ignores_untested_groups():
    np.testing.assert_allclose(stats.holm([0.01, np.nan, 0.04, 0.03]), [0.03, np.nan, 0.06, 0.06])


def test_gmean_threshold_and_cross_fitting():
    wrong, risk = np.array([0, 0, 0, 1, 1, 1], bool), np.array([1, 2, 3, 7, 8, 9.0])
    assert 3 < stats.gmean_threshold(wrong, risk) < 7
    rng = np.random.default_rng(0)
    wrong, clusters = rng.random(200) < 0.5, np.repeat(np.arange(100), 2)
    flags, thresholds = stats.cross_fitted_flags(wrong, rng.normal(size=200) + 3 * wrong, clusters)
    assert (flags == wrong).mean() > 0.85
    assert (thresholds[::2] == thresholds[1::2]).all()  # a cluster is never split over folds


def test_quantile_groups_keep_ties_together():
    groups = stats.quantile_groups(pd.Series([1] * 60 + [2] * 10 + [5] * 10 + [9] * 20), 4)
    assert groups[:60].nunique() == 1 and groups.notna().all()
    assert stats.quantile_groups(pd.Series([3, 3, 3]), 4).astype(str).unique().tolist() == ["3"]


# --- loading and validation

def test_valid_run_loads_and_counts_distinct_answers(tmp_path, cfg):
    run = load.load_run_dir(write_run(tmp_path / "r"))
    assert load.validate(run) == []
    df, _ = load.question_table(run, cfg["eigenvalues"]["floor_factor"])
    assert (df["n_distinct"] == df["n_above_floor"]).all()  # repeated embeddings only add floor eigenvalues
    assert df["greedy_tokens"].tolist()[:4] == [1, 2, 3, 4]  # the stop token is not counted
    assert df["cluster"].tolist()[:3] == ["story0", "story0", "story1"]


@pytest.mark.parametrize("damage, message", [
    (lambda d, s: (d / "embeddings" / "00003.npy").unlink(), "No embeddings"),
    (lambda d, s: s.drop(columns="eigenscore").to_csv(d / "scores.csv", index=False), "no column"),
    (lambda d, s: s.iloc[::-1].to_csv(d / "scores.csv", index=False), "same order"),
    (lambda d, s: s.assign(eigenscore=s["eigenscore"] + 1).to_csv(d / "scores.csv", index=False), "does not match"),
    (lambda d, s: (d / "scores.csv").unlink(), "--rescore"),
])
def test_damaged_runs_are_rejected(tmp_path, damage, message):
    run_dir = write_run(tmp_path / "r")
    damage(run_dir, pd.read_csv(run_dir / "scores.csv"))
    with pytest.raises(load.RunIntegrityError, match=message):
        load.validate(load.load_run_dir(run_dir))


def test_missing_labels_are_excluded_and_reported_and_none_is_text(tmp_path):
    run_dir = write_run(tmp_path / "r")
    table = pd.read_csv(run_dir / "scores.csv").astype({"correct_sentsim": object})
    table.loc[0, "correct_sentsim"] = None
    table.loc[1, "reference"] = "None"
    table.to_csv(run_dir / "scores.csv", index=False)
    df, notes = load.question_table(load.load_run_dir(run_dir), 2.0)
    assert len(df) == 79 and any("excluded" in n for n in notes)
    assert df["reference"].iloc[0] == "None" and df["correct_sentsim"].dtype == bool


# --- semantics and questions

def test_clustering_merges_synonyms_but_not_different_answers():
    record = {"index": 0, "question": "Where?", "samples": [{"text": t} for t in ["New York", "NYC", "new york", "Paris", "the Big Apple"]]}
    [row] = semantic.with_clusters(semantic.cluster_run([record], FakeNLI()), "strict")
    assert row["clusters"][:4] == [0, 0, 0, 1]
    assert semantic.semantic_measures([0, 0, 0, 0]) == {"n_clusters": 1, "semantic_entropy": 0.0}
    assert semantic.semantic_measures([0, 1])["semantic_entropy"] == pytest.approx(np.log(2))


@pytest.mark.parametrize("backward, strict, lenient", [
    ("entailment", [0, 0], [0, 0]), ("neutral", [0, 1], [0, 0]), ("contradiction", [0, 1], [0, 1])])
def test_only_the_lenient_rule_accepts_one_way_entailment(backward, strict, lenient):
    class OneWay:
        def labels(self, pairs):
            return ["entailment" if len(a) > len(b) else backward for a, b in pairs]

    rows = semantic.cluster_run([{"index": 0, "question": "Q?", "samples": [{"text": "red car"}, {"text": "car"}]}], OneWay())
    assert semantic.with_clusters(rows, "strict")[0]["clusters"] == strict
    assert semantic.with_clusters(rows, "lenient")[0]["clusters"] == lenient


def test_pair_tests_compare_only_within_questions_and_need_enough_of_them(cfg):
    pairs = pd.DataFrame({"index": np.repeat(np.arange(40), 2), "distance": np.repeat(np.arange(40.0), 2) + np.tile([0, 0.1], 40),
                          "different_meaning": [False, True] * 40, "word_distance": 0.5, "same_last_token": False, "wording": "x"})
    clusters = pd.Series(np.arange(40), index=np.arange(40))
    table = analysis_run.pair_tests(pairs, clusters, cfg).set_index("quantity")["value"]
    assert table.iloc[0] == 1.0 and table.iloc[1] == 0.5  # constant word distance knows nothing
    few = analysis_run.pair_tests(pairs[pairs["index"] < 10], clusters, cfg)
    assert few["value"].isna().all() and (few["informative_questions"] == 10).all()


def test_wording_control_removes_a_purely_lexical_effect():
    """Distance follows the last token only; paraphrases share it more often. There is no effect of meaning."""
    rng, rows = np.random.default_rng(0), []
    for q in range(400):
        for _ in range(8):
            different = rng.random() < 0.5
            same_token = rng.random() < (0.2 if different else 0.8)
            rows.append({"index": q, "different_meaning": different, "wording": str(same_token), "distance": (not same_token) + 0.3 * rng.normal()})
    ratio = lambda t: t["concordant"].sum() / t["comparisons"].sum()
    pairs = pd.DataFrame(rows)
    assert ratio(semantic.pair_concordance(pairs)) > 0.7
    assert ratio(semantic.pair_concordance(pairs, within=("wording",))) == pytest.approx(0.5, abs=0.04)


def test_eigenscore_parts_separate_wording_from_meaning():
    z = np.random.default_rng(0).normal(size=(6, 64)).astype(np.float32)
    parts = semantic.eigenscore_parts(z, [0] * 6, 1e-3)  # six wordings of one meaning
    assert parts["wording_share"] == pytest.approx(1.0) and parts["eigenscore_merged"] == pytest.approx(parts["eigenscore_floor"])
    parts = semantic.eigenscore_parts(z, list(range(6)), 1e-3)  # six meanings
    assert parts["wording_share"] == pytest.approx(0.0) and parts["eigenscore_merged"] == pytest.approx(scores.eigenscore(z))
    assert np.isnan(semantic.eigenscore_parts(np.tile(z[:1], (6, 1)), [0] * 6, 1e-3)["wording_share"])


def test_partial_spearman_removes_a_common_cause():
    rng = np.random.default_rng(0)
    cause = rng.normal(size=3000)
    x, y = cause + 0.5 * rng.normal(size=3000), cause + 0.5 * rng.normal(size=3000)
    assert stats.spearman(x, y) > 0.7
    assert stats.partial_spearman(x, y, cause[:, None]) == pytest.approx(0, abs=0.06)
    assert stats.informative_rows([True, False, True, True], [0, 0, 1, 1]) == 2


@pytest.mark.parametrize("question, form", [
    ("How many dogs are there?", "number_or_date"), ("When did he leave?", "number_or_date"), ("In what year was it?", "number_or_date"),
    ("Who was it?", "entity"), ("What is her name?", "entity"), ("In what city?", "entity"), ("Why?", "explanation"),
    ("How did they escape?", "explanation"), ("Did she know how?", "yes_no"), ("What did he do when she left?", "what"),
    ("What did the man who fell say?", "what"), ("And then?", "other"),
])
def test_question_form(question, form):
    assert question_form(question) == form


def test_other_question_rules():
    assert [gold_type(a) for a in ("Yes", "two", "in 1995", "the red car", "because he was late for school")] == \
        ["yes_no", "number", "number", "short", "long"]
    assert context_dependent("Why?", 3) and context_dependent("Did he leave?", 1)
    assert not context_dependent("Did he leave?", 0) and not context_dependent("Where does Anna live?", 4)


# --- analyses and report

def test_small_groups_get_no_metrics(tmp_path, cfg):
    df, _ = load.question_table(load.load_run_dir(write_run(tmp_path / "r")), 2.0)
    df["source"] = ["rare"] * 10 + ["common"] * 70
    df = failure.prepare(df, cfg)
    table = failure.group_comparison(df, "source", stats.ClusterBootstrap(df["cluster"], 50), cfg).set_index(["group", "label"])
    rare, common = table.loc[("rare", "correct_sentsim")], table.loc[("common", "correct_sentsim")]
    assert rare["status"] == "insufficient" and np.isnan(rare["auroc"]) and rare["n"] == 10
    assert common["status"] == "ok" and common["ci_low"] <= common["auroc"] <= common["ci_high"]
    assert np.isnan(common.get("gap_to_rest", np.nan))  # the rest is too small to compare with


def test_outcomes_are_consistent_with_flags_and_labels(tmp_path, cfg):
    df, _ = load.question_table(load.load_run_dir(write_run(tmp_path / "r")), 2.0)
    df = failure.prepare(df, cfg)
    assert (df.loc[df["outcome"].isin(["missed", "detected"]), "correct_sentsim"] == False).all()  # noqa: E712
    assert df.loc[df["outcome"].isin(["detected", "false alarm"]), "flagged"].all()


def test_full_analysis_leaves_the_run_untouched(tmp_path, cfg, no_metadata):
    run_dir = write_run(tmp_path / "coqa_run")
    before = {p: p.read_bytes() for p in run_dir.rglob("*") if p.is_file()}
    root = analysis_run.analyse([run_dir], cfg, tmp_path / "out", nli=FakeNLI())
    assert {p: p.read_bytes() for p in run_dir.rglob("*") if p.is_file()} == before

    text = (root / "report.md").read_text()
    assert "**6. What does this reveal" in text and "**Central question" in text and "nan" not in text.lower().replace("finance", "")
    findings = json.loads((root / "coqa_run" / "findings.json").read_text())
    saved = pd.read_csv(run_dir / "scores.csv")
    main = next(m for m in findings["methods"] if m["score"] == "eigenscore" and m["label"] == "correct_sentsim")
    assert main["auroc"] == pytest.approx(auroc(saved["correct_sentsim"], oriented(saved["eigenscore"], "eigenscore")))
    for figure in ("score_distributions", "score_vs_length", "score_vs_distinct", "score_vs_meanings", "auroc_by_method", "auroc_by_group"):
        assert (root / "coqa_run" / "figures" / f"{figure}.png").exists() and (root / "coqa_run" / "figures" / f"{figure}.pdf").exists()


def test_analysis_is_reproducible(tmp_path, cfg, no_metadata):
    run_dir = write_run(tmp_path / "coqa_run")
    a, b = (analysis_run.analyse([run_dir], copy.deepcopy(cfg), tmp_path / name, nli=FakeNLI()) for name in ("a", "b"))
    assert (a / "coqa_run" / "findings.json").read_text() == (b / "coqa_run" / "findings.json").read_text()


def test_debug_runs_never_produce_answers(tmp_path, cfg, no_metadata):
    run_dir = write_run(tmp_path / "debug", model="tiny-dev")
    with pytest.raises(SystemExit, match="cannot support findings"):
        analysis_run.analyse([run_dir], cfg, tmp_path / "out", nli=FakeNLI())
    root = analysis_run.analyse([run_dir], cfg, tmp_path / "out2", use_semantic=False, allow_debug=True)
    text = (root / "report.md").read_text()
    assert "contains no findings" in text and "**1. Under what conditions" not in text


def test_report_reads_direction_from_the_interval():
    assert [report._direction(*i) for i in ((0.1, 0.2), (-0.2, -0.1), (-0.1, 0.1), (np.nan, 1))] == [1, -1, 0, 0]
    assert report._direction(0.45, 0.6, 0.5) == 0
