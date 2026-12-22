"""Tests of the EigenScore / distinct-answers comparison, on artificial data with known answers."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import roc_auc_score

from analysis import baseline, load
from tests.test_analysis import cfg, write_run  # noqa: F401 (cfg is a fixture)


def table(n=400, seed=0, **scores):
    rng = np.random.default_rng(seed)
    wrong = rng.random(n) < 0.5
    df = pd.DataFrame({"cluster": np.arange(n), "correct_sentsim": ~wrong, "correct_rouge": ~wrong})
    return df.assign(**{name: make(wrong.astype(float), rng) for name, make in scores.items()})


def main_gap(df, cfg):  # noqa: F811
    return baseline.compare(df, cfg)[1].iloc[0]


def edit_records(run_dir, change):
    path = run_dir / "generations.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    change(records)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def clipped_copy(run_dir, target):
    shutil.copytree(run_dir, target)
    settings = yaml.safe_load((target / "config.yaml").read_text())
    (target / "config.yaml").write_text(yaml.safe_dump({**settings, "feature_clipping": {"enabled": True}}))
    return target


@pytest.mark.parametrize("texts, expected", [
    (["Paris", "paris.", " The  Paris "], 1), (["NYC", "New York"], 2), (["", "Paris"], 2), (["", "."], 1), (["yes", "no", "Yes!"], 2)])
def test_distinct_answers_follow_the_documented_normalisation(texts, expected):
    assert baseline.distinct_answers(texts) == expected


def test_auroc_matches_sklearn_and_class_counts_add_up(cfg):  # noqa: F811
    df = table(eigenscore=lambda w, r: w + r.normal(size=len(w)), count=lambda w, r: r.integers(1, 5, len(w)) + w)
    methods, _ = baseline.compare(df, cfg)
    for _, row in methods.iterrows():
        assert row["auroc"] == pytest.approx(roc_auc_score(~df[row["label"]], df[row["method"]]))
        assert row["n_wrong"] + row["n_correct"] == row["n"] == 400 and row["ci_low"] < row["auroc"] < row["ci_high"]


def test_verdicts_on_known_differences(cfg):  # noqa: F811
    good, noise = (lambda w, r: w + 0.5 * r.normal(size=len(w))), (lambda w, r: r.normal(size=len(w)))
    assert main_gap(table(eigenscore=good, count=noise), cfg)["verdict"] == "higher"
    assert main_gap(table(eigenscore=noise, count=good), cfg)["verdict"] == "lower"


def test_a_different_point_estimate_alone_is_inconclusive(cfg):  # noqa: F811
    weak = lambda w, r: w + 2 * r.normal(size=len(w))
    gap = main_gap(table(n=80, seed=3, eigenscore=weak, count=weak), cfg)
    assert gap["difference"] != 0 and gap["ci_low"] < 0 < gap["ci_high"] and gap["verdict"] == "inconclusive"
    assert baseline.verdict(0.0, 0.1) == "inconclusive"  # an interval touching 0 decides nothing


def test_identical_scores_differ_by_exactly_zero_because_resamples_are_paired(cfg):  # noqa: F811
    df = table(eigenscore=lambda w, r: w + r.normal(size=len(w)))
    gap = main_gap(df.assign(count=df["eigenscore"]), cfg)
    assert gap["difference"] == gap["ci_low"] == gap["ci_high"] == 0 and gap["verdict"] == "inconclusive"


def test_constant_count_is_chance_and_one_class_is_insufficient(cfg):  # noqa: F811
    df = table(eigenscore=lambda w, r: w + r.normal(size=len(w)), count=lambda w, r: np.ones(len(w)))
    assert baseline.compare(df, cfg)[0].set_index(["method", "label"]).loc[("count", "correct_sentsim"), "auroc"] == 0.5
    gap = main_gap(df.assign(correct_sentsim=True), cfg)
    assert np.isnan(gap["difference"]) and gap["verdict"] == "insufficient data"


def test_comparison_with_clipping_end_to_end(tmp_path, cfg):  # noqa: F811
    off = write_run(tmp_path / "off")
    on = clipped_copy(off, tmp_path / "on")
    out = baseline.analyse(off, on, cfg, tmp_path / "out")
    gaps = pd.read_csv(out / "differences.csv").set_index(["label", "method", "minus"])
    assert len(gaps) == 2 * len(baseline.COMPARISONS)
    assert gaps.loc[("correct_sentsim", "eigenscore_fc", "eigenscore"), "difference"] == 0  # same scores in both runs
    text = (out / "report.md").read_text()
    assert "**Does EigenScore improve on the count?**" in text and "nan" not in text
    assert (out / "comparison.png").exists() and json.loads((out / "info.json").read_text())["clipping"]


def test_missing_clipping_run_is_stated(tmp_path, cfg):  # noqa: F811
    out = baseline.analyse(write_run(tmp_path / "off"), None, cfg, tmp_path / "out")
    assert "feature clipping is missing" in (out / "report.md").read_text()
    assert "eigenscore_fc" not in pd.read_csv(out / "auroc.csv")["method"].tolist()


def test_unpaired_or_swapped_runs_are_refused(tmp_path, cfg):  # noqa: F811
    off = write_run(tmp_path / "off")
    with pytest.raises(load.RunIntegrityError, match="clipping on"):
        baseline.analyse(off, off, cfg, tmp_path / "out")
    on = clipped_copy(off, tmp_path / "on")
    scores = pd.read_csv(on / "scores.csv")
    scores.assign(correct_sentsim=~scores["correct_sentsim"]).to_csv(on / "scores.csv", index=False)
    with pytest.raises(load.RunIntegrityError, match="cannot be paired"):
        baseline.analyse(off, on, cfg, tmp_path / "out")
    with pytest.raises(load.RunIntegrityError, match="'dataset' settings"):
        baseline.analyse(off, clipped_copy(write_run(tmp_path / "small", n=60), tmp_path / "small_on"), cfg, tmp_path / "out")


@pytest.mark.parametrize("change, message", [
    (lambda r: r[5].update(question="Another question?"), "'question'"), (lambda r: r[5].update(seed=999), "'seed'"),
    (lambda r: r[5].update(answers=["Rome"]), "'answers'"), (lambda r: r[5]["reference"].update(token_ids=[7, 2]), "Greedy answers")])
def test_runs_on_different_questions_are_refused(tmp_path, cfg, change, message):  # noqa: F811
    off = write_run(tmp_path / "off")
    on = clipped_copy(off, tmp_path / "on")
    edit_records(on, change)
    with pytest.raises(load.RunIntegrityError, match=message):
        baseline.analyse(off, on, cfg, tmp_path / "out")


def test_samples_may_only_differ_where_clipping_is_active(tmp_path):
    off = write_run(tmp_path / "off")
    on = clipped_copy(off, tmp_path / "on")

    def change(records):
        for r in records[40:]:
            r["clipping_active"] = True
        records[50]["samples"][0]["token_ids"] = [99, 2]

    edit_records(on, change)
    notes = baseline.check_pairing(load.load_run_dir(off), load.load_run_dir(on))
    assert "40 of 40" in notes[1] and "active for 40 questions and changed the samples of 1." in notes[2] and len(notes) == 3
    edit_records(on, lambda records: records[3]["samples"][0].update(token_ids=[99, 2]))
    assert "Warning" in baseline.check_pairing(load.load_run_dir(off), load.load_run_dir(on))[-1]


def test_embeddings_of_other_questions_are_detected(tmp_path):
    run = write_run(tmp_path / "r")
    # 10 of the 80 questions have six different answers, so nothing to compare
    assert "70 of 70" in baseline.check_samples(load.load_run_dir(run))
    files = sorted((run / "embeddings").iterdir())
    contents = [f.read_bytes() for f in files]
    for f, content in zip(files, contents[1:] + contents[:1]):
        f.write_bytes(content)
    with pytest.raises(load.RunIntegrityError, match="do not belong together"):
        baseline.check_samples(load.load_run_dir(run))


def test_question_missing_in_one_run_is_dropped_from_both(tmp_path, cfg):  # noqa: F811
    off = write_run(tmp_path / "off")
    on = clipped_copy(off, tmp_path / "on")
    scores = pd.read_csv(on / "scores.csv")
    scores.loc[0, "eigenscore"] = np.nan
    scores.to_csv(on / "scores.csv", index=False)
    out = baseline.analyse(off, on, cfg, tmp_path / "out")
    assert (pd.read_csv(out / "auroc.csv")["n"] == 79).all() and "1 questions without a valid score in both" in (out / "report.md").read_text()


def test_debug_runs_are_refused_or_marked(tmp_path, cfg):  # noqa: F811
    debug = write_run(tmp_path / "debug", model="tiny-dev")
    with pytest.raises(SystemExit, match="cannot support findings"):
        baseline.analyse(debug, None, cfg, tmp_path / "out")
    text = (baseline.analyse(debug, None, cfg, tmp_path / "out", allow_debug=True) / "report.md").read_text()
    assert "Not evidence" in text and "improve on the count?" not in text and "inconclusive |" not in text
