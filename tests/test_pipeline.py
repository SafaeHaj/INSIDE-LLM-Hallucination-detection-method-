import argparse
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts import data, io_utils, pipeline
from scripts.backends import Generation, GenerationSet
from scripts.config import deep_merge, list_runs, load_run

from .conftest import tiny_cfg

STORY = "Anna lives in Paris with her brother Tom. Tom has a red bike. Anna has a blue car."
FAKE_COQA = {"data": [{
    "id": "story1",
    "story": STORY,
    "questions": [{"input_text": "Where does Anna live?"}, {"input_text": "What color is the bike?"},
                  {"input_text": "Who has a car?"}, {"input_text": "Who is Tom?"}],
    "answers": [{"input_text": "Paris"}, {"input_text": "red"}, {"input_text": "Anna"}, {"input_text": "her brother"}],
    "additional_answers": {str(i): [{"input_text": "in Paris"}, {"input_text": "red"}, {"input_text": "Anna"},
                                    {"input_text": "Anna's brother"}] for i in range(3)},
}]}


@pytest.fixture
def isolated_dirs(tmp_path, monkeypatch):
    inputs, outputs = tmp_path / "inputs", tmp_path / "outputs"
    inputs.mkdir()
    (inputs / "coqa-dev-v1.0.json").write_text(json.dumps(FAKE_COQA))
    monkeypatch.setattr(data, "INPUTS", inputs)
    monkeypatch.setattr(io_utils, "OUTPUTS", outputs)
    return inputs, outputs


def test_coqa_rows_use_all_four_reference_answers(isolated_dirs):
    rows = list(data._coqa(data.dataset_spec("coqa")))
    assert rows[0] == {"id": "story1_0", "story": STORY, "question": "Where does Anna live?",
                       "answers": ["Paris", "in Paris"]}
    assert rows[3]["answers"] == ["her brother", "Anna's brother"]


def test_prompts_match_the_official_formats():
    coqa = data.dataset_spec("coqa")["prompt"]
    assert data.build_prompt({"story": "S.", "question": "Q?"}, coqa) == "S. Q: Q? A:"
    trivia = data.dataset_spec("triviaqa")["prompt"]
    assert data.build_prompt({"question": "Who?"}, trivia) == (
        "Answer these questions:\nQ: In Scotland a bothy/bothie is a?\nA: House\nQ: Who?\nA:")


def test_smaller_subsets_are_prefixes_of_larger_ones(isolated_dirs):
    data.fetch("coqa", 4, seed=0)
    data.fetch("coqa", 2, seed=0)
    assert [r["id"] for r in data.load_inputs("coqa", 2)] == [r["id"] for r in data.load_inputs("coqa", 4)][:2]
    with pytest.raises(ValueError, match="Asked for"):
        data.fetch("coqa", 99, seed=0)


def test_every_run_config_loads():
    for name in list_runs():
        cfg = load_run(name)
        assert cfg["methods"]


def test_black_box_backend_cannot_run_eigenscore(tmp_path, monkeypatch):
    from scripts import config

    run = {"name": "bad", "model": "llama2-7b-ollama", "dataset": "coqa", "methods": ["eigenscore"]}
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(run))
    monkeypatch.setattr(config, "RUNS", tmp_path)
    with pytest.raises(ValueError, match="cannot run"):
        load_run("bad")


def test_generation_round_trips_through_json():
    g = Generation("Paris", [-0.1, -0.2], [3.0, 4.0], [5, 13], True, np.ones(4, dtype=np.float32))
    restored = Generation.from_dict(json.loads(json.dumps(g.to_dict())), g.embedding)
    assert restored.to_dict() == g.to_dict()


def test_saved_generations_reproduce_the_scores(tmp_path):
    cfg = tiny_cfg()
    rng = np.random.default_rng(0)

    def sample(text):
        return Generation(text, list(-rng.random(3)), list(rng.random(3)), [1, 2, 3], True,
                          rng.normal(size=16).astype(np.float32))

    gs = GenerationSet("prompt", sample("Paris"), [sample(t) for t in ["Paris", "in Paris", "Lyon"]])
    io_utils.append_jsonl(pipeline.generation_record(0, {"id": "q0", "answers": ["Paris"]}, 42, gs),
                          tmp_path / "generations.jsonl")
    io_utils.save_embeddings(tmp_path, 0, np.stack([s.embedding for s in gs.samples]))

    [(record, restored)] = pipeline.load_generation_sets(tmp_path)
    assert record["id"] == "q0" and record["seed"] == 42
    assert pipeline.score_generation_set(restored, cfg["methods"], cfg) == \
        pytest.approx(pipeline.score_generation_set(gs, cfg["methods"], cfg))


def test_end_to_end_run_writes_traceable_outputs(isolated_dirs):
    """Generate on a tiny CoQA file, label, score, evaluate, then rescore from disk."""
    cfg = tiny_cfg(dataset={"n_questions": 4}, methods=["perplexity", "ln_entropy", "energy",
                                                         "lexical_similarity", "eigenscore"])
    run_dir, df, summary = pipeline.run(cfg)

    for name in ["config.yaml", "generations.jsonl", "scores.csv", "metrics.csv", "run_info.json"]:
        assert (run_dir / name).exists(), name
    assert len(list((run_dir / "embeddings").glob("*.npy"))) == 4
    assert np.load(run_dir / "embeddings" / "00000.npy").shape == (4, 16)

    info = json.loads((run_dir / "run_info.json").read_text())
    assert info["model"] == cfg["model"]["hf_id"] and info["n_questions"] == 4 and info["seed"] == cfg["seed"]
    assert info["generation"]["num_generations"] == 4 and "torch" in info["environment"]

    records = io_utils.read_jsonl(run_dir / "generations.jsonl")
    assert [r["seed"] for r in records] == [cfg["seed"] + i for i in range(4)]
    assert all(len(r["samples"]) == 4 for r in records)

    assert set(cfg["methods"]) <= set(df.columns)
    assert {"correct_rouge", "correct_sentsim", "rouge_l", "sentence_similarity"} <= set(df.columns)
    assert list(summary["method"]) == cfg["methods"]

    rescored_df, rescored = pipeline.rescore(run_dir)
    pd.testing.assert_frame_equal(rescored_df, df)


def test_clipping_comparison_keeps_greedy_answers_and_labels(isolated_dirs):
    cfg = tiny_cfg(dataset={"n_questions": 3}, methods=["ln_entropy", "lexical_similarity", "eigenscore"],
                   feature_clipping={"memory_bank_size": 20, "percentile": 20})
    off_dir, on_dir, comparison = pipeline.run_clipping_comparison(cfg)
    off = pd.read_csv(off_dir / "scores.csv")
    on = pd.read_csv(on_dir / "scores.csv")
    assert (off["correct_sentsim"] == on["correct_sentsim"]).all()
    assert on["clipping_active"].any() and not off["clipping_active"].any()
    assert not np.allclose(off["ln_entropy"], on["ln_entropy"])
    assert {"auc_s_no_fc", "auc_s_fc", "delta_auc_s"} <= set(comparison.columns)
    assert json.loads((on_dir / "run_info.json").read_text())["clipped_feature_fraction"] > 0


def test_limit_overrides_the_number_of_questions(isolated_dirs):
    run_dir, df, _ = pipeline.run(deep_merge(tiny_cfg(), {"dataset": {"n_questions": 4}}), limit=2)
    assert len(df) == 2
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["dataset"]["n_questions"] == 2


def test_merged_shards_are_the_run_made_in_one_go(isolated_dirs):
    """Shards (--questions) keep their seeds, and --merge joins them into exactly the run made in one go."""
    cfg = tiny_cfg(dataset={"n_questions": 4}, methods=["perplexity", "lexical_similarity", "eigenscore"])
    whole_dir, whole_df, _ = pipeline.run(cfg)
    shard_dirs = [pipeline.run(cfg, questions=q)[0] for q in [(2, 4), (0, 2)]]
    assert shard_dirs[0].parent.name == f"{cfg['run']['name']}_q2-4"
    assert [r["seed"] for r in io_utils.read_jsonl(shard_dirs[0] / "generations.jsonl")] == [cfg["seed"] + 2, cfg["seed"] + 3]
    assert json.loads((shard_dirs[0] / "run_info.json").read_text())["question_range"] == [2, 4]

    with pytest.raises(ValueError, match="cover"):
        pipeline.merge_runs(shard_dirs[:1])
    with pytest.raises(ValueError, match="not a shard"):
        pipeline.merge_runs([whole_dir])
    merged = pipeline.merge_runs(shard_dirs)

    assert merged.parent == whole_dir.parent and merged != whole_dir
    for name in ["generations.jsonl", "scores.csv"]:
        assert (merged / name).read_bytes() == (whole_dir / name).read_bytes(), name
    pd.testing.assert_frame_equal(pd.read_csv(merged / "metrics.csv"), pd.read_csv(whole_dir / "metrics.csv"))
    for i in range(4):
        np.testing.assert_array_equal(io_utils.load_embeddings(merged, i), io_utils.load_embeddings(whole_dir, i))
    assert yaml.safe_load((merged / "config.yaml").read_text()) == yaml.safe_load((whole_dir / "config.yaml").read_text())
    info = json.loads((merged / "run_info.json").read_text())
    assert info["n_questions"] == 4 and [s["question_range"] for s in info["shards"]] == [[0, 2], [2, 4]]
    assert sorted(p.name for p in (merged / "shards").iterdir()) == sorted(d.parent.name for d in shard_dirs)

    rescored_df, _ = pipeline.rescore(merged)
    pd.testing.assert_frame_equal(rescored_df, whole_df)


def test_bad_question_ranges_are_refused(isolated_dirs):
    cfg = tiny_cfg(dataset={"n_questions": 4})
    for bad in [(0, 5), (2, 2), (-1, 2)]:
        with pytest.raises(ValueError, match="not within"):
            pipeline.run(cfg, questions=bad)
    with pytest.raises(ValueError, match="feature clipping"):
        pipeline.run(deep_merge(cfg, {"feature_clipping": {"enabled": True}}), questions=(0, 2))
    assert pipeline.question_range("3992:7983") == (3992, 7983)
    with pytest.raises(argparse.ArgumentTypeError):
        pipeline.question_range("3992")


def test_run_info_records_the_code_commit():
    import subprocess

    from scripts.io_utils import environment_info
    from scripts.paths import REPO_ROOT

    head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    info = environment_info()
    if head.returncode != 0:
        pytest.skip("not running from a git clone")
    assert info["git_commit"] == head.stdout.strip()
    assert isinstance(info["git_uncommitted_changes"], bool)


def test_outputs_linked_to_drive_do_not_count_as_code_changes(tmp_path, monkeypatch):
    """On Colab, notebooks/outputs becomes a link to Google Drive, so git sees its tracked .gitkeep as
    deleted. That is not a change to the code that produced the results; an edited script is."""
    import subprocess

    from scripts import io_utils

    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "scores.py").write_text("x = 1\n")
    (tmp_path / "notebooks" / "outputs").mkdir(parents=True)
    (tmp_path / "notebooks" / "outputs" / ".gitkeep").touch()
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    monkeypatch.setattr(io_utils, "REPO_ROOT", tmp_path)

    outputs = tmp_path / "notebooks" / "outputs"
    (outputs / ".gitkeep").unlink()
    outputs.rmdir()
    drive = tmp_path.parent / "drive"
    drive.mkdir()
    outputs.symlink_to(drive)
    assert io_utils.git_state()["git_uncommitted_changes"] is False

    (tmp_path / "scripts" / "scores.py").write_text("x = 2\n")
    assert io_utils.git_state()["git_uncommitted_changes"] is True


def test_resumed_run_equals_an_uninterrupted_one(isolated_dirs):
    """A run cut off mid-question (partial last line, missing embeddings) continues where it stopped
    and ends with the same generations, embeddings and scores as a run that was never interrupted."""
    import shutil

    cfg = tiny_cfg(dataset={"n_questions": 4}, methods=["perplexity", "ln_entropy", "eigenscore"])
    full_dir, full_df, full_summary = pipeline.run(cfg)

    cut = full_dir.parent / "interrupted"
    shutil.copytree(full_dir, cut)
    lines = (cut / "generations.jsonl").read_text().splitlines()
    (cut / "generations.jsonl").write_text(lines[0] + "\n" + lines[1] + "\n" + lines[2] + "\n" + lines[3][:40])
    (cut / "embeddings" / "00002.npy").unlink()  # question 2 written without its embeddings
    (cut / "embeddings" / "00003.npy").unlink()
    for name in ["scores.csv", "metrics.csv", "run_info.json"]:
        (cut / name).unlink()

    assert pipeline.completed_questions(cut, cfg) == 2
    run_dir, df, summary = pipeline.run(cfg, resume=cut)
    assert run_dir == cut
    assert io_utils.read_jsonl(cut / "generations.jsonl") == io_utils.read_jsonl(full_dir / "generations.jsonl")
    for i in range(4):
        assert np.array_equal(io_utils.load_embeddings(cut, i), io_utils.load_embeddings(full_dir, i))
    pd.testing.assert_frame_equal(df, full_df)
    info = json.loads((cut / "run_info.json").read_text())
    assert info["resumed_after"] == 2 and info["questions_generated"] == 2 and info["n_questions"] == 4


def test_a_run_can_be_extended_to_more_questions(isolated_dirs):
    cfg = tiny_cfg(dataset={"n_questions": 4}, methods=["perplexity"])
    small_dir, _, _ = pipeline.run(cfg, limit=2)
    run_dir, df, _ = pipeline.run(cfg, resume=small_dir)
    assert len(df) == 4
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["dataset"]["n_questions"] == 4


def test_resume_refuses_a_different_configuration(isolated_dirs):
    cfg = tiny_cfg(dataset={"n_questions": 4}, methods=["perplexity"])
    run_dir, _, _ = pipeline.run(cfg, limit=2)
    with pytest.raises(ValueError, match="different configuration"):
        pipeline.run(deep_merge(cfg, {"generation": {"temperature": 0.9}}), resume=run_dir)


def test_resume_refuses_feature_clipping(isolated_dirs):
    cfg = tiny_cfg(dataset={"n_questions": 4}, methods=["perplexity"],
                   feature_clipping={"enabled": True, "memory_bank_size": 20, "percentile": 20})
    run_dir, _, _ = pipeline.run(cfg, limit=2)
    with pytest.raises(ValueError, match="feature clipping cannot be resumed"):
        pipeline.run(cfg, resume=run_dir)


def test_an_interrupted_shard_is_resumed_in_its_own_folder(isolated_dirs):
    """A shard's records start at its first question; resuming it keeps them and its question range."""
    import shutil

    cfg = tiny_cfg(dataset={"n_questions": 4}, methods=["perplexity", "eigenscore"])
    shard_dir, shard_df, _ = pipeline.run(cfg, questions=(1, 4))

    cut = shard_dir.parent / "interrupted"
    shutil.copytree(shard_dir, cut)
    lines = (cut / "generations.jsonl").read_text().splitlines()
    (cut / "generations.jsonl").write_text(lines[0] + "\n" + lines[1][:40])
    for i in (2, 3):
        (cut / "embeddings" / f"{i:05d}.npy").unlink()
    for name in ["scores.csv", "metrics.csv", "run_info.json"]:
        (cut / name).unlink()

    assert pipeline.completed_questions(cut, deep_merge(cfg, {"dataset": {"question_range": [1, 4]}})) == 1
    run_dir, df, _ = pipeline.run(cfg, questions=(1, 4), resume=cut)
    assert run_dir == cut
    assert io_utils.read_jsonl(cut / "generations.jsonl") == io_utils.read_jsonl(shard_dir / "generations.jsonl")
    for i in range(1, 4):
        assert np.array_equal(io_utils.load_embeddings(cut, i), io_utils.load_embeddings(shard_dir, i))
    pd.testing.assert_frame_equal(df, shard_df)
    info = json.loads((cut / "run_info.json").read_text())
    assert info["question_range"] == [1, 4] and info["resumed_after"] == 1 and info["questions_generated"] == 2
    with pytest.raises(ValueError, match="different configuration"):
        pipeline.run(cfg, resume=cut)  # the same folder without its question range
