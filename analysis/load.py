"""Read a finished run folder, check its integrity, and build one table with a row per question.

Nothing here writes to the run folder or changes how the scores are computed: EigenScore is taken
from scores.csv and only recomputed to check that the saved embeddings belong to it.
"""
import hashlib
import json
import re
import string
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scripts import scores
from scripts.io_utils import embedding_path, load_embeddings, read_jsonl

REQUIRED_FILES = ["config.yaml", "run_info.json", "generations.jsonl", "scores.csv"]
REQUIRED_COLUMNS = ["id", "reference", "rouge_l", "sentence_similarity", "correct_rouge", "correct_sentsim", "eigenscore"]


class RunIntegrityError(ValueError):
    """The run folder is incomplete or inconsistent, so no analysis of it can be trusted."""


def load_run_dir(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    missing = [f for f in REQUIRED_FILES if not (run_dir / f).exists()]
    if missing:
        hint = " (an interrupted run can be scored with python -m scripts.pipeline --rescore)" if "scores.csv" in missing else ""
        raise RunIntegrityError(f"{run_dir} has no {', '.join(missing)}{hint}")
    with open(run_dir / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return {
        "dir": run_dir,
        "cfg": cfg,
        "info": json.loads((run_dir / "run_info.json").read_text(encoding="utf-8")),
        "records": read_jsonl(run_dir / "generations.jsonl"),
        # keep_default_na: an answer such as "None" or "NA" is text, not a missing value
        "scores": pd.read_csv(run_dir / "scores.csv", keep_default_na=False,
                              na_values={c: [""] for c in REQUIRED_COLUMNS if c not in ("id", "reference")},
                              dtype={"id": str, "reference": str}),
    }


def validate(run: dict) -> list[str]:
    """Raise on anything that would make the analysis wrong; return notes on what it must mention."""
    cfg, df, records = run["cfg"], run["scores"], run["records"]
    k, hidden = cfg["generation"]["num_generations"], cfg["model"].get("hidden_size")
    problems, notes = [], []

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise RunIntegrityError(f"scores.csv has no column(s) {missing}")
    if df["id"].duplicated().any():
        problems.append(f"{int(df['id'].duplicated().sum())} duplicated question ids")
    if [str(r["id"]) for r in records] != df["id"].tolist():
        problems.append("scores.csv and generations.jsonl do not list the same questions in the same order")
    wrong_k = sum(len(r["samples"]) != k for r in records)
    if wrong_k:
        problems.append(f"{wrong_k} questions do not have the configured {k} sampled answers")
    if problems:
        raise RunIntegrityError("; ".join(problems))

    alpha = cfg["eigenscore"]["alpha"]
    for record, saved in zip(records, df["eigenscore"]):
        if not embedding_path(run["dir"], record["index"]).exists():
            raise RunIntegrityError(f"No embeddings for question {record['index']}")
        z = load_embeddings(run["dir"], record["index"])
        if z.shape != (k, hidden or z.shape[1]) or not np.isfinite(z).all():
            raise RunIntegrityError(f"Embeddings of question {record['index']}: shape {z.shape} or non-finite values")
        if np.isfinite(saved) and not np.isclose(scores.eigenscore(z, alpha), saved, rtol=1e-6, atol=1e-6):
            raise RunIntegrityError(f"Saved EigenScore of question {record['index']} does not match its embeddings")

    expected = cfg["dataset"]["n_questions"]
    if len(df) != expected:
        notes.append(f"The run has {len(df)} questions, its config asked for {expected}.")
    if run["info"].get("environment", {}).get("git_uncommitted_changes"):
        notes.append("The run used code with uncommitted changes.")
    if cfg["model"].get("precision") == "8bit":
        notes.append("The model ran in 8-bit precision, a deviation from the paper.")
    if cfg.get("feature_clipping", {}).get("enabled"):
        active = sum(r["clipping_active"] for r in records)
        notes.append(f"Feature clipping was on, and active for {active} of {len(records)} questions.")
    return notes


def is_evidence(run: dict, settings: dict) -> tuple[bool, str]:
    """Whether findings from this run may be stated, or only serve to check the workflow."""
    key, n = run["cfg"]["model"]["key"], len(run["scores"])
    if key not in settings["models"]:
        return False, f"model '{key}' is not one of the studied models {settings['models']}"
    if n < settings["min_questions"]:
        return False, f"{n} questions, fewer than the required {settings['min_questions']}"
    return True, ""


def normalize_text(text: str) -> str:
    """SQuAD-style normalisation: case, punctuation, articles and spacing."""
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def answer_tokens(generation: dict) -> tuple:
    """Token ids of the answer itself: the stop token is scored but is not part of the answer."""
    ids = generation["token_ids"]
    return tuple(ids[:-1] if generation["stopped"] else ids)


def cluster_id(question_id: str, dataset: str) -> str:
    """Questions that are not independent share a cluster: CoQA ids are <story id>_<turn>."""
    return question_id.rsplit("_", 1)[0] if dataset == "coqa" else question_id


def eigenvalues(embeddings: np.ndarray, alpha: float) -> np.ndarray:
    sigma = scores.covariance(embeddings)
    return np.linalg.eigvalsh(sigma + alpha * np.eye(len(sigma)))[::-1]


def question_table(run: dict, floor_factor: float) -> tuple[pd.DataFrame, list[str]]:
    """scores.csv plus everything that can be derived from the saved generations and embeddings."""
    cfg, alpha = run["cfg"], run["cfg"]["eigenscore"]["alpha"]
    dataset, extra = cfg["dataset"]["key"], []
    for record in run["records"]:
        samples = record["samples"]
        tokens = [answer_tokens(s) for s in samples]
        eig = eigenvalues(load_embeddings(run["dir"], record["index"]), alpha)
        greedy = answer_tokens(record["reference"])
        extra.append({
            "index": record["index"],
            "question": record["question"] or "",
            "cluster": cluster_id(str(record["id"]), dataset),
            "greedy_tokens": len(greedy),
            "mean_sample_tokens": float(np.mean([len(t) for t in tokens])),
            "truncated_samples": sum(not s["stopped"] for s in samples),
            "n_distinct": len(set(tokens)),
            "n_distinct_text": len({normalize_text(s["text"]) for s in samples}),
            "n_above_floor": int((eig > floor_factor * alpha).sum()),
            "top_eigenvalue": float(eig[0]),
            "exact_match": normalize_text(record["reference"]["text"]) in {normalize_text(a) for a in record["answers"]},
        })
    df = pd.concat([run["scores"].reset_index(drop=True), pd.DataFrame(extra)], axis=1)

    for c in scores.HIGHER_MEANS_HALLUCINATION:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    notes = []
    needed = ["eigenscore", "correct_sentsim", "correct_rouge"]
    incomplete = df[needed].isna().any(axis=1)
    if incomplete.any():
        notes.append(f"{int(incomplete.sum())} questions with a missing score or label were excluded.")
        df = df[~incomplete].reset_index(drop=True)
    for c in ("correct_sentsim", "correct_rouge"):
        df[c] = df[c].map({True: True, False: False, "True": True, "False": False}).astype(bool)
    empty = int((df["greedy_tokens"] == 0).sum())
    if empty:
        notes.append(f"{empty} greedy answers are empty; they are kept, with length 0.")
    truncated = int((df["truncated_samples"] > 0).sum())
    if truncated:
        notes.append(f"{truncated} questions have at least one sampled answer cut at max_new_tokens.")
    return df, notes


def add_dataset_metadata(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """Join what the run did not save (CoQA domain and turn, TriviaQA aliases) by question id.

    The question subset is a seeded shuffle, so scripts.data recreates exactly the run's inputs.
    """
    from scripts import data

    key, df = cfg["dataset"]["key"], df.copy()
    if key not in ("coqa", "triviaqa"):
        return df, [f"No metadata join is implemented for {key}."]
    try:
        n = cfg["dataset"]["n_questions"]
        data.fetch(key, n, cfg["seed"])
        inputs = {str(r["id"]): r for r in data.load_inputs(key, n)}
        stories = {}
        if key == "coqa":
            spec = data.dataset_spec(key)
            with open(data._download(spec["source_url"], spec["source_file"]), encoding="utf-8") as f:
                stories = {s["id"]: s for s in json.load(f)["data"]}
    except Exception as error:  # offline, or the source moved: the other analyses still hold
        warnings.warn(f"Dataset metadata unavailable: {error}")
        return df, [f"Dataset metadata could not be loaded ({type(error).__name__}); analyses that need it are missing."]

    if not all(i in inputs and inputs[i]["question"] == q for i, q in zip(df["id"], df["question"])):
        raise RunIntegrityError("The recreated dataset subset does not contain the run's questions")
    if key == "coqa":
        df["source"] = [stories[c]["source"] for c in df["cluster"]]
        df["turn"] = [int(i.rsplit("_", 1)[1]) for i in df["id"]]
        df["context_words"] = [len(inputs[i]["story"].split()) for i in df["id"]]
    else:
        df["alias_match"] = [normalize_text(ref) in {normalize_text(a) for a in [*inputs[i]["answers"], *inputs[i]["aliases"]]}
                             for i, ref in zip(df["id"], df["reference"])]
    return df, []


def generations_hash(run_dir: Path) -> str:
    return hashlib.sha256((Path(run_dir) / "generations.jsonl").read_bytes()).hexdigest()[:16]
