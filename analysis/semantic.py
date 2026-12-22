"""Group sampled answers by meaning with an NLI model, as in semantic entropy (Kuhn et al., 2023).

Two rules decide whether answers mean the same, in the context of the question:
  strict   each entails the other (Kuhn et al.). In our check of a debug run it rarely merged wrongly,
           but often split answers that only add detail ("Yes" / "Yes, she was very interested").
  lenient  at least one entails the other and neither contradicts the other. It merges such answers,
           and may also merge a vague answer with a specific one.
The strict rule is the main one; every semantic conclusion is recomputed with the lenient rule.
Answers that differ only in case, punctuation or articles are equivalent without asking the model. The default
model (DeBERTa-v3-large, MNLI and SNLI) is not the one behind the correctness labels (nli-roberta-large), so
agreement between semantic diversity and correctness is not built in.

Limitations: the model sees the question but not the CoQA passage, it was trained on full sentences
rather than short answers, and its mistakes enter every semantic measure. semantic_audit.csv holds
random decisions to check by hand.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import scores
from scripts.io_utils import load_embeddings, read_jsonl, write_jsonl

from .load import answer_tokens, normalize_text
from .stats import risk_auroc


class NLIModel:
    def __init__(self, name: str, revision: str | None = None, batch_size: int = 32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from scripts.backends import pick_device

        self.name, self.batch_size, self.device = name, batch_size, pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        model = AutoModelForSequenceClassification.from_pretrained(name, revision=revision, use_safetensors=True, dtype=torch.float32)
        self.model = model.to(self.device).eval()
        self.names = {i: label.lower() for i, label in self.model.config.id2label.items()}
        if set(self.names.values()) != {"entailment", "neutral", "contradiction"}:
            raise ValueError(f"{name} is not a three-way NLI model: {self.names}")

    def labels(self, pairs: list[tuple[str, str]]) -> list[str]:
        """The most likely class for each (premise, hypothesis)."""
        import torch

        out = [""] * len(pairs)
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))  # less padding
        for start in range(0, len(order), self.batch_size):
            batch = order[start:start + self.batch_size]
            inputs = self.tokenizer([pairs[i][0] for i in batch], [pairs[i][1] for i in batch],
                                    return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
            with torch.inference_mode():
                predicted = self.model(**inputs).logits.argmax(-1).tolist()
            for i, p in zip(batch, predicted):
                out[i] = self.names[p]
        return out


def equivalent(forward: str, backward: str, rule: str) -> bool:
    if rule == "strict":
        return forward == backward == "entailment"
    return "entailment" in (forward, backward) and "contradiction" not in (forward, backward)


def cluster_answers(texts: list[str], same_meaning) -> list[int]:
    """Kuhn et al.'s procedure: an answer joins the first cluster whose first member it is equivalent to."""
    representatives, assignment = [], []
    for text in texts:
        for c, representative in enumerate(representatives):
            if text == representative or same_meaning(representative, text):
                assignment.append(c)
                break
        else:
            assignment.append(len(representatives))
            representatives.append(text)
    return assignment


def cluster_run(records: list[dict], nli) -> list[dict]:
    """One row per question: the NLI label of every ordered pair of different answers, and the texts."""
    questions, pairs = [], []
    for record in records:
        # one representative spelling per normalised answer; the NLI model sees the original text
        spelling = {}
        for s in record["samples"]:
            spelling.setdefault(normalize_text(s["text"]), s["text"])
        q = record["question"]
        ordered = [(a, b) for a, b in itertools.permutations(spelling, 2) if a and b]
        questions.append((record, ordered))
        pairs.extend((f"{q} {spelling[a]}", f"{q} {spelling[b]}") for a, b in ordered)

    decisions, rows, position = nli.labels(pairs), [], 0
    for record, ordered in questions:
        labels = decisions[position:position + len(ordered)]
        position += len(ordered)
        rows.append({"index": record["index"], "texts": [normalize_text(s["text"]) for s in record["samples"]],
                     "nli": [[a, b, label] for (a, b), label in zip(ordered, labels)]})
    return rows


def with_clusters(rows: list[dict], rule: str) -> list[dict]:
    """Add the cluster of each sampled answer under one of the two rules."""
    out = []
    for row in rows:
        label = {(a, b): name for a, b, name in row["nli"]}
        same = lambda a, b: equivalent(label.get((a, b), "neutral"), label.get((b, a), "neutral"), rule)
        out.append({**row, "clusters": cluster_answers(row["texts"], same)})
    return out


def cached_clusters(records: list[dict], settings: dict, cache: Path) -> list[dict]:
    if cache.exists():
        return read_jsonl(cache)
    rows = cluster_run(records, NLIModel(settings["model"], settings["revision"], settings["batch_size"]))
    partial = cache.with_suffix(".partial")
    write_jsonl(rows, partial)
    partial.rename(cache)
    return rows


def semantic_measures(clusters: list[int]) -> dict:
    p = np.bincount(clusters) / len(clusters)
    return {"n_clusters": len(p), "semantic_entropy": float(-(p * np.log(p)).sum()) + 0.0}


def answer_pairs(run: dict, cluster_rows: list[dict]) -> pd.DataFrame:
    """Hidden-state distance of every pair of differently worded answers to the same question.

    Distance is 1 - the correlation of the two embeddings, i.e. the covariance EigenScore uses
    without its scale. Identical wordings are left out: their distance is trivially 0.

    The embedding is the state at the last token, so two answers ending in the same token are close
    whatever they mean, and paraphrases share words more often than different answers do. same_last_token
    and word_overlap record this, so that the test can hold the wording fixed.
    """
    out = []
    for record, row in zip(run["records"], cluster_rows):
        z = load_embeddings(run["dir"], record["index"])
        first = {}
        for i, sample in enumerate(record["samples"]):
            first.setdefault(answer_tokens(sample), i)
        sigma = scores.covariance(z)
        scale = np.sqrt(np.diag(sigma))
        for i, j in itertools.combinations(first.values(), 2):
            if row["texts"][i] != row["texts"][j]:
                out.append({"index": record["index"], "answer_a": record["samples"][i]["text"],
                            "answer_b": record["samples"][j]["text"], "distance": 1 - sigma[i, j] / (scale[i] * scale[j]),
                            "different_meaning": row["clusters"][i] != row["clusters"][j],
                            "same_last_token": answer_tokens(record["samples"][i])[-1:] == answer_tokens(record["samples"][j])[-1:],
                            "word_overlap": word_overlap(row["texts"][i], row["texts"][j])})
    pairs = pd.DataFrame(out, columns=["index", "answer_a", "answer_b", "distance", "different_meaning", "same_last_token", "word_overlap"])
    pairs["word_distance"] = 1 - pairs["word_overlap"]
    # question x last token x overlap (none, up to half, more): pairs in one stratum are worded about equally differently
    pairs["wording"] = [f"{t}-{0 if o == 0 else 1 if o <= 0.5 else 2}" for t, o in zip(pairs["same_last_token"], pairs["word_overlap"])]
    return pairs


def word_overlap(a: str, b: str) -> float:
    """Jaccard overlap of the words of two normalised answers."""
    a, b = set(a.split()), set(b.split())
    return len(a & b) / len(a | b) if a | b else 1.0


def eigenscore_parts(embeddings: np.ndarray, clusters: list[int], alpha: float) -> dict:
    """Split EigenScore's rise above its minimum into a part due to meaning and a part due to wording.

    eigenscore_merged gives every answer the embedding of the first answer with the same meaning, so
    paraphrases count as repetitions. eigenscore_floor is the score if all answers were the first one.
    wording_share = (score - merged) / (score - floor); undefined if there is nothing to split.
    """
    first = {c: clusters.index(c) for c in set(clusters)}
    full = scores.eigenscore(embeddings, alpha)
    merged = scores.eigenscore(embeddings[[first[c] for c in clusters]], alpha)
    floor = scores.eigenscore(np.repeat(embeddings[:1], len(embeddings), axis=0), alpha)
    return {"eigenscore_merged": merged, "eigenscore_floor": floor,
            "wording_share": (full - merged) / (full - floor) if len(set(map(bytes, embeddings))) > 1 and full - floor > 0.1 else np.nan}


def pair_concordance(pairs: pd.DataFrame, value: str = "distance", within: tuple = ()) -> pd.DataFrame:
    """Per question: comparable (different, same meaning) pair-of-pairs, and how many the value orders correctly."""
    rows = []
    for question, group in pairs.groupby("index"):
        concordant = total = 0.0
        for _, stratum in (group.groupby(list(within)) if within else [(None, group)]):
            different = stratum["different_meaning"].to_numpy(bool)
            n = float(different.sum() * (~different).sum())
            if n:
                concordant += n * risk_auroc(different, stratum[value])
                total += n
        rows.append({"index": question, "concordant": concordant, "comparisons": total})
    return pd.DataFrame(rows, columns=["index", "concordant", "comparisons"])


def audit_sample(records: list[dict], cluster_rows: list[dict], n: int, seed: int) -> pd.DataFrame:
    """Random answer pairs with the NLI decision and an empty column for a human judgement."""
    question = {r["index"]: r["question"] for r in records}
    rows = []
    for row in cluster_rows:
        label = {(a, b): name for a, b, name in row["nli"]}
        rows += [{"index": row["index"], "question": question[row["index"]], "answer_a": a, "answer_b": b,
                  "same_meaning_strict": equivalent(label[a, b], label[b, a], "strict"),
                  "same_meaning_lenient": equivalent(label[a, b], label[b, a], "lenient"), "human_same_meaning": ""}
                 for a, b in label if a < b]
    table = pd.DataFrame(rows, columns=["index", "question", "answer_a", "answer_b", "same_meaning_strict", "same_meaning_lenient",
                                         "human_same_meaning"])
    return table.sample(min(n, len(table)), random_state=seed).sort_values("index")


def dump_clusters(rows: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({"index": row["index"], "clusters": row["clusters"], "texts": row["texts"]},
                               ensure_ascii=False) + "\n")
