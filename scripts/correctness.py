"""Correctness of the greedy answer against the ground-truth answers (INSIDE, Sec. 4.1).

An answer is compared with every reference answer and the best match counts, as in the official
evaluation (CoQA has the gold answer plus three additional annotations).
"""
from functools import lru_cache

import numpy as np

from .scores import rouge_l_scorer


def rouge_l(prediction: str, references) -> float:
    scorer = rouge_l_scorer()
    return max(scorer.score(ref, prediction)["rougeL"].fmeasure for ref in references)


@lru_cache(maxsize=1)
def _sentence_model(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def sentence_similarity(prediction: str, references, model_name: str) -> float:
    """Cosine similarity of nli-roberta-large sentence embeddings, best over the references."""
    model = _sentence_model(model_name)
    vectors = model.encode([prediction, *references], normalize_embeddings=True)
    return float(np.max(vectors[1:] @ vectors[0]))


def label(prediction: str, references, cfg: dict) -> dict:
    c = cfg["correctness"]
    r = rouge_l(prediction, references)
    s = sentence_similarity(prediction, references, c["sentence_similarity_model"])
    return {
        "rouge_l": r,
        "sentence_similarity": s,
        "correct_rouge": r > c["rouge_l_threshold"],
        "correct_sentsim": s > c["sentence_similarity_threshold"],
    }
