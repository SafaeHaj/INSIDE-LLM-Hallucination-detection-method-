from functools import lru_cache

import numpy as np


def rouge_l(prediction: str, references) -> float:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"])
    return max(scorer.score(ref, prediction)["rougeL"].fmeasure for ref in references)


@lru_cache(maxsize=1)
def _sentence_model(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def sentence_similarity(prediction: str, references, model_name: str) -> float:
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
