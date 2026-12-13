import itertools

import numpy as np


def perplexity(token_logprobs) -> float:
    return float(np.exp(-np.mean(token_logprobs)))


def ln_entropy(samples_token_logprobs) -> float:
    return float(np.mean([-np.mean(lp) for lp in samples_token_logprobs]))


def energy(token_logits: np.ndarray, temperature: float = 1.0) -> float:
    z = token_logits / temperature
    zmax = z.max(axis=-1, keepdims=True)
    token_energy = -temperature * (zmax.squeeze(-1) + np.log(np.exp(z - zmax).sum(axis=-1)))
    return float(token_energy.mean())


def lexical_similarity(texts) -> float:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"])
    pairs = list(itertools.combinations(texts, 2))
    return float(np.mean([scorer.score(a, b)["rougeL"].fmeasure for a, b in pairs]))


def eigenscore(embeddings: np.ndarray, alpha: float = 1e-3) -> float:
    z = np.asarray(embeddings, dtype=np.float64).T
    k = z.shape[1]
    centered = z - z.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered
    eigenvalues = np.linalg.svd(covariance + alpha * np.eye(k), compute_uv=False)
    return float(np.mean(np.log(eigenvalues)))


HIGHER_MEANS_HALLUCINATION = {
    "perplexity": True,
    "ln_entropy": True,
    "energy": True,
    "lexical_similarity": False,
    "eigenscore": True,
}
