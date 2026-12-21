import itertools
from functools import lru_cache

import numpy as np


def perplexity(token_logprobs) -> float:
    """Eq. 1: mean negative log-likelihood of the greedy answer's tokens."""
    return float(-np.mean(token_logprobs))


def ln_entropy(samples_token_logprobs) -> float:
    """Eq. 2: length-normalised negative log-likelihood, averaged over the K sampled answers."""
    return float(np.mean([-np.mean(lp) for lp in samples_token_logprobs]))


def energy(token_logsumexp, temperature: float = 1.0) -> float:
    """Energy score (Liu et al., 2020) averaged over tokens: E = -T * logsumexp(f / T).

    The backend stores logsumexp of the raw logits per token, which is all that T = 1 needs.
    """
    if temperature != 1.0:
        raise ValueError("Only T = 1 is supported: the backend stores logsumexp of the unscaled logits")
    return float(-np.mean(token_logsumexp))


@lru_cache(maxsize=1)
def rouge_l_scorer():
    from rouge_score import rouge_scorer

    # use_stemmer=True as in the official implementation (func/metric.py)
    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def lexical_similarity(texts) -> float:
    """Mean pairwise ROUGE-L F-measure over the K sampled answers (C = K(K-1)/2 pairs)."""
    scorer = rouge_l_scorer()
    pairs = list(itertools.combinations(texts, 2))
    return float(np.mean([scorer.score(a, b)["rougeL"].fmeasure for a, b in pairs]))


def covariance(embeddings: np.ndarray) -> np.ndarray:
    """Eq. 4, Σ = Zᵀ J_d Z, with Z = [z_1 .. z_K] ∈ R^{d×K}, scaled by 1/(d-1).

    J_d centres each embedding over its d features. The 1/(d-1) factor is what torch.cov applies
    in the official code; the paper's α = 1e-3 only has its intended size relative to this scale.
    """
    z = np.asarray(embeddings, dtype=np.float64).T
    d = z.shape[0]
    centered = z - z.mean(axis=0, keepdims=True)
    return centered.T @ centered / (d - 1)


def eigenscore(embeddings: np.ndarray, alpha: float = 1e-3) -> float:
    """Eq. 5-6: mean log-eigenvalue of Σ + αI, for a K×d matrix of sentence embeddings.

    The natural log follows Eq. 6; the official code uses log10, which only rescales the score
    and leaves AUROC and PCC unchanged.
    """
    sigma = covariance(embeddings)
    k = sigma.shape[0]
    eigenvalues = np.linalg.svd(sigma + alpha * np.eye(k), compute_uv=False)
    return float(np.mean(np.log(eigenvalues)))


HIGHER_MEANS_HALLUCINATION = {
    "perplexity": True,
    "ln_entropy": True,
    "energy": True,
    "lexical_similarity": False,
    "eigenscore": True,
}
