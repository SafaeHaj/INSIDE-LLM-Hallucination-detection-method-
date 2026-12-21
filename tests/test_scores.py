import warnings

import numpy as np
import pytest
import torch

from scripts import scores
from scripts.evaluation import auroc, bootstrap_auroc, oriented, pcc


def official_eigenscore(embeddings: np.ndarray, alpha: float = 1e-3) -> float:
    """getEigenIndicator_v0 from the official repository (func/metric.py), on a K x d matrix."""
    cov = torch.cov(torch.tensor(embeddings, dtype=torch.float64)).numpy()
    s = np.linalg.svd(cov + alpha * np.eye(cov.shape[0]), compute_uv=False)
    return float(np.mean(np.log10(s)))


def test_eigenscore_matches_the_official_implementation_up_to_the_log_base():
    z = np.random.default_rng(0).normal(size=(10, 4096))
    assert scores.eigenscore(z) == pytest.approx(official_eigenscore(z) * np.log(10), rel=1e-9)


def test_covariance_is_k_by_k_and_centres_each_embedding_over_features():
    z = np.random.default_rng(1).normal(loc=3.0, size=(5, 64))
    sigma = scores.covariance(z)
    assert sigma.shape == (5, 5)
    np.testing.assert_allclose(sigma, sigma.T)
    np.testing.assert_allclose(sigma, scores.covariance(z + 100.0))  # J_d removes per-embedding offsets


def test_identical_answers_give_the_closed_form_score():
    """Identical embeddings: Σ = v·11ᵀ has one eigenvalue K·v and K-1 zeros (before α)."""
    k, alpha = 10, 1e-3
    row = np.random.default_rng(2).normal(size=256)
    v = np.var(row, ddof=1)
    expected = (np.log(k * v + alpha) + (k - 1) * np.log(alpha)) / k
    assert scores.eigenscore(np.tile(row, (k, 1)), alpha) == pytest.approx(expected)


def test_more_diverse_answers_score_higher():
    rng = np.random.default_rng(3)
    base = rng.normal(size=512)
    consistent = base + 0.01 * rng.normal(size=(10, 512))
    diverse = base + 1.0 * rng.normal(size=(10, 512))
    assert scores.eigenscore(diverse) > scores.eigenscore(consistent)


def test_eigenscore_ignores_the_order_of_the_answers():
    z = np.random.default_rng(4).normal(size=(6, 128))
    assert scores.eigenscore(z) == pytest.approx(scores.eigenscore(z[::-1]))


def test_eigenscore_is_finite_for_float16_scale_activations():
    z = (np.random.default_rng(5).normal(size=(10, 4096)) * 300).astype(np.float16)
    assert np.isfinite(scores.eigenscore(z))


def test_perplexity_is_mean_negative_log_likelihood():
    assert scores.perplexity([-1.0, -3.0]) == pytest.approx(2.0)


def test_ln_entropy_normalises_each_answer_by_its_length():
    assert scores.ln_entropy([[-1.0, -1.0, -1.0, -1.0], [-3.0]]) == pytest.approx(2.0)


def test_energy_is_negative_mean_logsumexp():
    logits = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    lse = np.log(np.exp(logits).sum(-1))
    assert scores.energy(lse) == pytest.approx(-lse.mean())


def test_lexical_similarity():
    assert scores.lexical_similarity(["the red car", "the red car", "the red car"]) == pytest.approx(1.0)
    assert scores.lexical_similarity(["red", "blue"]) == pytest.approx(0.0)
    assert scores.lexical_similarity(["cars", "car"]) == pytest.approx(1.0)  # stemming, as in the official code


def test_orientation_turns_scores_into_confidences():
    assert oriented([1.0, 2.0], "eigenscore").tolist() == [-1.0, -2.0]
    assert oriented([1.0, 2.0], "lexical_similarity").tolist() == [1.0, 2.0]


def test_auroc_and_pcc():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert pcc([0, 1, 2], [0, 2, 4]) == pytest.approx(1.0)
    lo, hi = bootstrap_auroc([0, 1] * 20, np.arange(40) % 2 + 0.01 * np.arange(40), n=200)
    assert lo <= hi <= 1.0


def test_undefined_metrics_warn_instead_of_crashing():
    with pytest.warns(UserWarning, match="same correctness label"):
        assert np.isnan(auroc([1, 1, 1], [0.1, 0.2, 0.3]))
    with pytest.warns(UserWarning, match="constant"):
        assert np.isnan(pcc([1, 1, 1], [0.1, 0.2, 0.3]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(bootstrap_auroc([1, 1, 1], [0.1, 0.2, 0.3], n=10)[0])
