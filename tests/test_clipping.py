from collections import deque

import numpy as np
import pytest
import torch

from scripts.backends import TransformersBackend
from scripts.clipping import FeatureClipper, MemoryBank, feature_clip, linear_percentile

from .conftest import PROMPT, tiny_cfg


@pytest.mark.parametrize("q", [0.2, 1.0, 50.0, 99.8])
def test_percentile_matches_numpy(q):
    values = np.random.default_rng(0).normal(size=(3000, 7)).astype(np.float32)
    np.testing.assert_allclose(linear_percentile(torch.from_numpy(values), q).numpy(),
                               np.percentile(values, q, axis=0), rtol=1e-5, atol=1e-5)


def test_paper_percentile_is_0_2_percent():
    """p = 0.2 means the 0.2 % tails: with 3000 values, about 6 per side per neuron."""
    bank = MemoryBank(size=3000, percentile=0.2)
    bank.push(torch.arange(3000, dtype=torch.float32)[:, None])
    low, high = bank.thresholds()
    assert low.item() == pytest.approx(5.998)
    assert high.item() == pytest.approx(2993.002)


def test_percentile_given_as_a_fraction_is_rejected():
    with pytest.raises(ValueError):
        MemoryBank(percentile=60)


def test_memory_bank_is_a_fifo_of_the_last_n_rows():
    bank, reference = MemoryBank(size=5, percentile=10), deque(maxlen=5)
    rng = np.random.default_rng(1)
    for n_rows in (2, 1, 4, 3, 7):
        rows = rng.normal(size=(n_rows, 3)).astype(np.float32)
        bank.push(torch.from_numpy(rows))
        reference.extend(rows)
        assert len(bank) == len(reference)
        np.testing.assert_allclose(bank.contents().numpy(), np.stack(reference))
    assert bank.is_full()
    low, high = bank.thresholds()
    np.testing.assert_allclose(low.numpy(), np.percentile(np.stack(reference), 10, axis=0), rtol=1e-5)
    np.testing.assert_allclose(high.numpy(), np.percentile(np.stack(reference), 90, axis=0), rtol=1e-5)


def test_clip_leaves_values_inside_the_range_unchanged_and_clips_the_rest():
    h = torch.tensor([[-5.0, -1.0, 0.0, 1.0, 5.0]])
    low, high = torch.full((5,), -2.0), torch.full((5,), 2.0)
    assert feature_clip(h, low, high).tolist() == [[-2.0, -1.0, 0.0, 1.0, 2.0]]


def test_clip_uses_per_neuron_thresholds():
    h = torch.tensor([[3.0, 3.0]])
    assert feature_clip(h, torch.tensor([0.0, 0.0]), torch.tensor([1.0, 4.0])).tolist() == [[1.0, 3.0]]


def test_no_clipping_until_the_bank_is_full():
    clipper = FeatureClipper(MemoryBank(size=10, percentile=10))
    hidden = torch.randn(4, 6, 3)
    assert clipper(None, (hidden,)) is None
    assert len(clipper.bank) == 1  # prefill: the 4 rows are copies of one prompt
    assert clipper(None, (hidden[:, -1:],)) is None
    assert len(clipper.bank) == 5  # decoding: one row per sequence


def test_full_bank_clips_the_lm_head_input():
    clipper = FeatureClipper(MemoryBank(size=4, percentile=10))
    clipper.bank.push(torch.zeros(4, 3))
    clipper.is_prefill = False
    hidden = torch.tensor([[[0.0, 10.0, -10.0]]])
    (clipped,) = clipper(None, (hidden,))
    assert clipped.abs().max() < 10  # the extreme features were truncated


def clipping_backend(**fc) -> TransformersBackend:
    return TransformersBackend(tiny_cfg(feature_clipping={"enabled": True, **fc})).load()


def test_wide_thresholds_reproduce_the_baseline(backend):
    """A full bank whose percentiles are far outside the activations changes nothing."""
    clipped = clipping_backend(memory_bank_size=200, percentile=0.2)
    hidden_size = clipped.model.config.hidden_size
    wide = torch.cat([torch.full((100, hidden_size), -1e6), torch.full((100, hidden_size), 1e6)])
    clipped.clipper.bank.push(wide[torch.randperm(200)])
    baseline = backend.generate(PROMPT, seed=4)
    result = clipped.generate(PROMPT, seed=4)
    assert result.clipping_active
    assert [s.token_ids for s in result.samples] == [s.token_ids for s in baseline.samples]
    np.testing.assert_allclose([s.token_logprobs for s in result.samples],
                               [s.token_logprobs for s in baseline.samples], atol=1e-5)


def test_tight_thresholds_change_generation_without_corrupting_it(backend):
    clipped = clipping_backend(memory_bank_size=20, percentile=20)
    for seed in range(3):  # fill the bank with real LM-head features
        clipped.generate(PROMPT, seed=seed)
    assert clipped.clipper.bank.is_full()

    result = clipped.generate(PROMPT, seed=4)
    baseline = backend.generate(PROMPT, seed=4)
    assert clipped.clipper.clipped_features > 0
    assert result.reference.token_ids == baseline.reference.token_ids  # greedy is never clipped
    assert [s.token_logprobs for s in result.samples] != [s.token_logprobs for s in baseline.samples]
    vocab = clipped.model.config.vocab_size
    for sample in result.samples:
        assert len(sample.token_ids) == len(sample.token_logprobs) == len(sample.token_logsumexp)
        assert all(0 <= t < vocab for t in sample.token_ids)
        assert np.isfinite(sample.token_logprobs).all() and np.isfinite(sample.embedding).all()


def test_hook_runs_once_per_forward_pass_and_is_removed(backend):
    """With a KV cache, each decoding step feeds exactly one new position to the LM head."""
    calls = []
    clipper = FeatureClipper(MemoryBank(size=10_000))

    def recording(module, args):
        calls.append(args[0].shape[1])
        return clipper(module, args)

    lm_head = backend.model.get_output_embeddings()
    inputs = backend.tokenizer(PROMPT, return_tensors="pt")
    config = backend._generation_config(sample=True, num_sequences=3)
    handle = lm_head.register_forward_pre_hook(recording)
    clipper.is_prefill = True
    with torch.inference_mode():
        out = backend.model.generate(**inputs, generation_config=config)
    handle.remove()
    assert len(calls) == len(out.logits)
    assert all(length == 1 for length in calls[1:])
    assert len(clipper.bank) == 1 + 3 * (len(calls) - 1)

    with clipper.attached(backend.model):
        assert len(lm_head._forward_pre_hooks) == 1
    assert len(lm_head._forward_pre_hooks) == 0


def test_disabled_clipping_restores_the_baseline(backend):
    """Leaving the attached() context removes the hook: generations equal the plain model's."""
    clipped = clipping_backend(memory_bank_size=20, percentile=20)
    for seed in range(3):
        clipped.generate(PROMPT, seed=seed)
    clipped.clipper = None  # same loaded backend, clipping disabled
    assert [s.token_ids for s in clipped.generate(PROMPT, seed=4).samples] == \
        [s.token_ids for s in backend.generate(PROMPT, seed=4).samples]


def test_only_the_penultimate_layer_is_supported():
    with pytest.raises(ValueError, match="penultimate"):
        TransformersBackend(tiny_cfg(feature_clipping={"enabled": True, "layer": 5})).load()
