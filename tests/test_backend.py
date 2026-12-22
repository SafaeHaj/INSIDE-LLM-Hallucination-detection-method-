import numpy as np
import pytest
import torch

from scripts.backends import (FinishedRowGuard, Generation, GenerationSet, TransformersBackend, answer_length,
                              decoder_layers, stop_token_ids)

from .conftest import PROMPT, tiny_cfg


def forward(backend, token_ids: list[int]):
    ids = torch.tensor([token_ids])
    with torch.inference_mode():
        return backend.model(ids, output_hidden_states=True)


def prompt_ids(backend) -> list[int]:
    return backend.tokenizer(PROMPT)["input_ids"]


def test_generate_returns_reference_and_k_samples(backend):
    gs = backend.generate(PROMPT, seed=1)
    assert isinstance(gs, GenerationSet)
    assert isinstance(gs.reference, Generation)
    assert len(gs.samples) == backend.cfg["generation"]["num_generations"]
    for g in [gs.reference, *gs.samples]:
        assert isinstance(g.text, str)
        assert len(g.token_logprobs) == len(g.token_logsumexp) == len(g.token_ids) > 0
        assert all(lp <= 0 for lp in g.token_logprobs)
        assert g.embedding.shape == (backend.model.config.hidden_size,)
        assert g.embedding.dtype == np.float32


def test_greedy_is_deterministic_and_sampling_follows_the_seed(backend):
    a, b, c = (backend.generate(PROMPT, seed=s) for s in (1, 1, 2))
    assert a.reference.token_ids == c.reference.token_ids
    assert [s.token_ids for s in a.samples] == [s.token_ids for s in b.samples]
    assert [s.token_ids for s in a.samples] != [s.token_ids for s in c.samples]


def test_token_logprobs_are_generated_token_probabilities(backend):
    """Recompute every answer with one forward pass over prompt + answer and compare."""
    gs = backend.generate(PROMPT, seed=3)
    prompt = prompt_ids(backend)
    for g in [gs.reference, *gs.samples]:
        logits = forward(backend, prompt + g.token_ids).logits[0, len(prompt) - 1:-1].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        expected = log_probs.gather(1, torch.tensor(g.token_ids)[:, None]).squeeze(1)
        np.testing.assert_allclose(g.token_logprobs, expected.numpy(), atol=1e-4)
        np.testing.assert_allclose(g.token_logsumexp, torch.logsumexp(logits, -1).numpy(), atol=1e-4)


def test_greedy_logprob_is_the_maximum_softmax_probability(backend):
    gs = backend.generate(PROMPT, seed=0)
    prompt = prompt_ids(backend)
    logits = forward(backend, prompt + gs.reference.token_ids).logits[0, len(prompt) - 1:-1]
    np.testing.assert_allclose(gs.reference.token_logprobs,
                               torch.log_softmax(logits.float(), -1).max(-1).values.numpy(), atol=1e-4)


def test_middle_layer_index_matches_the_paper():
    backend = TransformersBackend(tiny_cfg(model={"num_layers": 32}))
    assert backend.embedding_layer_index() == 16  # int(L/2) for 32-layer LLaMA-2-7B
    backend = TransformersBackend(tiny_cfg(model={"num_layers": 22}))
    assert backend.embedding_layer_index() == 11  # TinyLlama


def test_wrong_layer_count_in_config_is_rejected():
    with pytest.raises(ValueError, match="layers"):
        TransformersBackend(tiny_cfg(model={"num_layers": 7})).load()


def test_embedding_is_middle_layer_state_of_last_answer_token(backend, monkeypatch):
    """The embedding must equal hidden_states[L//2] at the last answer token (stop token excluded)."""
    prompt = prompt_ids(backend)
    greedy = backend.generate(PROMPT, seed=0).reference
    # Make the 4th greedy token a stop token, so the answer has exactly 3 tokens.
    stop = greedy.token_ids[3]
    monkeypatch.setattr(backend, "stop_ids", sorted({*backend.stop_ids, stop}))
    reference = backend.generate(PROMPT, seed=0).reference
    n_answer = reference.token_ids.index(stop)
    assert reference.stopped and len(reference.token_ids) == n_answer + 1

    hidden = forward(backend, prompt + reference.token_ids[:n_answer]).hidden_states
    middle = backend.embedding_layer_index()
    np.testing.assert_allclose(reference.embedding, hidden[middle][0, -1].numpy(), atol=1e-5)
    assert not np.allclose(reference.embedding, hidden[middle + 1][0, -1].numpy(), atol=1e-3)


def test_truncated_answer_uses_the_last_processed_token(backend):
    """A random model rarely emits a stop token: the answer runs to max_new_tokens."""
    reference = backend.generate(PROMPT, seed=0).reference
    assert not reference.stopped
    prompt = prompt_ids(backend)
    hidden = forward(backend, prompt + reference.token_ids[:-1]).hidden_states
    np.testing.assert_allclose(reference.embedding, hidden[backend.embedding_layer_index()][0, -1].numpy(), atol=1e-5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_deferred_stop_check_on_mps_keeps_embeddings_aligned(backend, monkeypatch):
    """transformers runs one discarded extra forward pass on MPS; it must not shift the embeddings."""
    mps = TransformersBackend(tiny_cfg(model={"device": "mps"})).load()
    stop = backend.generate(PROMPT, seed=0).reference.token_ids[3]
    for b in (mps, backend):
        monkeypatch.setattr(b, "stop_ids", sorted({*b.stop_ids, stop}))
    on_mps, on_cpu = mps.generate(PROMPT, seed=0).reference, backend.generate(PROMPT, seed=0).reference
    assert on_mps.token_ids == on_cpu.token_ids
    np.testing.assert_allclose(on_mps.embedding, on_cpu.embedding, atol=1e-4)


def test_hidden_state_hook_sits_on_the_right_block(backend):
    """decoder_layers()[i - 1] produces hidden_states[i]."""
    captured = {}
    index = backend.embedding_layer_index()
    layer = decoder_layers(backend.model)[index - 1]
    handle = layer.register_forward_hook(lambda m, a, out: captured.update(h=out[0] if isinstance(out, tuple) else out))
    out = forward(backend, prompt_ids(backend))
    handle.remove()
    torch.testing.assert_close(captured["h"], out.hidden_states[index])


def test_stop_tokens_for_the_llama_tokenizer(backend):
    # The official CoQA and TriviaQA stop sets for LLaMA (dataeval/coqa.py, dataeval/triviaqa.py)
    assert stop_token_ids(backend.tokenizer, [".", "\n"]) == [2, 13, 869, 29889]
    assert stop_token_ids(backend.tokenizer, ["\n", ",", "."], after_word=False) == [2, 13, 869, 1919]
    assert answer_length([5, 6, 13, 7], [2, 13]) == (2, True)
    assert answer_length([13], [13]) == (0, True)
    assert answer_length([5, 6], [13]) == (2, False)


def test_sampling_ignores_the_checkpoint_generation_defaults(backend):
    """generate() fills unset fields from model.generation_config; ours must all be set."""
    before = [s.token_ids for s in backend.generate(PROMPT, seed=5).samples]
    defaults = backend.model.generation_config
    saved = (defaults.temperature, defaults.top_k, defaults.top_p, defaults.repetition_penalty)
    defaults.temperature, defaults.top_k, defaults.top_p, defaults.repetition_penalty = 3.0, 2, 0.5, 2.0
    try:
        after = [s.token_ids for s in backend.generate(PROMPT, seed=5).samples]
    finally:
        defaults.temperature, defaults.top_k, defaults.top_p, defaults.repetition_penalty = saved
    assert before == after


def test_greedy_stays_greedy_with_a_sampling_checkpoint_config(backend, tmp_path):
    """A checkpoint saved with a recent transformers whose generation_config.json says do_sample=true
    (as LLaMA-2's does), e.g. a copy saved to Google Drive. transformers 4.50-4.5x would merge it into
    the greedy config if load() kept it."""
    from transformers import GenerationConfig

    backend.model.save_pretrained(tmp_path)
    backend.tokenizer.save_pretrained(tmp_path)
    GenerationConfig(do_sample=True, temperature=0.9, top_p=0.6, bos_token_id=1, eos_token_id=2).save_pretrained(tmp_path)
    local = TransformersBackend(tiny_cfg(model={"hf_id": str(tmp_path)})).load()
    assert not local.model.generation_config.do_sample

    prompt = prompt_ids(local)
    references = [local.generate(PROMPT, seed=seed).reference for seed in range(3)]
    assert all(r.token_ids == references[0].token_ids for r in references)
    with torch.inference_mode():
        logits = local.model(torch.tensor([prompt + references[0].token_ids])).logits[0, len(prompt) - 1:-1]
    assert logits.argmax(-1).tolist() == references[0].token_ids


def test_sampling_uses_the_configured_parameters(backend):
    config = backend._generation_config(sample=True, num_sequences=10)
    g = backend.cfg["generation"]
    assert (config.temperature, config.top_p, config.top_k) == (g["temperature"], g["top_p"], g["top_k"])
    assert config.num_return_sequences == 10 and config.do_sample
    assert not backend._generation_config(sample=False, num_sequences=1).do_sample


def test_banned_words_are_passed_as_token_sequences(backend):
    assert [660, 29901] in backend.bad_words_ids  # "Q:"


def test_generate_before_load_fails_clearly():
    with pytest.raises(RuntimeError, match="load"):
        TransformersBackend(tiny_cfg()).generate(PROMPT)


def test_8bit_needs_cuda():
    from scripts.backends import model_load_kwargs

    with pytest.raises(RuntimeError, match="CUDA"):
        model_load_kwargs("8bit", "cpu")


def test_fp16_is_spread_over_several_gpus_only_when_there_are_several(monkeypatch):
    from scripts.backends import model_load_kwargs

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert model_load_kwargs("fp16", "cuda") == {"dtype": torch.float16, "device_map": "auto"}
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert model_load_kwargs("fp16", "cuda") == {"dtype": torch.float16}


def test_finished_row_guard_neutralises_only_rows_that_stopped():
    guard = FinishedRowGuard(prompt_length=2, stop_ids=[2, 7])
    input_ids = torch.tensor([[5, 5, 9, 7, 0], [5, 5, 9, 9, 9]])  # row 0 stopped on 7 and is padded; row 1 is answering
    scores = torch.tensor([[float("nan")] * 4, [0.5, -float("inf"), 1.0, 2.0]])  # -inf: a banned word
    out = guard(input_ids, scores)
    assert torch.equal(out[0], torch.zeros(4))
    assert torch.equal(out[1], scores[1])


@pytest.mark.parametrize("bad", [[float("nan"), 0.0], [float("inf"), 0.0], [-float("inf"), -float("inf")]])
def test_finished_row_guard_refuses_invalid_logits_in_an_unfinished_answer(bad):
    guard = FinishedRowGuard(prompt_length=2, stop_ids=[2])
    with pytest.raises(FloatingPointError, match="had not stopped"):
        guard(torch.tensor([[5, 5, 9]]), torch.tensor([bad]))


def test_nan_logits_after_a_stop_token_neither_break_nor_change_sampling(monkeypatch):
    """Regression: the 8-bit LLaMA-2 CoQA run aborted at question 28 (CUDA assert in torch.multinomial)
    because a sampled answer that had already stopped, then fed padding tokens, produced NaN logits.
    Here every row that has stopped gets NaN logits on purpose (the tiny tokenizer also pads with <unk>)."""
    b = TransformersBackend(tiny_cfg(generation={"num_generations": 8, "max_new_tokens": 12})).load()
    first = b.generate(PROMPT, seed=3).samples[0].token_ids
    b.stop_ids = sorted({*b.stop_ids, first[1]})  # make some samples stop early while others go on
    clean = b.generate(PROMPT, seed=3)
    lengths = [len(s.token_ids) for s in clean.samples]
    assert any(s.stopped and len(s.token_ids) < max(lengths) for s in clean.samples)

    stops = torch.tensor(b.stop_ids)
    fed, poisoned_rows = [], []  # fed: the token each row received at every decoding step so far

    def remember(module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids.shape[1] != 1:  # a prompt pass starts a new generate() call
            fed.clear()
        else:
            fed.append(ids)

    def poison(module, args, output):
        if not fed:
            return output
        finished = torch.isin(torch.cat(fed, dim=1), stops).any(dim=1)  # rows that already emitted a stop token
        poisoned_rows.append(int(finished.sum()))
        output = output.clone()
        output[finished] = float("nan")
        return output

    hooks = [b.model.register_forward_pre_hook(remember, with_kwargs=True),
             b.model.get_output_embeddings().register_forward_hook(poison)]
    try:
        poisoned = b.generate(PROMPT, seed=3)
        assert sum(poisoned_rows) > 0
        with monkeypatch.context() as m:
            m.setattr(FinishedRowGuard, "__call__", lambda self, input_ids, scores: scores)
            with pytest.raises(RuntimeError):  # what happened on Colab, raised on CPU instead of a CUDA assert
                b.generate(PROMPT, seed=3)
    finally:
        for h in hooks:
            h.remove()

    for c, p in zip([clean.reference, *clean.samples], [poisoned.reference, *poisoned.samples]):
        assert (p.text, p.token_ids, p.token_logprobs, p.token_logsumexp, p.stopped) == \
               (c.text, c.token_ids, c.token_logprobs, c.token_logsumexp, c.stopped)
        assert np.array_equal(p.embedding, c.embedding)
