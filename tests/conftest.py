"""Shared fixtures. The backend tests use a randomly initialised 2-layer LLaMA from the
hf-internal-testing organisation (a few MB, LLaMA tokenizer), so they need no gated access."""
import pytest

from scripts.backends import TransformersBackend
from scripts.config import deep_merge, load_run

TINY_LLAMA = "hf-internal-testing/tiny-random-LlamaForCausalLM"
TINY_SENTENCE_MODEL = "sentence-transformers-testing/stsb-bert-tiny-safetensors"
PROMPT = "The cat sat on the mat and looked at the bird. Q: Where did the cat sit? A:"


def tiny_cfg(**overrides) -> dict:
    cfg = load_run("00_smoke_tiny_coqa")
    cfg = deep_merge(cfg, {
        "model": {"hf_id": TINY_LLAMA, "num_layers": 2, "hidden_size": 16, "precision": "fp32", "device": "cpu"},
        "generation": {"num_generations": 4, "max_new_tokens": 8},
        "correctness": {"sentence_similarity_model": TINY_SENTENCE_MODEL},
    })
    return deep_merge(cfg, overrides)


@pytest.fixture(scope="session")
def backend():
    return TransformersBackend(tiny_cfg()).load()
