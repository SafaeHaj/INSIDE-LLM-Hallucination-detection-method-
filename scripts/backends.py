from dataclasses import dataclass, field

import numpy as np


@dataclass
class Generation:
    text: str
    token_logprobs: list[float] = field(default_factory=list)
    embedding: np.ndarray | None = None
    token_logits: np.ndarray | None = None


@dataclass
class GenerationSet:
    prompt: str
    reference: Generation
    samples: list[Generation]


class Backend:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def generate(self, prompt: str) -> GenerationSet:
        raise NotImplementedError


class TransformersBackend(Backend):
    def load(self):
        raise NotImplementedError("Load model and tokenizer from cfg['model'] with the configured precision")

    def embedding_layer_index(self) -> int:
        layer = self.cfg["eigenscore"]["embedding_layer"]
        return self.cfg["model"]["num_layers"] // 2 if layer == "middle" else int(layer)

    def generate(self, prompt: str) -> GenerationSet:
        raise NotImplementedError(
            "Greedy reference + K sampled answers; keep token logprobs, full logits "
            "and the last-token hidden state at embedding_layer_index()"
        )


class OllamaBackend(Backend):
    def _call(self, prompt: str, options: dict) -> Generation:
        import requests

        m = self.cfg["model"]
        response = requests.post(
            f"{m['host']}/api/generate",
            json={"model": m["ollama_tag"], "prompt": prompt, "raw": True, "stream": False,
                  "logprobs": True, "options": options},
            timeout=300,
        )
        response.raise_for_status()
        body = response.json()
        logprobs = [t["logprob"] for t in body.get("logprobs") or []]
        return Generation(text=body["response"].strip(), token_logprobs=logprobs)

    def generate(self, prompt: str) -> GenerationSet:
        g = self.cfg["generation"]
        common = {"num_predict": g["max_new_tokens"], "seed": self.cfg["seed"], "stop": ["\nQ:", "\n\n"]}
        reference = self._call(prompt, {**common, "temperature": 0})
        sampling = {**common, "temperature": g["temperature"], "top_p": g["top_p"], "top_k": g["top_k"]}
        samples = [self._call(prompt, {**sampling, "seed": self.cfg["seed"] + i})
                   for i in range(g["num_generations"])]
        return GenerationSet(prompt=prompt, reference=reference, samples=samples)


def make_backend(cfg: dict) -> Backend:
    return {"transformers": TransformersBackend, "ollama": OllamaBackend}[cfg["model"]["backend"]](cfg)
