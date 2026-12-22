import warnings
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class Generation:
    """One decoded answer.

    token_logprobs holds log p(y_t | y_<t, x) of the tokens that were actually generated, under the
    model's own distribution (temperature 1, no top-k/top-p), up to and including the stop token.
    token_logsumexp holds logsumexp of the raw logits at the same steps; Energy needs only this
    value, so the full vocabulary logits are never kept.
    """

    text: str
    token_logprobs: list[float] = field(default_factory=list)
    token_logsumexp: list[float] = field(default_factory=list)
    token_ids: list[int] = field(default_factory=list)
    stopped: bool = True
    embedding: np.ndarray | None = None

    def to_dict(self) -> dict:
        """Serializable form; the embedding is stored separately as .npy."""
        d = asdict(self)
        d.pop("embedding")
        return d

    @classmethod
    def from_dict(cls, d: dict, embedding: np.ndarray | None = None) -> "Generation":
        return cls(**d, embedding=embedding)


@dataclass
class GenerationSet:
    prompt: str
    reference: Generation
    samples: list[Generation]
    clipping_active: bool = False


class Backend:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def generate(self, prompt: str, seed: int | None = None) -> GenerationSet:
        raise NotImplementedError


def pick_device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def model_load_kwargs(precision: str, device: str) -> dict:
    import torch

    if precision == "8bit":
        if device != "cuda":
            raise RuntimeError("precision '8bit' needs bitsandbytes on a CUDA GPU; use fp16 or fp32 on this machine")
        from transformers import BitsAndBytesConfig

        return {"quantization_config": BitsAndBytesConfig(load_in_8bit=True), "device_map": "auto"}
    dtypes = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    if precision not in dtypes:
        raise ValueError(f"Unknown precision '{precision}', expected one of {sorted(dtypes) + ['8bit']}")
    if device == "cpu" and precision != "fp32":
        warnings.warn(f"precision '{precision}' is slow or unsupported on CPU; loading in fp32 instead")
        precision = "fp32"
    if device == "cuda" and torch.cuda.device_count() > 1:
        # e.g. Kaggle's two 16 GB T4s: LLaMA-2-7B in fp16 (13.5 GB) plus the KV cache of K = 10 answers
        # does not fit on one, so its layers are spread over all GPUs. The computation is the same.
        return {"dtype": dtypes[precision], "device_map": "auto"}
    return {"dtype": dtypes[precision]}


def decoder_layers(model):
    """The list of transformer blocks, for the architectures this project uses."""
    for path in ("model.layers", "model.decoder.layers", "transformer.h"):
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        return obj
    raise ValueError(f"Cannot locate decoder layers in {type(model).__name__}")


def stop_token_ids(tokenizer, stop_strings: list[str], after_word: bool = True) -> list[int]:
    """Token ids that end an answer: EOS plus the token of each stop string.

    SentencePiece tokenizers encode '.' differently on its own ('▁.', 869 for LLaMA) and right after
    a word ('.', 29889). The official CoQA config stops on both (it adds 29889 by hand); the official
    TriviaQA config only on the first form, which keeps answers like "Sgt. Pepper" whole.
    """
    ids = {tokenizer.eos_token_id}
    for stop in stop_strings:
        for text in (stop, "a" + stop) if after_word else (stop,):
            token_id = tokenizer.encode(text, add_special_tokens=False)[-1]
            if tokenizer.decode([token_id]).strip() != stop.strip():
                raise ValueError(f"Stop string {stop!r} is not a single token for {tokenizer.name_or_path}")
            ids.add(token_id)
    return sorted(ids)


class FinishedRowGuard:
    """Logits processor for generate(): rows that already stopped cannot break sampling.

    After a row emits a stop token, generate() keeps running it on padding tokens and discards what it
    samples; nothing after the stop token is used (see answer_length). Those padded positions can still
    give NaN logits: in an 8-bit LLaMA-2 run padded with <unk>, one did, and torch.multinomial then
    aborted the CUDA context mid-run. Finished rows therefore get uniform scores. Rows still answering
    are left as they are, and NaN or +inf in one of them raises an error rather than being sampled from.
    transformers runs custom processors after the banned-word mask and before temperature/top-k/top-p.
    """

    def __init__(self, prompt_length: int, stop_ids: list[int]):
        self.prompt_length = prompt_length
        self.stop_ids = stop_ids

    def __call__(self, input_ids, scores):
        import torch

        generated = input_ids[:, self.prompt_length:]
        finished = torch.isin(generated, torch.tensor(self.stop_ids, device=generated.device)).any(dim=1)
        invalid = torch.isnan(scores).any(dim=1) | torch.isposinf(scores).any(dim=1) | ~torch.isfinite(scores).any(dim=1)
        broken = (invalid & ~finished).nonzero().flatten().tolist()
        if broken:
            raise FloatingPointError(f"Invalid logits (NaN, +inf or all -inf) at answer step {generated.shape[1] + 1} "
                                     f"of sequences {broken}, which had not stopped yet")
        return torch.where(finished[:, None], torch.zeros_like(scores), scores)


def answer_length(token_ids: list[int], stop_ids: list[int]) -> tuple[int, bool]:
    """Number of answer tokens before the first stop token, and whether a stop token was found."""
    stops = set(stop_ids)
    for position, token_id in enumerate(token_ids):
        if token_id in stops:
            return position, True
    return len(token_ids), False


@contextmanager
def capture_last_position(layer):
    """Record the output of `layer` at the last sequence position, once per forward pass.

    During generate() with a KV cache, forward pass 0 is the prefill (its last position is the last
    prompt token) and forward pass s >= 1 processes generated token s - 1.
    """
    states = []

    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        states.append(hidden[:, -1, :].detach())

    handle = layer.register_forward_hook(hook)
    try:
        yield states
    finally:
        handle.remove()


class TransformersBackend(Backend):
    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.model = None
        self.tokenizer = None
        self.clipper = None

    def load(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        m = self.cfg["model"]
        self.device = pick_device(m.get("device", "auto"))
        self.tokenizer = AutoTokenizer.from_pretrained(m["hf_id"])
        # Sequences that have stopped keep going through the model, fed the padding token, until the
        # last one stops: their tokens are discarded, but their logits are still sampled from and their
        # features still reach feature clipping's memory bank. meta-llama/Llama-2-7b-hf declares no
        # padding token, so EOS is used. Its byte-identical mirror NousResearch/Llama-2-7b-hf declares
        # <unk>, whose embedding is almost zero (norm 0.0004, median 1.1): fed to a stopped sequence in
        # fp16 it gave NaN logits, and one NaN row makes sampling fail for the whole batch. Both
        # therefore pad with EOS, which gives the mirror exactly the inputs of the original.
        if self.tokenizer.pad_token_id in (None, self.tokenizer.unk_token_id):
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        kwargs = model_load_kwargs(m["precision"], self.device)
        self.model = AutoModelForCausalLM.from_pretrained(m["hf_id"], **kwargs)
        if "device_map" not in kwargs:
            self.model.to(self.device)
        self.model.eval()
        # LLaMA-2's generation_config.json sets do_sample=true with its own temperature and top-p.
        # transformers 4.50-4.5x merges such checkpoint values into a passed config wherever ours equals
        # the library default (do_sample=False does), which turned the greedy reference into sampling
        # for checkpoints saved with transformers >= 4.50. Only the token ids are kept from it.
        self.model.generation_config = GenerationConfig(
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        actual_layers = len(decoder_layers(self.model))
        if m.get("num_layers") not in (None, actual_layers):
            raise ValueError(f"configs/models.yaml says {m['num_layers']} layers, {m['hf_id']} has {actual_layers}")
        self.num_layers = actual_layers
        self.embedding_layer = self.embedding_layer_index()

        dataset = self.cfg["dataset"]
        self.stop_ids = stop_token_ids(self.tokenizer, dataset.get("stop_strings", []),
                                       dataset.get("stop_after_word", True))
        self.bad_words_ids = [self.tokenizer.encode(w, add_special_tokens=False)
                              for w in dataset.get("banned_words", [])] or None

        fc = self.cfg.get("feature_clipping", {})
        if fc.get("enabled"):
            from .clipping import FeatureClipper, MemoryBank

            if fc.get("layer", "penultimate") != "penultimate":
                raise ValueError("Only feature clipping on the penultimate layer (input of the LM head) is implemented")
            self.clipper = FeatureClipper(MemoryBank(fc["memory_bank_size"], fc["percentile"]))
        return self

    def embedding_layer_index(self) -> int:
        """Index into Hugging Face's hidden_states tuple (0 = token embeddings, i = output of block i).

        The paper uses int(L/2); the official code takes hidden_states[len(hidden_states) // 2], which
        is the same index (16 for 32-layer LLaMA, plotted as "layer 17" when embeddings count as 1).
        """
        layer = self.cfg["eigenscore"]["embedding_layer"]
        num_layers = getattr(self, "num_layers", None) or self.cfg["model"]["num_layers"]
        index = num_layers // 2 if layer == "middle" else int(layer)
        if not 1 <= index <= num_layers:
            raise ValueError(f"embedding_layer {layer!r} gives index {index}, outside 1..{num_layers}")
        return index

    def _generation_config(self, sample: bool, num_sequences: int):
        """A complete decoding setup: every field that changes the output distribution is set here,
        so nothing depends on generation defaults (load() also discards the checkpoint's own)."""
        from transformers import GenerationConfig

        g = self.cfg["generation"]
        config = GenerationConfig(
            max_new_tokens=g["max_new_tokens"],
            do_sample=sample,
            num_beams=1,
            repetition_penalty=1.0,
            num_return_sequences=num_sequences,
            eos_token_id=self.stop_ids,
            pad_token_id=self.tokenizer.pad_token_id,
            bad_words_ids=self.bad_words_ids,
            return_dict_in_generate=True,
            output_logits=True,
        )
        if sample:
            config.temperature, config.top_p, config.top_k = g["temperature"], g["top_p"], g["top_k"]
        return config

    def _run_generate(self, inputs, config, clip: bool) -> list[Generation]:
        import torch
        from transformers import LogitsProcessorList

        prompt_length = inputs["input_ids"].shape[1]
        # hidden_states[i] is the output of block i - 1 in the module list
        layer = decoder_layers(self.model)[self.embedding_layer - 1]
        clipping = self.clipper.attached(self.model) if clip else nullcontext()
        guard = LogitsProcessorList([FinishedRowGuard(prompt_length, self.stop_ids)])
        with torch.inference_mode(), capture_last_position(layer) as states, clipping:
            out = self.model.generate(**inputs, generation_config=config, logits_processor=guard)

        new_tokens = out.sequences[:, prompt_length:]
        num_steps = len(out.logits)
        # On MPS (and compiled CUDA) transformers checks the stop condition one step late: it runs one
        # more forward pass and then drops its token. That pass comes last, so the first num_steps
        # captured states are the ones that belong to the returned tokens.
        if not 0 <= len(states) - num_steps <= 1 or new_tokens.shape[1] != num_steps:
            raise RuntimeError(f"Expected {num_steps} forward passes (+1 deferred), captured {len(states)}")
        states = states[:num_steps]

        logprobs, logsumexp = [], []
        for step, logits in enumerate(out.logits):
            logits = logits.float()
            lse = torch.logsumexp(logits, dim=-1)
            chosen = logits.gather(1, new_tokens[:, step:step + 1]).squeeze(1)
            logprobs.append(chosen - lse)
            logsumexp.append(lse)
        logprobs = torch.stack(logprobs, dim=1).cpu().numpy()
        logsumexp = torch.stack(logsumexp, dim=1).cpu().numpy()
        hidden = torch.stack(states, dim=1).float().cpu().numpy()  # [sequences, steps, d]

        generations = []
        for row, token_ids in enumerate(new_tokens.tolist()):
            n_answer, stopped = answer_length(token_ids, self.stop_ids)
            n_scored = n_answer + 1 if stopped else n_answer
            # The last answer token is the input of forward pass n_answer. A truncated answer never
            # gets its last token fed back, so the last available pass is used instead.
            embedding_step = min(n_answer, num_steps - 1)
            generations.append(Generation(
                text=self.tokenizer.decode(token_ids[:n_answer], skip_special_tokens=True).strip(),
                token_logprobs=logprobs[row, :n_scored].tolist(),
                token_logsumexp=logsumexp[row, :n_scored].tolist(),
                token_ids=token_ids[:n_scored],
                stopped=stopped,
                embedding=hidden[row, embedding_step],
            ))
        return generations

    def generate(self, prompt: str, seed: int | None = None) -> GenerationSet:
        """Greedy reference answer, then K sampled answers from the same prompt.

        Feature clipping, when enabled, is applied to the sampled answers only, so the greedy answer
        (and therefore the correctness label) is the same with and without clipping.
        """
        from transformers import set_seed

        if self.model is None:
            raise RuntimeError("Call load() before generate()")
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        reference = self._run_generate(inputs, self._generation_config(sample=False, num_sequences=1), clip=False)[0]

        set_seed(self.cfg["seed"] if seed is None else seed)
        k = self.cfg["generation"]["num_generations"]
        clip = self.clipper is not None
        clipping_active = clip and self.clipper.bank.is_full()
        samples = self._run_generate(inputs, self._generation_config(sample=True, num_sequences=k), clip=clip)
        return GenerationSet(prompt=prompt, reference=reference, samples=samples, clipping_active=clipping_active)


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

    def generate(self, prompt: str, seed: int | None = None) -> GenerationSet:
        g = self.cfg["generation"]
        seed = self.cfg["seed"] if seed is None else seed
        common = {"num_predict": g["max_new_tokens"], "seed": seed, "stop": ["\nQ:", "\n\n"]}
        reference = self._call(prompt, {**common, "temperature": 0})
        sampling = {**common, "temperature": g["temperature"], "top_p": g["top_p"], "top_k": g["top_k"]}
        samples = [self._call(prompt, {**sampling, "seed": seed + i})
                   for i in range(g["num_generations"])]
        return GenerationSet(prompt=prompt, reference=reference, samples=samples)


def make_backend(cfg: dict) -> Backend:
    return {"transformers": TransformersBackend, "ollama": OllamaBackend}[cfg["model"]["backend"]](cfg)
