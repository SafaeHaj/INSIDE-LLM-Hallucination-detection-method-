"""Test-time feature clipping (INSIDE, Sec. 3.2, Eq. 8).

The paper clips "the feature of the hidden embeddings in the penultimate layer", with thresholds set
per neuron to the bottom and top p-th percentiles (p = 0.2, i.e. 0.2 %) of a memory bank holding the
last N = 3000 token embeddings. The official repository does not include this part, so two choices
are ours:

- "Penultimate layer" is read as in the OOD work the paper builds on (ReAct, Sun et al. 2021): the
  feature vector that enters the final linear classifier, i.e. the input of the LM head. Clipping it
  changes the next-token distribution and therefore the sampled answers, which is what Table 2 needs
  for LN-Entropy + FC and Lexical Similarity + FC to differ from the baselines.
- Clipping starts once the bank is full. Before that, a percentile over a handful of tokens would be
  little more than their min and max and would clip almost every feature.
"""
from contextlib import contextmanager

import torch


def linear_percentile(values: torch.Tensor, q: float) -> torch.Tensor:
    """Per-column q-th percentile (q in [0, 100]) with linear interpolation, like np.percentile."""
    n = values.shape[0]
    ordered = torch.sort(values, dim=0).values
    position = q / 100 * (n - 1)
    lower = int(position)
    upper = min(lower + 1, n - 1)
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


class MemoryBank:
    """FIFO buffer of the most recent `size` token feature vectors."""

    def __init__(self, size: int = 3000, percentile: float = 0.2):
        if not 0 < percentile < 50:
            raise ValueError("percentile is in percent and must be in (0, 50), e.g. 0.2 for 0.2 %")
        self.size = size
        self.percentile = percentile
        self.buffer: torch.Tensor | None = None
        self.next_slot = 0
        self.count = 0

    def push(self, token_features: torch.Tensor) -> None:
        rows = token_features.detach().reshape(-1, token_features.shape[-1]).float()[-self.size:]
        if self.buffer is None:
            self.buffer = torch.empty(self.size, rows.shape[1], device=rows.device)
        slots = (self.next_slot + torch.arange(len(rows), device=rows.device)) % self.size
        self.buffer[slots] = rows
        self.next_slot = (self.next_slot + len(rows)) % self.size
        self.count = min(self.count + len(rows), self.size)

    def __len__(self) -> int:
        return self.count

    def is_full(self) -> bool:
        return self.count == self.size

    def contents(self) -> torch.Tensor:
        """Stored rows, oldest first."""
        if self.buffer is None:
            raise RuntimeError("The memory bank is empty")
        if not self.is_full():
            return self.buffer[:self.count]
        return torch.roll(self.buffer, -self.next_slot, dims=0)

    def thresholds(self) -> tuple[torch.Tensor, torch.Tensor]:
        bank = self.contents()
        return linear_percentile(bank, self.percentile), linear_percentile(bank, 100 - self.percentile)


def feature_clip(h: torch.Tensor, h_min: torch.Tensor, h_max: torch.Tensor) -> torch.Tensor:
    """Eq. 8: h_min below the range, h_max above it, unchanged inside."""
    return torch.minimum(torch.maximum(h, h_min), h_max)


class FeatureClipper:
    """Forward pre-hook on the LM head that feeds the memory bank and clips its input.

    The bank receives the feature of the last position of every forward pass, i.e. one vector per
    sequence per decoding step: exactly the tokens whose next-token distribution is used. All sampled
    sequences of a question share the prompt, so at prefill only one copy is pushed.

    With a KV cache each forward pass sees only the new token, and the cache stores keys and values
    of the decoder blocks, which are upstream of the LM head. A clipped feature therefore never comes
    back through the cache and is never clipped twice.

    On MPS, transformers runs one extra forward pass at the end of each generate() call and discards
    its token; that pass also pushes one row per sequence into the bank. CUDA (the target for the
    LLaMA-2 runs) does not do this unless the model is compiled.
    """

    def __init__(self, bank: MemoryBank):
        self.bank = bank
        self.is_prefill = True
        self.clipped_features = 0
        self.seen_features = 0

    def __call__(self, module, args):
        hidden = args[0]
        last = hidden[:, -1, :]
        self.bank.push(last[:1] if self.is_prefill else last)
        self.is_prefill = False
        if not self.bank.is_full():
            return None
        low, high = self.bank.thresholds()
        clipped = feature_clip(hidden.float(), low, high)
        self.clipped_features += int((clipped != hidden.float())[:, -1, :].sum())
        self.seen_features += last.numel()
        return (clipped.to(hidden.dtype), *args[1:])

    @contextmanager
    def attached(self, model):
        """Clip during one generate() call; the hook is removed afterwards."""
        self.is_prefill = True
        handle = model.get_output_embeddings().register_forward_pre_hook(self)
        try:
            yield self
        finally:
            handle.remove()
