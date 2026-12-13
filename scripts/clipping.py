from collections import deque

import numpy as np


class MemoryBank:
    def __init__(self, size: int = 3000, percentile: float = 0.2):
        self.buffer = deque(maxlen=size)
        self.percentile = percentile

    def push(self, token_features: np.ndarray) -> None:
        for row in np.atleast_2d(token_features):
            self.buffer.append(np.asarray(row, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.buffer)

    def thresholds(self) -> tuple[np.ndarray, np.ndarray]:
        bank = np.stack(self.buffer)
        return (np.percentile(bank, self.percentile, axis=0),
                np.percentile(bank, 100 - self.percentile, axis=0))


def feature_clip(h: np.ndarray, h_min: np.ndarray, h_max: np.ndarray) -> np.ndarray:
    return np.clip(h, h_min, h_max)


def register_clipping_hook(model, layer_index: int, bank: MemoryBank):
    raise NotImplementedError(
        "Forward hook on the penultimate decoder layer: push activations into the bank, "
        "then clip with bank.thresholds()"
    )
