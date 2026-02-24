from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def make_rng(seed: int) -> np.random.Generator:
    """Create a numpy random generator with a fixed seed."""
    return np.random.default_rng(int(seed))


def argmax_random_tie(values: np.ndarray, rng: np.random.Generator) -> int:
    """Argmax with random tie-breaking."""
    maxv = np.max(values)
    idx = np.flatnonzero(np.isclose(values, maxv))
    if idx.size == 1:
        return int(idx[0])
    return int(rng.choice(idx))


def clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)
