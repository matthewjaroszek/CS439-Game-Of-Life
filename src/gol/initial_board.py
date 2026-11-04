"""Random starting boards (soups)."""
from __future__ import annotations
import base64
import hashlib
from dataclasses import dataclass, field

import numpy as np

FIELDS = ["board_id", "size", "density", "seed", "init_pop", "realized_density", "cells_hash", "cells_b64"]


def derive_seed(base_seed: int, size: int, density: float, index: int) -> int:
    """Deterministic, well-mixed seed for the index-th board of a (size, density) combo."""
    ss = np.random.SeedSequence([base_seed, size, int(round(density * 1_000_000)), index])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


@dataclass
class InitialBoard:
    size: int
    density: float
    seed: int
    cells: np.ndarray = field(default=None, repr=False)   # optional: pass cells directly (custom patterns)

    def __post_init__(self):
        if self.cells is None:
            rng = np.random.default_rng(self.seed)
            self.cells = (rng.random((self.size, self.size)) < self.density).astype(np.uint8)
        else:
            self.cells = np.asarray(self.cells, dtype=np.uint8)
            self.size = max(self.cells.shape)

    @classmethod
    def from_pattern(cls, cells: np.ndarray, label_seed: int = -1) -> "InitialBoard":
        """Wrap a hand-made pattern (e.g. from parse_rle) so it can be run like a soup."""
        n = max(cells.shape)
        sq = np.zeros((n, n), np.uint8)
        sq[:cells.shape[0], :cells.shape[1]] = cells
        return cls(size=n, density=float(cells.mean()), seed=label_seed, cells=sq)

    # ---- identifiers ----
    @property
    def board_id(self) -> str:
        if self.seed >= 0:
            key = f"{self.size}|{self.density:.6f}|{self.seed}"
        else:
            key = "pattern|" + self.cells_hash
        return hashlib.sha1(key.encode()).hexdigest()[:16]

    @property
    def packed(self) -> bytes:
        return np.packbits(self.cells.reshape(-1)).tobytes()

    @property
    def cells_b64(self) -> str:
        return base64.b64encode(self.packed).decode()

    @property
    def cells_hash(self) -> str:
        return hashlib.sha1(self.packed).hexdigest()[:16]

    @property
    def init_pop(self) -> int:
        return int(self.cells.sum())

    @staticmethod
    def decode_cells(cells_b64: str, size: int) -> np.ndarray:
        """Turn the cells_b64 column back into an n x n uint8 array."""
        bits = np.unpackbits(np.frombuffer(base64.b64decode(cells_b64), dtype=np.uint8))
        return bits[: size * size].reshape(size, size)

    # ---- output ----
    def to_row(self) -> dict:
        return {
            "board_id": self.board_id, "size": self.size, "density": self.density, "seed": self.seed,
            "init_pop": self.init_pop, "realized_density": round(self.init_pop / self.size ** 2, 6),
            "cells_hash": self.cells_hash, "cells_b64": self.cells_b64,
        }

    def write(self, table) -> None:
        table.append(self.to_row())
