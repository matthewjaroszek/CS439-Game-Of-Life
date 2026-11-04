"""Run and batch configuration. Loaded from YAML (configs/*.yaml)."""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path


@dataclass(frozen=True)
class RunConfig:
    """Simulation settings. Anything that can change results belongs here, because config_id is a hash of it."""
    # Border / universe
    border_ratio: float = 2.0        # empty padding on EACH side, as a multiple of board size (2.0 -> 64 board in 320x320)
    growth_factor: float = 2.0       # universe side is multiplied by this when something gets near the edge
    edge_margin: int = 4             # expand when a live cell gets within this many cells of the edge (>= 2)
    max_border_ratio: float = 64.0   # give up (end_type = "growth") if padding would exceed this ratio
    # Time
    max_gens: int = 20000            # give up (end_type = "timeout") after this many generations
    analyze_every: int = 5           # segment + classify every N generations (also the settle_gen resolution)
    # Object detection
    merge_dist: int = 2              # live cells within this Chebyshev distance are one object (2 = one-cell gap)
    classify_gens: int = 64          # deep check: simulate a piece alone this long (= longest period detectable)
    quick_gens: int = 16             # quick check used on most analyses (covers periods up to 16)
    deep_every: int = 10             # run the deep check every N analyses (and whenever the board looks settled)
    max_obj_cells: int = 300         # pieces larger than this are "active" without simulating
    max_obj_span: int = 64           # pieces whose bounding box grows past this are "active"
    split_pseudo: bool = True        # split pseudo-objects (non-interacting pieces) into strict objects
    # Ships / ghosts
    release_margin: int = 4          # a ship is taken off the board once no other cell is within this distance
    ghost_margin: int = 3            # min distance used in ghost safety checks (must be >= 3 to be exact)
    # Extra features recorded for analysis
    record_pops: tuple = (10, 50, 100, 200)

    def __post_init__(self):
        if self.edge_margin < 2:
            raise ValueError("edge_margin must be >= 2")
        if self.ghost_margin < 3:
            raise ValueError("ghost_margin must be >= 3 for exact ghost re-insertion")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["record_pops"] = list(self.record_pops)
        return d

    @property
    def config_id(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha1(blob).hexdigest()[:12]

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Unknown run config keys: {sorted(unknown)}")
        d = dict(d)
        if "record_pops" in d:
            d["record_pops"] = tuple(d["record_pops"])
        return cls(**d)


@dataclass
class BatchConfig:
    """Which boards to run. Not part of config_id (it only decides which runs exist)."""
    name: str = "batch"
    out_dir: str = "data"
    sizes: list = field(default_factory=lambda: [16, 32, 64])
    densities: list = field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    seeds_per_combo: int = 20
    base_seed: int = 439
    workers: int = 0                 # 0 = use all CPU cores
    flush_every: int = 50            # write objects.csv every N finished runs

    @property
    def path(self) -> Path:
        return Path(self.out_dir) / self.name


def load_config(path: str | Path):
    """Load a YAML (or JSON) file with `run:` and `batch:` sections."""
    path = Path(path)
    text = path.read_text()
    if path.suffix in (".yaml", ".yml"):
        import yaml
        raw = yaml.safe_load(text) or {}
    else:
        raw = json.loads(text)
    return RunConfig.from_dict(raw.get("run", {})), BatchConfig(**raw.get("batch", {}))
