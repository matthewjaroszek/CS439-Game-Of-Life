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
    """Which boards to run. Not part of config_id (it only decides which runs exist).

    total_runs is a TARGET for the whole folder (per config_id), not "run this many more": re-running the same
    config resumes, raising it adds more. Runs per size are proportional to size ** size_weight, then split
    evenly across densities. Seeds count up per size (shared across densities) from seed_start.
    """
    name: str = "batch"
    out_dir: str = "data"
    total_runs: int = 360
    sizes: list = field(default_factory=lambda: [16, 32, 64])
    densities: list = field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    size_weight: float = 1.0         # 0 = same runs per size, 1 = proportional to side, 2 = proportional to area
    min_per_density: int = 1         # every (size, density) gets at least this many runs
    size_range: list | None = None   # [min, max]: random mode, each board's size drawn uniformly (inclusive)
    density_range: list | None = None  # [min, max]: random mode, each board's density drawn uniformly
    sample_seed: int = 439           # random mode: seeds the draws of size and density (not the boards)
    seed_start: int = 1              # first seed for every size (give each machine its own range, e.g. 1_000_001)
    workers: int = 0                 # 0 = use all CPU cores
    flush_every: int = 50            # print progress / update config_<id>.json every N finished runs

    def __post_init__(self):
        if (self.size_range is None) != (self.density_range is None):
            raise ValueError("random mode needs both size_range and density_range")
        if self.random_mode:
            lo, hi = (int(v) for v in self.size_range)
            dlo, dhi = (round(float(v), 6) for v in self.density_range)
            if not (1 <= lo <= hi) or not (0 < dlo <= dhi <= 1):
                raise ValueError("size_range needs 1 <= min <= max, density_range needs 0 < min <= max <= 1")
            self.size_range, self.density_range = [lo, hi], [dlo, dhi]
            self.sizes = list(range(lo, hi + 1))
        self.sizes = [int(s) for s in self.sizes]
        self.densities = [round(float(d), 6) for d in self.densities]
        if len(set(self.sizes)) != len(self.sizes) or len(set(self.densities)) != len(self.densities):
            raise ValueError("sizes and densities must not contain duplicates")
        if not self.sizes or not self.densities:
            raise ValueError("need at least one size and one density")
        if any(s < 1 for s in self.sizes) or any(not 0 < d <= 1 for d in self.densities):
            raise ValueError("sizes must be >= 1 and densities in (0, 1]")
        if self.total_runs < 0 or self.min_per_density < 0 or self.seed_start < 0:
            raise ValueError("total_runs, min_per_density and seed_start must be >= 0")

    @property
    def random_mode(self) -> bool:
        return self.size_range is not None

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
