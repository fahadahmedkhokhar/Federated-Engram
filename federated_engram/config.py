"""Federation settings and node-local environment configuration."""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv


@dataclass(frozen=True)
class Environment:
    data: Path
    artifacts: Path
    device: str

    @classmethod
    def load(cls) -> "Environment":
        load_dotenv()
        return cls(
            Path(os.getenv("ENGRAM_DATA_DIR", "data")),
            Path(os.getenv("ENGRAM_ARTIFACT_DIR", "artifacts")),
            os.getenv("ENGRAM_DEVICE", "cpu"),
        )


@dataclass(frozen=True)
class MemoryConfig:
    model_id: str
    revision: str
    layer: int
    rows: int
    width: int
    max_length: int

    def __post_init__(self) -> None:
        if self.layer < 0 or min(self.rows, self.width) < 1 or self.max_length < 64:
            raise ValueError("Invalid layer, memory dimensions, or context length")

    @classmethod
    def from_run(cls, values: Mapping) -> "MemoryConfig":
        return cls(*(values[key] for key in (
            "model-id", "revision", "layer", "rows", "width", "max-length"
        )))

    @property
    def shape(self) -> tuple[int, int, int]:
        return (4, self.rows, self.width)


# Per-site frozen backbones (model id, pinned revision, Engram insertion layer). Sites map to
# profile entries by index, cycling when a federation has more sites than entries. Layers sit at
# about 70% of each decoder's depth. The shared table is backbone-independent; each site's
# private key and value projections map it into that backbone's hidden size.
MODEL_PROFILES = {
    "mixed": (
        ("microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083", 23),
        ("ibm-granite/granite-3.3-2b-instruct", "707f574c62054322f6b5b04b6d075f0a8f05e0f0", 28),
        ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", 20),
    ),
}


def site_config(values: Mapping, site: int) -> MemoryConfig:
    """The backbone a site trains with: the run's model, or its entry in a model profile."""
    profile = values.get("model-profile", "homogeneous")
    if profile == "homogeneous":
        return MemoryConfig.from_run(values)
    if profile not in MODEL_PROFILES:
        raise ValueError(f"Unknown model profile {profile!r}")
    model_id, revision, layer = MODEL_PROFILES[profile][site % len(MODEL_PROFILES[profile])]
    return MemoryConfig(model_id, revision, layer, values["rows"], values["width"], values["max-length"])


def run_directory(env: Environment, name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Run names may contain only letters, digits, '_' and '-'")
    return env.artifacts / name
