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


def run_directory(env: Environment, name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Run names may contain only letters, digits, '_' and '-'")
    return env.artifacts / name
