"""Atomic writes for shared and site-local artifacts."""

import json
import os
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np


@contextmanager
def atomic_write(path: Path, mode: str = "wb"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode, dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def save_shared(path, model_config, rows, round_number, sites=None):
    """Save the shared table; sites lists each site's backbone configuration when known."""
    with atomic_write(path) as stream:
        np.savez(stream, rows=rows, config=json.dumps(asdict(model_config)), round=round_number,
                 sites=json.dumps(sites or []))


def load_private(path, model):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"] != asdict(model.config):
        raise ValueError("Site checkpoint belongs to a different model configuration")
    missing, extra = model.memory.load_state_dict(state["memory"], strict=False)
    if missing != ["shared"] or extra:
        raise ValueError("Invalid private checkpoint")


def save_private(path, model):
    import torch

    with atomic_write(path) as stream:
        torch.save({
            "config": asdict(model.config),
            "memory": {
                key: value.cpu() for key, value in model.memory.state_dict().items()
                if key != "shared"
            },
        }, stream)
