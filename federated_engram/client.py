"""Flower clients with node-local records and private Engram parameters."""

import json
import math
import random

import numpy as np
import torch
from flwr.client import ClientApp, NumPyClient
from flwr.client.mod import secaggplus_mod

from .checkpoints import atomic_write, load_private, save_private
from .config import Environment, run_directory, site_config
from .data import load_records
from .model import QwenEngram
from .screening import target_loss
from .transport import UpdateGate


class ScreeningClient(NumPyClient):
    def __init__(self, context):
        self.config = context.run_config
        self.env = Environment.load()
        self.site = int(context.node_config.get("partition-id", 0))
        self.role = context.node_config.get("role", "hospital" if self.site % 2 == 0 else "research")
        if self.site < 0 or self.role not in {"hospital", "research", "edge"}:
            raise ValueError("Invalid site or client role")
        self.directory = run_directory(self.env, self.config["run-name"])
        self.spec = site_config(self.config, self.site)
        self.gate = UpdateGate.from_run(self.config)
        self.checkpoint = self.directory / f"site-{self.site}.pt"

    def fit(self, parameters, config):
        shared, = parameters
        if shared.shape != self.spec.shape or not torch.from_numpy(shared).isfinite().all():
            raise ValueError("Invalid broadcast table")
        kind = self.config.get("dataset-kind", "speech")
        if kind not in {"speech", "adni", "nacc"}:
            raise ValueError("Unknown dataset kind")
        # Tabular clinical kinds share batching, checkpointing and response scoring.
        adni = kind in {"adni", "nacc"}
        if self.role == "edge" and not adni:
            shape = (*self.spec.shape[:-1], self.spec.width + 1)
            return [np.zeros(shape, dtype=np.float32)], 1, {}

        steps, batch_size = self.config["local-steps"], self.config["batch-size"]
        mu_role = "center" if kind == "nacc" else "edge" if adni and self.site == 2 else self.role
        rate, mu = self.config["learning-rate"], self.config[f"{mu_role}-mu"]
        if min(steps, batch_size) < 1 or not math.isfinite(rate) or rate <= 0:
            raise ValueError("Invalid local steps, batch size, or learning rate")
        if not math.isfinite(mu) or mu < 0:
            raise ValueError("Invalid FedProx coefficient")

        if adni:
            torch.manual_seed(42 + self.site)
        model = QwenEngram(self.spec, self.env.device, mixed_precision=adni)
        if adni:
            from .adni.training import CLIENTS, LABELS, completions, load_examples, train_loss

            names, labels = CLIENTS, LABELS
            if kind == "nacc":
                manifest = json.loads((self.env.data / "clients.json").read_text())
                names, labels = manifest["clients"], tuple(manifest["labels"])
            if self.site >= len(names):
                raise ValueError("More federation nodes than prepared clients")
            records = load_examples(model, self.env.data / names[self.site] / "train.jsonl", labels)
            targets = completions(model, labels)
        else:
            records = load_records(self.env.data / f"site-{self.site}" / "train.jsonl")
        if not 1 <= len(records) <= self.gate.max_examples:
            raise ValueError("A training site's records must fit the configured example bound")
        memory = model.memory
        if self.checkpoint.exists():
            load_private(self.checkpoint, model)
        reference = torch.from_numpy(shared).to(memory.shared)
        with torch.no_grad():
            memory.shared.copy_(reference)
        active = torch.zeros(shared.shape[:-1], dtype=torch.bool, device=model.device)
        optimizer = torch.optim.Adam(memory.parameters(), lr=rate)
        rng = random.Random((int(config["server-round"]) << 32) + self.site)
        if adni:
            shuffled = rng.sample(records, len(records))
            # Randomize within length bands to reduce right padding.
            batches = []
            band_size = batch_size * 8
            for start in range(0, len(shuffled), band_size):
                band = sorted(shuffled[start:start + band_size], key=lambda row: len(row.prompt))
                batches.extend(band[i:i + batch_size] for i in range(0, len(band), batch_size))
            rng.shuffle(batches)
        else:
            batches = [rng.sample(records, min(batch_size, len(records))) for _ in range(steps)]
        seen = 0
        total_loss = torch.zeros((), device=model.device)
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            loss, indexes = train_loss(model, batch, targets) if adni else target_loss(model, batch)
            seen += len(batch)
            total_loss += loss.detach() * len(batch)
            for slot in range(active.size(0)):
                rows = indexes[..., slot]
                active[slot, rows[rows >= 0]] = True
            proximal = (memory.shared[active] - reference[active]).square().sum()
            objective = loss + (mu / 2) * proximal
            if not objective.isfinite():
                raise ValueError("Non-finite local objective")
            objective.backward()
            optimizer.step()

        delta = (memory.shared.detach() - reference).cpu().numpy()
        packed = self.gate.pack(delta, active.cpu().numpy(), len(records))
        save_private(self.checkpoint, model)
        if adni:
            if seen != len(records):
                raise ValueError("Round did not process the full client shard")
            round_dir = self.directory / f"round-{config['server-round']:02d}"
            save_private(round_dir / self.checkpoint.name, model)
            with atomic_write(round_dir / f"site-{self.site}-training.json", "w") as stream:
                json.dump({"visits": seen, "batches": len(batches), "mean_response_loss": total_loss.item() / seen}, stream)
        # The actual sample weights travel inside the masked payload.
        return [packed], 1, {}


def client_fn(context):
    return ScreeningClient(context).to_client()


app = ClientApp(client_fn=client_fn, mods=[secaggplus_mod])
