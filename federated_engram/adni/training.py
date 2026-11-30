"""Tokenize the approved ADNI chat schema without exposing assistant targets."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

CLIENTS = ("hospital", "research_center", "edge_device")
LABELS = ("Not elevated", "Elevated")


@dataclass(frozen=True)
class Example:
    prompt: list[int]
    label: int


def load_examples(model, path: Path) -> list[Example]:
    examples = []
    completion_length = max(map(len, completions(model)))
    with path.open() as stream:
        for line in stream:
            system, user, assistant = json.loads(line)["messages"]
            if [m["role"] for m in (system, user, assistant)] != ["system", "user", "assistant"]:
                raise ValueError(f"Invalid ADNI message roles in {path}")
            prompt = model.tokenizer.apply_chat_template(
                [system, user], tokenize=True, add_generation_prompt=True, enable_thinking=False,
                return_dict=False,
            )
            label = LABELS.index(assistant["content"])
            if len(prompt) + completion_length > model.config.max_length:
                raise ValueError(f"ADNI prompt exceeds context in {path}")
            examples.append(Example(prompt, label))
    return examples


def completions(model) -> list[list[int]]:
    return [model.tokenizer.encode(label, add_special_tokens=False) + [model.tokenizer.eos_token_id]
            for label in LABELS]


def score_sequences(model, examples: list[Example], targets: list[list[int]]):
    sequences = [row.prompt + target[:-1] for row, target in zip(examples, targets, strict=True)]
    rows, positions, token_ids = [], [], []
    for row, (example, target) in enumerate(zip(examples, targets, strict=True)):
        rows.extend([row] * len(target))
        positions.extend(range(len(example.prompt) - 1, len(example.prompt) - 1 + len(target)))
        token_ids.extend(target)
    select = tuple(torch.tensor(indices, device=model.device) for indices in (rows, positions))
    ids, mask, indexes = model.batch(sequences)
    logits = model(ids, mask, indexes, positions=select).float()
    losses = F.cross_entropy(logits, torch.tensor(token_ids, device=model.device), reduction="none")
    return losses, select[0], indexes


def train_loss(model, examples: list[Example], targets: list[list[int]]):
    losses, _, indexes = score_sequences(model, examples, [targets[row.label] for row in examples])
    return losses.sum() / len(examples), indexes


@torch.inference_mode()
def predict(model, examples: list[Example], batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    targets = completions(model)
    unique = {}
    for example in examples:
        unique.setdefault(tuple(example.prompt), example)
    ordered = sorted(unique.values(), key=lambda row: len(row.prompt))
    output = {}
    for start in range(0, len(ordered), batch_size):
        batch = ordered[start:start + batch_size]
        losses, rows, _ = score_sequences(model, batch * 2, [targets[0]] * len(batch) + [targets[1]] * len(batch))
        scores = torch.zeros(2 * len(batch), device=model.device).scatter_add_(0, rows, -losses)
        probabilities = scores.reshape(2, -1).softmax(0)[1].cpu().tolist()
        output.update((tuple(row.prompt), probability)
                      for row, probability in zip(batch, probabilities, strict=True))
    return np.asarray([output[tuple(row.prompt)] for row in examples]), np.asarray([row.label for row in examples])
