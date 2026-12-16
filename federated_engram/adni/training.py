"""Tokenize clinical chat records and score a fixed set of category completions."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..model import special_ids

CLIENTS = ("hospital", "research_center", "edge_device")
LABELS = ("Not elevated", "Elevated")


@dataclass(frozen=True)
class Example:
    prompt: list[int]
    label: int


def load_examples(model, path: Path, labels: tuple[str, ...] = LABELS) -> list[Example]:
    examples = []
    completion_length = max(map(len, completions(model, labels)))
    with path.open() as stream:
        for line in stream:
            system, user, assistant = json.loads(line)["messages"]
            if [m["role"] for m in (system, user, assistant)] != ["system", "user", "assistant"]:
                raise ValueError(f"Invalid message roles in {path}")
            prompt = model.tokenizer.apply_chat_template(
                [system, user], tokenize=True, add_generation_prompt=True, enable_thinking=False,
                return_dict=False,
            )
            label = labels.index(assistant["content"])
            if len(prompt) + completion_length > model.config.max_length:
                raise ValueError(f"Prompt exceeds context in {path}")
            examples.append(Example(prompt, label))
    return examples


def turn_end(model) -> int:
    """The token that closes an assistant turn in the backbone's own chat template.

    Qwen3 and Granite close turns with their end-of-sequence token, Phi-4 with <|end|>.
    Falls back to the end-of-sequence token when the template shows no special token there.
    """
    cached = getattr(model, "_turn_end", None)
    if cached is not None:
        return cached
    tokenizer, marker = model.tokenizer, "Zqxjv"
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": marker}],
        tokenize=False, enable_thinking=False)
    following = tokenizer.encode(text.split(marker, 1)[1], add_special_tokens=False) if marker in text else []
    token = following[0] if following and following[0] in special_ids(tokenizer) else tokenizer.eos_token_id
    model._turn_end = token
    return token


def completions(model, labels: tuple[str, ...] = LABELS) -> list[list[int]]:
    return [model.tokenizer.encode(label, add_special_tokens=False) + [turn_end(model)]
            for label in labels]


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
def predict_proba(model, examples: list[Example], batch_size: int,
                  labels: tuple[str, ...] = LABELS) -> tuple[np.ndarray, np.ndarray]:
    """Normalize the teacher-forced likelihood of every allowed completion per prompt."""
    targets = completions(model, labels)
    count = len(targets)
    unique = {}
    for example in examples:
        unique.setdefault(tuple(example.prompt), example)
    ordered = sorted(unique.values(), key=lambda row: len(row.prompt))
    output = {}
    for start in range(0, len(ordered), batch_size):
        batch = ordered[start:start + batch_size]
        losses, rows, _ = score_sequences(
            model, batch * count, [target for target in targets for _ in batch])
        scores = torch.zeros(count * len(batch), device=model.device).scatter_add_(0, rows, -losses)
        probabilities = scores.reshape(count, -1).softmax(0).T.cpu().numpy()
        output.update((tuple(row.prompt), probability)
                      for row, probability in zip(batch, probabilities, strict=True))
    matrix = np.stack([output[tuple(row.prompt)] for row in examples]) if examples else np.zeros((0, count))
    return matrix, np.asarray([row.label for row in examples], dtype=int)


def predict(model, examples: list[Example], batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Binary ADNI scores: the probability of the positive category."""
    probabilities, labels = predict_proba(model, examples, batch_size)
    return probabilities[:, 1], labels
