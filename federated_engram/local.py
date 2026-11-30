"""Site-local checkpoint loading, private adaptation, and held-out evaluation."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from .checkpoints import load_private, save_private
from .config import Environment, MemoryConfig, run_directory
from .data import load_records
from .model import QwenEngram
from .screening import risk_score, target_loss


def load_site(env, run, site, allow_new=False):
    if site < 0:
        raise ValueError("Site must be nonnegative")
    directory = run_directory(env, run)
    with np.load(directory / "shared.npz", allow_pickle=False) as checkpoint:
        spec = MemoryConfig(**json.loads(checkpoint["config"].item()))
        shared = checkpoint["rows"]
    if shared.shape != spec.shape or not np.isfinite(shared).all():
        raise ValueError("Invalid shared checkpoint")
    private = directory / f"site-{site}.pt"
    if not allow_new and not private.is_file():
        raise FileNotFoundError(f"No trained private memory for site {site}")
    model = QwenEngram(spec, env.device)
    if private.is_file():
        load_private(private, model)
    with torch.no_grad():
        model.memory.shared.copy_(torch.from_numpy(shared))
    return model.eval(), private


def report(scores, labels, threshold):
    predictions = scores >= threshold
    positives = labels == 1
    negatives = ~positives
    if not positives.any() or not negatives.any():
        raise ValueError("Evaluation requires both classes")
    tp = int(np.count_nonzero(predictions & positives))
    fp = int(np.count_nonzero(predictions & negatives))
    tn = int(np.count_nonzero(~predictions & negatives))
    fn = int(np.count_nonzero(~predictions & positives))
    sensitivity = tp / (tp + fn)
    specificity = (~predictions[negatives]).mean()
    negative_scores = np.sort(scores[negatives])
    left = np.searchsorted(negative_scores, scores[positives], side="left")
    right = np.searchsorted(negative_scores, scores[positives], side="right")
    return {
        "threshold": float(threshold),
        "records": len(labels),
        "auroc": float((left + right).mean() / (2 * len(negative_scores))),
        "accuracy": (tp + tn) / len(labels),
        "recall": sensitivity,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "sensitivity": sensitivity,
        "specificity": float(specificity),
        "balanced_accuracy": float((sensitivity + specificity) / 2),
        "brier": float(np.square(scores - labels).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("personalize", "validate", "test"))
    parser.add_argument("records", type=Path)
    parser.add_argument("--run", default="pilot")
    parser.add_argument("--site", type=int, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    if args.mode == "test" and (
        args.threshold is None or not 0 <= args.threshold <= 1
    ):
        parser.error("Test evaluation requires a threshold in [0, 1] selected on validation")
    records = load_records(args.records)
    if not records or args.steps < 1:
        parser.error("Records and a positive step count are required")
    model, private = load_site(
        Environment.load(), args.run, args.site, allow_new=args.mode == "personalize"
    )
    if args.mode == "personalize":
        model.memory.shared.requires_grad_(False)
        optimizer = torch.optim.Adam(
            [parameter for parameter in model.memory.parameters() if parameter.requires_grad],
            lr=0.002,
        )
        rng = random.Random(42)
        for _ in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            loss, _ = target_loss(model, [rng.choice(records)])
            if not loss.isfinite():
                raise ValueError("Non-finite personalization loss")
            loss.backward()
            optimizer.step()
        save_private(private, model)
        return
    scores = np.array([risk_score(model, row.text) for row in records])
    labels = np.array([row.label for row in records])
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite evaluation scores")
    if args.mode == "validate":
        candidates = np.unique(np.r_[0.0, scores, 1.0])
        threshold = max(
            candidates, key=lambda candidate: (
                report(scores, labels, candidate)["balanced_accuracy"],
                -abs(candidate - 0.5),
            ),
        )
    else:
        threshold = args.threshold
    print(json.dumps(report(scores, labels, threshold), indent=2))


if __name__ == "__main__":
    main()
