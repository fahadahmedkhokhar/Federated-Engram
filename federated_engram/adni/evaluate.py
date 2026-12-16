"""Evaluate an ADNI federation using validation-only round metrics and final test metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve,
)

from ..checkpoints import load_private
from ..config import Environment, MemoryConfig, run_directory
from ..model import QwenEngram
from .training import CLIENTS, load_examples, predict

CLASSIFICATION = ("accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy")
RANKING = ("auroc", "auprc", "brier")


def threshold_from_validation(scores: np.ndarray, labels: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    balanced = (tpr + 1 - fpr) / 2
    candidates = np.flatnonzero(np.isclose(balanced, balanced.max(), rtol=0, atol=1e-12))
    thresholds = np.minimum(thresholds, np.nextafter(1.0, 2.0))
    index = min(candidates, key=lambda i: (abs(thresholds[i] - 0.5), -thresholds[i]))
    return float(thresholds[index])


def metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    predictions = scores >= threshold
    pos = labels == 1
    tp = int(np.sum(predictions & pos))
    tn = int(np.sum(~predictions & ~pos))
    fp = int(np.sum(predictions & ~pos))
    fn = int(np.sum(~predictions & pos))
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    both = recall is not None and specificity is not None
    return {
        "visits": len(labels), "elevated": tp + fn, "threshold": threshold,
        "accuracy": (tp + tn) / len(labels),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": recall, "specificity": specificity,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "balanced_accuracy": (recall + specificity) / 2 if both else None,
        "auroc": roc_auc_score(labels, scores) if both else None,
        "auprc": average_precision_score(labels, scores) if both else None,
        "brier": brier_score_loss(labels, scores),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def bootstrap(scores: np.ndarray, labels: np.ndarray, participants: np.ndarray,
              threshold: float) -> list[dict]:
    groups = pd.Series(np.arange(len(participants))).groupby(participants).agg(list).tolist()
    generator = np.random.default_rng(42)
    draws = []
    for _ in range(1000):
        samples = generator.integers(0, len(groups), size=len(groups))
        indices = np.concatenate([groups[index] for index in samples])
        draws.append(metrics(scores[indices], labels[indices], threshold))
    frame = pd.DataFrame(draws)
    return [{"metric": key, "lower_95": frame[key].quantile(0.025),
             "upper_95": frame[key].quantile(0.975)}
            for key in (*CLASSIFICATION, *RANKING)]


def save_figure(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figures(rounds: pd.DataFrame, counts: pd.DataFrame, test: pd.DataFrame, out: Path) -> None:
    pooled = rounds[rounds.client.eq("pooled")]
    fig, ax = plt.subplots(figsize=(4.7, 3.2), layout="constrained")
    for metric, name in (("accuracy", "Accuracy"), ("recall", "Recall"), ("f1", "F1"),
                         ("auroc", "AUROC"), ("auprc", "Average precision")):
        ax.plot(pooled["round"], pooled[metric], marker="o", label=name)
    ax.set(xlabel="Communication round", ylabel="Validation metric", ylim=(0, 1.02),
           xticks=pooled["round"])
    ax.legend(fontsize=8, ncols=2)
    save_figure(fig, out, "validation-rounds")

    fig, ax = plt.subplots(figsize=(4.7, 3.2), layout="constrained")
    for client, shard in counts.groupby("client"):
        ax.plot(shard["round"], shard.mean_response_loss, marker="o", label=client.replace("_", " "))
    ax.set(xlabel="Communication round", ylabel="Training loss per visit", xticks=pooled["round"])
    ax.legend(fontsize=8)
    save_figure(fig, out, "client-training-loss")

    names = [*CLIENTS, "pooled"]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.0), layout="constrained")
    for name, ax in zip(names, axes, strict=True):
        row = test.loc[test.client.eq(name)].iloc[0]
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
        normalized = np.divide(matrix, matrix.sum(axis=1, keepdims=True),
                               where=matrix.sum(axis=1, keepdims=True) > 0,
                               out=np.zeros_like(matrix, dtype=float))
        ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(2, 2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if normalized[i, j] > 0.5 else "black")
        ax.set(title=name.replace("_", " "), xticks=[0, 1], yticks=[0, 1],
               xticklabels=["Neg.", "Pos."], yticklabels=["Neg.", "Pos."], xlabel="Predicted")
    axes[0].set_ylabel("Observed")
    save_figure(fig, out, "test-confusion")


def run(source: Path, alpha: str, features: str, run_name: str, out: Path, rounds: int) -> None:
    env = Environment.load()
    directory = run_directory(env, run_name)
    out = out / run_name
    out.mkdir(parents=True, exist_ok=True)
    specs = site_specs(directory / "shared.npz", rounds, len(CLIENTS))
    datasets = source / f"datasets/alpha_{alpha}" / features
    audit = pd.read_parquet(source / "restricted/visit_audit.parquet")
    reduced = pd.read_parquet(source / "datasets" / f"alpha_{alpha}" / "without_cognitive" /
                              CLIENTS[0] / "train.parquet")
    available = [col for col in reduced if col != "target"]
    eligible = audit.loc[audit.category.isin(["CN", "AD"])].dropna(subset=available, how="all")
    membership = pd.read_parquet(source / "restricted" / f"alpha_{alpha}_participants.parquet")
    cohort = eligible.join(membership, on="RID", validate="many_to_one")
    if set(cohort.RID) != set(membership.index):
        raise ValueError("Participant audit disagrees with the exported ADNI cohort")

    # Each client is scored with its own backbone, private state and the round's shared table.
    scored, final_scores, all_people = {}, {}, []
    for slot, client in enumerate(CLIENTS):
        model = QwenEngram(specs[slot], env.device, mixed_precision=True).eval()
        validation = load_examples(model, datasets / client / "validation.jsonl")
        for number in range(1, rounds + 1):
            load_weights(model, directory / f"round-{number:02d}", slot, number)
            scored[number, client] = predict(model, validation, 32)
        examples = load_examples(model, datasets / client / "test.jsonl")
        shard = cohort.loc[cohort.client.eq(client) & cohort.split.eq("test")]
        final_scores[client] = predict(model, examples, 32)
        if not np.array_equal(final_scores[client][1], shard.category.eq("AD").to_numpy()):
            raise ValueError("Test examples do not match the order of the participant audit")
        all_people.append(shard.RID.to_numpy())
        del model
        torch.cuda.empty_cache()

    validation_rows = []
    training_rows = []
    for number in range(1, rounds + 1):
        round_dir = directory / f"round-{number:02d}"
        by_client = {}
        for slot, client in enumerate(CLIENTS):
            shard = cohort.loc[cohort.client.eq(client) & cohort.split.eq("train")]
            stats = json.loads((round_dir / f"site-{slot}-training.json").read_text())
            if stats["visits"] != len(shard):
                raise ValueError("Training input counts disagree with participant audit")
            training_rows.append({"round": number, "client": client, **stats,
                                  "backbone": specs[slot].model_id,
                                  "participants": shard.RID.nunique(),
                                  "elevated": int(shard.category.eq("AD").sum())})
            by_client[client] = scored[number, client]
        pooled = concatenate(by_client)
        threshold = threshold_from_validation(*pooled)
        for client, scores_labels in {**by_client, "pooled": pooled}.items():
            validation_rows.append({"round": number, "client": client, **metrics(*scores_labels, threshold)})
        pd.DataFrame(validation_rows).to_csv(out / "round-validation.csv", index=False)
        pd.DataFrame(training_rows).to_csv(out / "round-training.csv", index=False)
        print(f"{run_name} validation round {number}: {validation_rows[-1]}", flush=True)

    pooled = concatenate(final_scores)
    result = pd.DataFrame([{"client": client, **metrics(*scores_labels, threshold)}
                           for client, scores_labels in {**final_scores, "pooled": pooled}.items()])
    result.to_csv(out / "final-test.csv", index=False)
    pd.DataFrame(bootstrap(*pooled, np.concatenate(all_people), threshold)).to_csv(
        out / "pooled-test-bootstrap-95.csv", index=False)
    majority = metrics(np.zeros_like(pooled[0]), pooled[1], 0.5)
    (out / "majority-negative-test.json").write_text(json.dumps(majority, indent=2) + "\n")
    figures(pd.DataFrame(validation_rows), pd.DataFrame(training_rows), result, out)
    ranking_figures({**final_scores, "pooled": pooled}, out)
    print(result.to_string(index=False), flush=True)


def ranking_figures(by_client: dict, out: Path) -> None:
    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(7.0, 3.0), layout="constrained")
    for client, (scores, labels) in by_client.items():
        if len(np.unique(labels)) < 2:
            continue
        fpr, tpr, _ = roc_curve(labels, scores)
        precision, recall, _ = precision_recall_curve(labels, scores)
        options = {"linewidth": 2.0 if client == "pooled" else 1.2,
                   "linestyle": "-" if client == "pooled" else "--"}
        name = client.replace("_", " ")
        roc_ax.plot(fpr, tpr, label=f"{name} ({roc_auc_score(labels, scores):.2f})", **options)
        pr_ax.plot(recall, precision, label=f"{name} ({average_precision_score(labels, scores):.2f})", **options)
    roc_ax.plot([0, 1], [0, 1], color="grey", linestyle=":", linewidth=1)
    pr_ax.axhline(np.mean(by_client["pooled"][1]), color="grey", linestyle=":", linewidth=1)
    roc_ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC", ylim=(0, 1.02))
    pr_ax.set(xlabel="Recall", ylabel="Precision", title="Precision–recall", ylim=(0, 1.02))
    for ax in (roc_ax, pr_ax):
        ax.legend(fontsize=7, loc="lower left")
    save_figure(fig, out, "test-ranking")


def site_specs(checkpoint: Path, rounds: int, count: int) -> list[MemoryConfig]:
    """Per-site backbone configurations recorded by the server (older runs: one shared model)."""
    with np.load(checkpoint, allow_pickle=False) as state:
        if int(state["round"]) != rounds:
            raise ValueError("Federation did not finish every requested round")
        sites = json.loads(state["sites"].item()) if "sites" in state.files else []
        default = MemoryConfig(**json.loads(state["config"].item()))
    specs = [MemoryConfig(**site) for site in sites] or [default] * count
    if len(specs) < count:
        raise ValueError("The checkpoint records fewer sites than there are clients")
    return specs[:count]


def load_weights(model, round_dir: Path, slot: int, round_number: int) -> None:
    load_private(round_dir / f"site-{slot}.pt", model)
    with np.load(round_dir / "shared.npz", allow_pickle=False) as state, torch.no_grad():
        if int(state["round"]) != round_number:
            raise ValueError("Unexpected shared checkpoint round")
        model.memory.shared.copy_(torch.from_numpy(state["rows"]))


def concatenate(by_client: dict) -> tuple[np.ndarray, np.ndarray]:
    scores, labels = zip(*(by_client[client] for client in CLIENTS), strict=True)
    return np.concatenate(scores), np.concatenate(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--alpha", choices=("0.1", "0.5", "1.0"), required=True)
    parser.add_argument("--features", choices=("full", "without_cognitive"), required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    args = parser.parse_args()
    run(args.source, args.alpha, args.features, args.run, args.out, args.rounds)


if __name__ == "__main__":
    main()
