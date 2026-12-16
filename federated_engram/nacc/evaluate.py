"""Evaluate a NACC multi-disease federation: validation metrics per round, test metrics at the end."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve

from ..adni.evaluate import load_weights, save_figure, site_specs
from ..config import Environment, run_directory
from ..model import QwenEngram
from ..adni.training import load_examples, predict_proba
from .cohort import ID, LABELS

SHORT = ("Normal", "AD", "LBD", "FTLD", "Vascular")
SUMMARY = ("accuracy", "balanced_accuracy", "macro_f1", "macro_auroc", "dementia_auroc", "brier")


def metrics(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    """Argmax classification plus one-vs-rest ranking; absent classes are NaN and left out of macro means."""
    count = len(LABELS)
    predictions = probabilities.argmax(axis=1)
    present = np.unique(labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=range(count), zero_division=0)
    aurocs = {}
    for k in range(count):
        positive = labels == k
        aurocs[k] = roc_auc_score(positive, probabilities[:, k]) if 0 < positive.sum() < len(labels) else np.nan
    demented = labels != 0
    onehot = np.eye(count)[labels]
    result = {
        "visits": len(labels), "accuracy": float((predictions == labels).mean()),
        "balanced_accuracy": float(recall[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "macro_auroc": float(np.nanmean([aurocs[k] for k in present]))
        if not np.isnan([aurocs[k] for k in present]).all() else np.nan,
        "dementia_auroc": float(roc_auc_score(demented, 1 - probabilities[:, 0]))
        if 0 < demented.sum() < len(labels) else np.nan,
        "brier": float(np.square(probabilities - onehot).sum(axis=1).mean()),
    }
    for k, name in enumerate(SHORT):
        result.update({f"{name}_support": int(support[k]), f"{name}_precision": float(precision[k]),
                       f"{name}_recall": float(recall[k]) if support[k] else np.nan,
                       f"{name}_f1": float(f1[k]) if support[k] else np.nan, f"{name}_auroc": float(aurocs[k])})
    return result


def bootstrap(probabilities: np.ndarray, labels: np.ndarray, participants: np.ndarray) -> list[dict]:
    groups = pd.Series(np.arange(len(participants))).groupby(participants).agg(list).tolist()
    generator = np.random.default_rng(42)
    draws = []
    for _ in range(1000):
        indices = np.concatenate([groups[i] for i in generator.integers(0, len(groups), len(groups))])
        draws.append(metrics(probabilities[indices], labels[indices]))
    frame = pd.DataFrame(draws)
    keys = (*SUMMARY, *(f"{name}_{metric}" for name in SHORT for metric in ("recall", "f1", "auroc")))
    return [{"metric": key, "lower_95": frame[key].quantile(0.025), "upper_95": frame[key].quantile(0.975)}
            for key in keys]


def figures(rounds: pd.DataFrame, pooled: tuple[np.ndarray, np.ndarray], test: pd.DataFrame, out: Path) -> None:
    curve = rounds[rounds.client.eq("pooled")]
    fig, ax = plt.subplots(figsize=(4.7, 3.2), layout="constrained")
    for metric, name in (("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"),
                         ("macro_f1", "Macro F1"), ("macro_auroc", "Macro AUROC"),
                         ("dementia_auroc", "Dementia AUROC")):
        ax.plot(curve["round"], curve[metric], marker="o", label=name)
    ax.set(xlabel="Communication round", ylabel="Validation metric", ylim=(0, 1.02), xticks=curve["round"])
    ax.legend(fontsize=8, ncols=2)
    save_figure(fig, out, "validation-rounds")

    probabilities, labels = pooled
    matrix = confusion_matrix(labels, probabilities.argmax(axis=1), labels=range(len(LABELS)))
    totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, totals, where=totals > 0, out=np.zeros_like(matrix, dtype=float))
    fig, ax = plt.subplots(figsize=(4.4, 3.8), layout="constrained")
    ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    for i, j in np.ndindex(matrix.shape):
        ax.text(j, i, f"{matrix[i, j]}\n{normalized[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if normalized[i, j] > 0.5 else "black")
    ticks = range(len(SHORT))
    ax.set(xticks=ticks, yticks=ticks, xticklabels=SHORT, yticklabels=SHORT,
           xlabel="Predicted", ylabel="Observed", title="Pooled test (row-normalized)")
    save_figure(fig, out, "test-confusion")

    fig, ax = plt.subplots(figsize=(4.2, 3.6), layout="constrained")
    for k, name in enumerate(SHORT):
        positive = labels == k
        if 0 < positive.sum() < len(labels):
            fpr, tpr, _ = roc_curve(positive, probabilities[:, k])
            ax.plot(fpr, tpr, label=f"{name} ({roc_auc_score(positive, probabilities[:, k]):.2f})")
    ax.plot([0, 1], [0, 1], color="grey", linestyle=":", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="One-vs-rest ROC", ylim=(0, 1.02))
    ax.legend(fontsize=7, loc="lower right")
    save_figure(fig, out, "test-roc")

    per_client = test[test.client.ne("pooled")].sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(7.0, 3.0), layout="constrained")
    ax.bar(range(len(per_client)), per_client.macro_f1, color="tab:blue")
    pooled_f1 = test.loc[test.client.eq("pooled"), "macro_f1"].item()
    ax.axhline(pooled_f1, color="tab:orange", linestyle="--", label=f"pooled ({pooled_f1:.2f})")
    ax.set(xlabel="Research center (sorted)", ylabel="Test macro F1", xticks=[], ylim=(0, 1.02))
    ax.legend(fontsize=8)
    save_figure(fig, out, "test-center-macro-f1")


def run(source: Path, features: str, run_name: str, out: Path, rounds: int, batch_size: int) -> None:
    env = Environment.load()
    directory = run_directory(env, run_name)
    out = out / run_name
    out.mkdir(parents=True, exist_ok=True)
    datasets = source / "datasets" / features
    manifest = json.loads((datasets / "clients.json").read_text())
    clients = manifest["clients"]
    if tuple(manifest["labels"]) != LABELS:
        raise ValueError("Prepared labels differ from this evaluator")
    specs = site_specs(directory / "shared.npz", rounds, len(clients))
    audit = pd.read_parquet(source / "restricted" / "visit_audit.parquet")
    audit["label"] = audit.category.map({name: k for k, name in enumerate(LABELS)})

    def examples(model, client: str, split: str):
        rows = load_examples(model, datasets / client / f"{split}.jsonl", LABELS)
        shard = audit.loc[audit.client.eq(client) & audit.split.eq(split)]
        if [row.label for row in rows] != shard.label.tolist():
            raise ValueError(f"{client}/{split} examples do not match the participant audit order")
        return rows, shard

    # Score each client with its own backbone; reuse a loaded model while consecutive sites share it.
    scored, final, people, model, loaded = {}, {}, [], None, None
    for slot, client in enumerate(clients):
        if specs[slot] != loaded:
            del model
            torch.cuda.empty_cache()
            model, loaded = QwenEngram(specs[slot], env.device, mixed_precision=True).eval(), specs[slot]
        validation = examples(model, client, "validation")[0]
        for number in range(1, rounds + 1):
            load_weights(model, directory / f"round-{number:02d}", slot, number)
            scored[number, client] = predict_proba(model, validation, batch_size, LABELS)
        rows, shard = examples(model, client, "test")
        final[client] = predict_proba(model, rows, batch_size, LABELS)
        people.append(shard[ID].to_numpy())

    validation_rows, training_rows = [], []
    for number in range(1, rounds + 1):
        round_dir = directory / f"round-{number:02d}"
        by_client = {}
        for slot, client in enumerate(clients):
            stats = json.loads((round_dir / f"site-{slot}-training.json").read_text())
            shard = audit.loc[audit.client.eq(client) & audit.split.eq("train")]
            if stats["visits"] != len(shard):
                raise ValueError("Training input counts disagree with the participant audit")
            training_rows.append({"round": number, "client": client, **stats,
                                  "backbone": specs[slot].model_id, "participants": shard[ID].nunique()})
            by_client[client] = scored[number, client]
        pooled = concatenate(by_client, clients)
        for client, (probabilities, labels) in {**by_client, "pooled": pooled}.items():
            validation_rows.append({"round": number, "client": client, **metrics(probabilities, labels)})
        pd.DataFrame(validation_rows).to_csv(out / "round-validation.csv", index=False)
        pd.DataFrame(training_rows).to_csv(out / "round-training.csv", index=False)
        summary = {key: validation_rows[-1][key] for key in SUMMARY}
        print(f"{run_name} validation round {number}: {summary}", flush=True)

    pooled = concatenate(final, clients)
    result = pd.DataFrame([{"client": client, **metrics(*values)}
                           for client, values in {**final, "pooled": pooled}.items()])
    result.to_csv(out / "final-test.csv", index=False)
    np.savez_compressed(out / "pooled-test-probabilities.npz", probabilities=pooled[0], labels=pooled[1])
    pd.DataFrame(bootstrap(*pooled, np.concatenate(people))).to_csv(out / "pooled-test-bootstrap-95.csv", index=False)
    majority = np.zeros_like(pooled[0])
    majority[:, 0] = 1.0
    (out / "majority-normal-test.json").write_text(json.dumps(metrics(majority, pooled[1]), indent=2) + "\n")
    figures(pd.DataFrame(validation_rows), pooled, result, out)
    print(result.loc[result.client.eq("pooled"), list(SUMMARY)].to_string(index=False), flush=True)


def concatenate(by_client: dict, clients: list[str]) -> tuple[np.ndarray, np.ndarray]:
    probabilities, labels = zip(*(by_client[client] for client in clients), strict=True)
    return np.concatenate(probabilities), np.concatenate(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--features", choices=("full", "without_cognitive", "background"), required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    run(args.source, args.features, args.run, args.out, args.rounds, args.batch_size)


if __name__ == "__main__":
    main()
