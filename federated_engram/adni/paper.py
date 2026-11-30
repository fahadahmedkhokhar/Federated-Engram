"""Combine completed ADNI federations into paper-ready figures and tables."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .evaluate import CLASSIFICATION, RANKING, metrics, save_figure, threshold_from_validation

FEATURE_LABELS = {"full": "Full features", "without_cognitive": "Without cognitive scores"}


def summarize(out: Path) -> None:
    tables = {"round-training": [], "round-validation": [], "final-test": [],
              "pooled-test-bootstrap-95": []}
    for alpha in ("0.1", "0.5", "1.0"):
        for features in FEATURE_LABELS:
            pattern = f"adni-*-{alpha.replace('.', 'p')}-{features}"
            matches = [path.parent for path in out.glob(f"{pattern}/final-test.csv")]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one completed run for alpha={alpha}, {features}")
            for name, frames in tables.items():
                frames.append(pd.read_csv(matches[0] / f"{name}.csv").assign(alpha=alpha, features=features))
    results = {name: pd.concat(frames, ignore_index=True) for name, frames in tables.items()}
    for name, frame in results.items():
        frame.to_csv(out / f"all-{name}.csv", index=False)
    test = results["final-test"].query("client == 'pooled'")
    validation = results["round-validation"].query("client == 'pooled'")
    baseline = client_prior_comparison(results)
    baseline.to_csv(out / "client-prior-baseline.csv", index=False)
    client_means = (results["final-test"].query("client != 'pooled'")
                    .groupby(["alpha", "features"])[list((*CLASSIFICATION, *RANKING))].mean())
    client_means.to_csv(out / "macro-client-test.csv")
    write_report(out, test, validation, results["round-training"], baseline)
    training_figure(results["round-training"], out)
    ci = results["pooled-test-bootstrap-95"]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.2), layout="constrained", sharex=True, sharey=True)
    for ax, metric in zip(axes.flat, ("accuracy", "recall", "f1", "balanced_accuracy", "auroc", "auprc"), strict=True):
        for i, (features, label) in enumerate(FEATURE_LABELS.items()):
            rows = test.loc[test.features.eq(features)].set_index("alpha")
            interval = ci.loc[ci.features.eq(features) & ci.metric.eq(metric)].set_index("alpha").reindex(rows.index)
            values = rows[metric]
            bounds = [(values - interval.lower_95).clip(lower=0), (interval.upper_95 - values).clip(lower=0)]
            positions = [x + (i - 0.5) * 0.12 for x in range(len(rows))]
            ax.errorbar(positions, values, yerr=bounds, fmt=["o", "s"][i], capsize=2, label=label)
        ax.set(title=metric.replace("_", " ").title(), ylim=(0, 1.02), xticks=[0, 1, 2],
               xticklabels=["0.1", "0.5", "1.0"])
        ax.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(fontsize=6, loc="lower right")
    fig.supxlabel("Dirichlet α")
    save_figure(fig, out, "pooled-test-comparison")

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), layout="constrained", sharey=True)
    for ax, (alpha, shards) in zip(axes, validation.groupby("alpha", sort=True), strict=True):
        for metric, color in (("accuracy", "tab:blue"), ("recall", "tab:green"), ("f1", "tab:orange")):
            for (features, label), style in zip(FEATURE_LABELS.items(), ("-", "--"), strict=True):
                rows = shards.loc[shards.features.eq(features)]
                ax.plot(rows["round"], rows[metric], style, color=color, marker=".", label=f"{metric.title()} · {label}")
        ax.set(title=f"α = {alpha}", xlabel="Round", ylim=(0, 1.02), xticks=[1, 2, 3, 4, 5])
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Pooled validation metric")
    axes[-1].legend(fontsize=5, loc="lower right")
    save_figure(fig, out, "all-validation-rounds")

def training_figure(training: pd.DataFrame, out: Path) -> None:
    index = ["hospital", "research_center", "edge_device"]
    rows = training.loc[training.features.eq("full") & training["round"].eq(1)]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7), layout="constrained", sharey=True)
    for ax, (alpha, group) in zip(axes, rows.groupby("alpha", sort=True), strict=True):
        group = group.set_index("client").loc[index]
        negatives = group.visits - group.elevated
        ax.bar(index, negatives, color="tab:blue", label="Not elevated")
        ax.bar(index, group.elevated, bottom=negatives, color="tab:orange", label="Elevated")
        for item, total in enumerate(group.visits):
            ax.text(item, total + 90, f"{total:,}", ha="center", fontsize=7)
        ax.set(title=f"α = {alpha}", ylim=(0, 5300),
               xticks=[0, 1, 2], xticklabels=["Hospital", "Research", "Edge"])
        ax.tick_params(axis="x", labelrotation=20, labelsize=7)
    axes[0].set_ylabel("Training visits per round")
    axes[-1].legend(fontsize=7)
    save_figure(fig, out, "client-training-distribution")


def client_prior_comparison(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Score a patient-free baseline using client training prevalence only."""
    cohort = {}
    subsets = {
        "training": results["round-training"].query("features == 'full' and round == 1"),
        "validation": results["round-validation"].query("features == 'full' and round == 5 and client != 'pooled'"),
        "test": results["final-test"].query("features == 'full' and client != 'pooled'"),
    }
    for name, frame in subsets.items():
        cohort[name] = frame.set_index(["alpha", "client"])

    output = []
    for alpha, shard in cohort["training"].groupby(level="alpha", sort=True):
        priors = shard.elevated / shard.visits
        grouped = {}
        for split in ("validation", "test"):
            labels, scores = [], []
            for index, prior in priors.items():
                row = cohort[split].loc[index]
                labels.extend([1] * int(row.elevated) + [0] * int(row.visits - row.elevated))
                scores.extend([prior] * int(row.visits))
            grouped[split] = np.asarray(scores), np.asarray(labels)
        threshold = threshold_from_validation(*grouped["validation"])
        output.append({"alpha": alpha, **metrics(*grouped["test"], threshold)})
    return pd.DataFrame(output)


def write_report(out: Path, test: pd.DataFrame, validation: pd.DataFrame,
                 training: pd.DataFrame, client_prior: pd.DataFrame) -> None:
    report = [
        "# Federated Qwen3-Engram evaluation on ADNI",
        "",
        "Six experiments compare three Dirichlet settings and two feature sets. Each experiment "
        "used five rounds of Flower SecAgg+, with one local pass by each of three simulated clients "
        "per round. The cohort used participant-disjoint training, validation, and test splits. "
        "The label Elevated denotes the study's operational AD screening category.",
        "",
        "## Training visits per client",
        "",
        "Each row is shared across the full and without-cognitive feature runs. Counts distinguish "
        "training visits from unique training participants.",
        "",
        "| Dirichlet α | Hospital visits / participants | Research center visits / participants | "
        "Edge device visits / participants |",
        "| --- | ---: | ---: | ---: |",
    ]
    data = training.loc[training.features.eq("full") & training["round"].eq(1)]
    for alpha, rows in data.groupby("alpha", sort=True):
        cells = rows.set_index("client")
        report.append(f"| {alpha} | " + " | ".join(
            f"{cells.loc[name, 'visits']:,} / {cells.loc[name, 'participants']:,}"
            for name in ("hospital", "research_center", "edge_device")
        ) + " |")
    trajectory = validation.pivot(index=["alpha", "features"], columns="round", values="f1")
    report += [
        "", "## Pooled validation F1 by round", "",
        "| α | Features | Round 1 | Round 2 | Round 3 | Round 4 | Round 5 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (alpha, features), row in trajectory.iterrows():
        report.append(f"| {alpha} | {FEATURE_LABELS[features]} | "
                      + " | ".join(f"{row[num]:.3f}" for num in range(1, 6)) + " |")
    report += [
        "", "## Pooled final-round test results", "",
        "The 1,383 held-out visits come from 398 participants. Each visit was scored using its "
        "assigned client's private weights and the final shared table. The final threshold "
        "was selected using pooled validation balanced accuracy. Precision, recall and F1 "
        "refer to the Elevated class. AUPRC is reported as average precision. Precision is set "
        "to zero when a model predicts no positives.",
        "",
        "| α | Features | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | AUROC | AUPRC | Brier |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    keys = ("accuracy", "precision", "recall", "specificity", "f1",
            "balanced_accuracy", "auroc", "auprc", "brier")
    for row in test.to_dict("records"):
        report.append(f"| {row['alpha']} | {FEATURE_LABELS[row['features']]} | "
                      + " | ".join(f"{row[key]:.3f}" for key in keys) + " |")
    baseline_path = next(out.glob("adni-*/majority-negative-test.json"))
    baseline = json.loads(baseline_path.read_text())
    report += [
        "", f"The majority-negative rule achieved accuracy {baseline['accuracy']:.3f} and "
        f"F1 {baseline['f1']:.3f}. Test positive prevalence was {baseline['elevated'] / baseline['visits']:.3f}.",
        "",
        "The client-prior baseline assigns each visit its client's training prevalence. Its "
        "threshold is selected on validation, as for the trained model. This baseline shows how "
        "much pooled discrimination can arise from the simulated allocation alone.", "",
        "| α | Client-prior accuracy | Recall | F1 | AUROC | AUPRC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in client_prior.to_dict("records"):
        report.append(f"| {row['alpha']} | " + " | ".join(
            f"{row[key]:.3f}" for key in ("accuracy", "recall", "f1", "auroc", "auprc")
        ) + " |")
    paired = test.pivot(index="alpha", columns="features", values="f1")
    gap = (paired["full"] - paired["without_cognitive"]) * 100
    near = paired.loc["0.1", "without_cognitive"]
    baseline_f1 = client_prior.loc[client_prior.alpha.eq("0.1"), "f1"].iloc[0]
    report += [
        "", "## Interpretation for a position paper", "",
        f"Across the three allocations, retaining cognitive and functional features changed "
        f"pooled F1 by {gap.min():+.1f} to {gap.max():+.1f} percentage points. At α = 0.1, "
        f"the without-cognitive model reached F1 {near:.3f}, compared with {baseline_f1:.3f} "
        "for the client-prior baseline.", "",
        "- Client membership is correlated with the label by design. Pooled metrics can benefit "
        "from between-client prevalence differences. Examine the client-prior baseline and "
        "within-client metrics when interpreting model performance.",
        "- The clients are simulated within one ADNI cohort. Transfer to independent institutions "
        "and real edge deployment remain untested.",
        "- The full feature experiments are susceptible to incorporation bias because cognitive and "
        "functional assessments can inform the recorded diagnosis. The without-cognitive results are "
        "a sensitivity analysis. Sparse imaging and CSF and differential feature availability remain.",
        "- The cohort contrasts cognitively normal and Alzheimer-etiology dementia visits and excludes "
        "MCI. Performance applies to this selected task and does not establish prospective screening utility.",
        "- The matrix compares feature sets and simulated allocations. The effect of federation "
        "versus centralized or client-only training remains unmeasured.",
        "- Confidence intervals resample test participants with all their visits. They are conditional "
        "on the trained model and split. Training-seed variability was not estimated.",
        "- SecAgg+ was used in simulation with differential privacy noise disabled. No privacy budget "
        "or real-world deployment guarantee is claimed.",
        "",
        "[Round validation curves](all-validation-rounds.pdf) · "
        "[Test comparison with 95% intervals](pooled-test-comparison.pdf) · "
        "[Per-client results](all-final-test.csv) · [Per-round training counts](all-round-training.csv) · "
        "[Bootstrap intervals](all-pooled-test-bootstrap-95.csv) · "
        "[Macro-client metrics](macro-client-test.csv) · "
        "[Client-prior baseline](client-prior-baseline.csv) · "
        "[Client training distribution](client-training-distribution.pdf)", "",
    ]
    (out / "REPORT.md").write_text("\n".join(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    summarize(parser.parse_args().out)
