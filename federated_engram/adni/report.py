"""Summarize coverage, longitudinal labels and simulated client heterogeneity."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .cohort import COGNITIVE, FEATURES, KEY, date_column, normalize
from .partition import TARGETS, participants


def snapshot_comparison(dx: pd.DataFrame, package: pd.DataFrame) -> dict:
    keys = [*KEY, "VISCODE", "date"]
    archived = normalize(package)
    archived["date"] = date_column(archived.EXAMDATE)
    archived = archived.dropna(subset=keys)
    distinct = archived[[*keys, "DIAGNOSIS"]].drop_duplicates()
    conflict = distinct.duplicated(keys, keep=False)
    archived = distinct.loc[~conflict]
    compare = dx[keys + ["DIAGNOSIS"]].merge(
        archived, on=keys, how="outer", indicator=True, validate="one_to_one"
    )
    shared = compare.loc[compare._merge.eq("both")]
    expected = shared.DIAGNOSIS_x.map({"1": "CN", "2": "MCI", "3": "Dementia", "10": "TEAM_NODX"})
    comparable = expected.notna() & shared.DIAGNOSIS_y.notna()
    return {"shared_exact_visit_keys": len(shared),
            "download_only_keys": int(compare._merge.eq("left_only").sum()),
            "package_only_keys": int(compare._merge.eq("right_only").sum()),
            "comparable_diagnoses": int(comparable.sum()),
            "diagnosis_disagreements": int(expected.loc[comparable].ne(shared.loc[comparable, "DIAGNOSIS_y"]).sum()),
            "ambiguous_package_keys": len(distinct.loc[conflict, keys].drop_duplicates())}


def source_report(tables: dict[str, pd.DataFrame], out: Path) -> None:
    rows = []
    profiles = []
    for name, table in tables.items():
        phase = next((field for field in ("COLPROT", "PHASE") if field in table), None)
        rows.append({"table": name, "records": len(table), "participants": table.RID.nunique(),
                     "exact_duplicates": int(table.duplicated().sum()),
                     "phases": ", ".join(sorted(table[phase].dropna().unique())) if phase else ""})
        profiles.extend({"table": name, "field": col, "dtype": str(values.dtype),
                         "missing": int(values.isna().sum()),
                         "missing_rate": float(values.isna().mean())}
                        for col, values in table.items())
    pd.DataFrame(rows).to_csv(out / "source_tables.csv", index=False)
    pd.DataFrame(profiles).to_csv(out / "source_fields.csv", index=False)


def cohort_report(cohort: pd.DataFrame, binary: pd.DataFrame, out: Path) -> dict:
    per_person = cohort.groupby("RID").size()
    per_person.value_counts().sort_index().rename_axis("visits").rename("participants").to_csv(
        out / "visits_per_participant.csv")
    pd.crosstab(cohort.PHASE, cohort.category).to_csv(out / "diagnoses_by_phase.csv")
    pd.crosstab(cohort.PHASE, cohort.sex).to_csv(out / "sex_by_phase.csv")
    binary[["age", "education"]].describe().to_csv(out / "binary_demographics.csv")
    by_label = cohort[list(FEATURES)].isna().groupby(cohort.category).mean().T
    by_label.to_csv(out / "missing_by_diagnosis.csv")
    clean = cohort.loc[cohort.category.ne("Unknown")].sort_values(["RID", "date"])
    prior = clean.groupby("RID").category.shift()
    transitions = pd.crosstab(prior, clean.category).rename_axis(index="previous", columns="next")
    transitions.to_csv(out / "longitudinal_transitions.csv")
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    per_person.plot.hist(ax=axes[0, 0], bins=range(1, int(per_person.max()) + 2),
                         title="Visits per participant", xlabel="Visits")
    binary.age.plot.hist(ax=axes[0, 1], bins=18, title="Age at screening visit", xlabel="Approximate years")
    binary.education.plot.hist(ax=axes[1, 0], bins=range(0, 22), title="Education at screening visit",
                               xlabel="Reported years")
    binary.target.value_counts().reindex(TARGETS.values()).plot.bar(
        ax=axes[1, 1], title="Screening labels", rot=0, ylabel="Visits")
    figure.savefig(out / "cohort.png", dpi=150)
    plt.close(figure)
    return {"clean_records": len(cohort), "clean_participants": cohort.RID.nunique(),
            "binary_records": len(binary), "binary_participants": binary.RID.nunique(),
            "binary_targets": binary.target.value_counts().to_dict(),
            "participants_with_diagnosis_changes": clean.loc[prior.notna() & prior.ne(clean.category), "RID"].nunique(),
            "diagnosis_transition_count": int((prior.notna() & prior.ne(clean.category)).sum()),
            "feature_observations": binary[list(FEATURES)].count().to_dict()}


def client_report(frame: pd.DataFrame, out: Path) -> None:
    groups = ["client", "split"]
    group = frame.groupby(groups)
    totals = group.agg(records=("target", "size"), participants=("RID", "nunique"))
    counts = pd.crosstab([frame.client, frame.split], frame.target).reindex(
        columns=TARGETS.values(), fill_value=0)
    counts["elevated_rate"] = counts["Elevated"] / totals.records
    unique_per_class = frame.groupby([*groups, "target"]).RID.nunique().unstack(fill_value=0)
    unique_per_class = unique_per_class.reindex(columns=TARGETS.values(), fill_value=0)
    totals.join(counts).join(unique_per_class.add_suffix(" participants")).to_csv(out / "client_splits.csv")
    missing = frame[list(FEATURES)].isna().groupby([frame.client, frame.split]).mean()
    missing.to_csv(out / "client_missing_rates.csv")
    people = participants(frame).join(frame.drop_duplicates("RID").set_index("RID")[groups])
    demographics = people.groupby(groups)[["age", "education"]].agg(["count", "mean", "std", "median"])
    demographics.to_csv(out / "client_demographics.csv")
    for name, bins in (("age", [17, 64, 74, 84, 110]), ("education", [-1, 12, 16, 20])):
        band = pd.cut(people[name], bins).astype("string").fillna("Missing")
        pd.crosstab([people.client, people.split], band).to_csv(out / f"client_{name}_bands.csv")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    counts[list(TARGETS.values())].plot.bar(stacked=True, ax=axes[0, 0], title="Screening visits", rot=35)
    totals.participants.plot.bar(ax=axes[0, 1], title="Unique participants", rot=35)
    people.boxplot(column=["age"], by="client", ax=axes[1, 0], rot=25)
    people.boxplot(column=["education"], by="client", ax=axes[1, 1], rot=25)
    fig.suptitle("")
    fig.savefig(out / "clients.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 5), constrained_layout=True)
    map_ = ax.imshow(missing.to_numpy(), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(missing.columns)), missing.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(missing)), [" / ".join(row) for row in missing.index])
    fig.colorbar(map_, ax=ax, label="Missing fraction")
    fig.savefig(out / "client_missing.png", dpi=150)
    plt.close(fig)


def circularity_report(binary: pd.DataFrame, baseline: pd.DataFrame, out: Path) -> None:
    """Document assessment incorporation and describe class-conditional scores."""
    columns = {
        "BCADAS": "ADAS-Cog", "BCMMSE": "MMSE", "BCMMSREC": "MMSE recall",
        "BCNMMMS": "MMSE non-memory", "BCNEUPSY": "Neuropsychological testing",
        "BCNONMEM": "Non-memory cognitive domains", "BCFAQ": "FAQ", "BCCDR": "CDR",
    }
    clinical = pd.DataFrame([
        {"baseline_change_field": field, "assessment": description,
         "documented_responses": int(baseline[field].notna().sum())}
        for field, description in columns.items()
    ])
    clinical.to_csv(out / "baseline_change_assessments.csv", index=False)
    binary.groupby("category")[list(COGNITIVE)].agg(
        ["count", "median", "mean", "std"]
    ).T.to_csv(out / "cognitive_scores_by_label.csv")
