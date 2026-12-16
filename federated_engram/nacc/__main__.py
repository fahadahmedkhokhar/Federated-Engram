"""Prepare the NACC multi-disease dataset with one federated client per research center."""
import argparse
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .cohort import CENTER, CONFIGURATIONS, FEATURES, ID, LABELS, cohort, load
from .export import export
from .partition import SPLITS, check, clients, participants, split_people


def run(data: Path, out: Path, config: dict) -> dict:
    seed, ratios, minimum = config["seed"], config["ratios"], config["min_participants"]
    if len(ratios) != 3 or min(ratios) <= 0 or not np.isclose(sum(ratios), 1):
        raise ValueError("Expected three positive split ratios summing to 1")
    restricted = out / "restricted"
    restricted.mkdir(mode=0o700)
    reports = out / "reports"
    reports.mkdir()

    visits, summary = cohort(load(data))
    people = participants(visits)
    people["client"], client_summary = clients(people, minimum)
    people = people.dropna(subset=["client"])
    people["split"] = split_people(people, ratios, seed)
    pd.testing.assert_series_equal(people.split, split_people(people, ratios, seed))
    order = client_summary["clients"]
    check(people, order)
    visits = visits.join(people[["client", "split"]], on=ID, how="inner", validate="many_to_one")

    people.to_parquet(restricted / "participants.parquet")
    visits.to_parquet(restricted / "visit_audit.parquet", index=False)
    counts = (visits.groupby(["client", "split", "category"]).size().unstack(fill_value=0)
              .reindex(columns=LABELS, fill_value=0))
    counts.to_csv(reports / "client_visits.csv")
    (people.groupby(["client", "category"]).size().unstack(fill_value=0)
     .reindex(index=order, columns=LABELS, fill_value=0).to_csv(reports / "client_participants.csv"))
    visits[list(FEATURES)].isna().groupby(visits.category).mean().T.reindex(columns=LABELS).to_csv(
        reports / "missing_by_category.csv")
    visits.groupby("category")[["age", "education"]].describe().to_csv(reports / "demographics.csv")

    written = export(visits, out / "datasets", order)
    train = visits.loc[visits.split.eq("train")].groupby("client").size()
    summary.update(client_summary)
    summary.update({
        "participants": int(people.shape[0]), "visits": len(visits),
        "splits": {split: {"participants": int(people.split.eq(split).sum()),
                           "visits": int(visits.split.eq(split).sum())} for split in SPLITS},
        "max_train_visits_per_client": int(train.max()),
        "verified_text_records_across_feature_sets": written,
        "feature_sets": {name: list(features) for name, features in CONFIGURATIONS.items()},
        "config": config,
    })
    (reports / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("NACC/tabular/investigator_ftldlbd_nacc75.csv"))
    parser.add_argument("--out", type=Path, required=True, help="New local output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-participants", type=int, default=100,
                        help="Centers below this size are pooled into one client")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    source, destination = args.data.resolve(), args.out.resolve()
    if not source.is_file():
        parser.error("Specify the NACC UDS CSV file")
    if destination.exists():
        parser.error("Output directory already exists. Choose a fresh run directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    config = {"seed": args.seed, "ratios": [0.70, 0.15, 0.15], "min_participants": args.min_participants}
    with tempfile.TemporaryDirectory(prefix=".nacc-", dir=destination.parent) as workspace:
        result = Path(workspace) / "result"
        result.mkdir(mode=0o700)
        summary = run(source, result, config)
        result.rename(destination)
    logging.info("Exported %s visits from %s participants across %s clients",
                 summary["visits"], summary["participants"], len(summary["clients"]))


if __name__ == "__main__":
    main()
