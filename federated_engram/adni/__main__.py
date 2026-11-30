"""Prepare the ADNI screening dataset without training a model."""
import argparse
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .cohort import clean_diagnoses, integrate
from .export import CONFIGURATIONS, export_scenario
from .partition import TARGETS, assign_clients, participants, split_people
from .report import circularity_report, client_report, cohort_report, snapshot_comparison, source_report
from .sources import discover


def run(data: Path, out: Path, config: dict) -> dict:
    seed, ratios, alphas = (config[k] for k in ("seed", "ratios", "alphas"))
    if len(ratios) != 3 or min(ratios) <= 0 or not np.isclose(sum(ratios), 1):
        raise ValueError("Expected three positive split ratios summing to 1")
    if not alphas or len(set(alphas)) != len(alphas) or any(not np.isfinite(a) or a <= 0 for a in alphas):
        raise ValueError("Expected distinct positive Dirichlet alpha values")
    raw_dir = out / "restricted"
    raw_dir.mkdir(mode=0o700)
    reports = out / "reports"
    reports.mkdir()
    raw, tables = discover(data, raw_dir)
    source_report({**tables, "DXSUM_download": raw}, reports)
    clean, summary = clean_diagnoses(raw)
    summary["snapshot_comparison"] = snapshot_comparison(clean, tables["DXSUM"])
    cohort, dates, joins = integrate(clean, tables)
    pd.DataFrame.from_dict(joins, orient="index").rename_axis("source").to_csv(reports / "visit_links.csv")
    cohort.join(dates.add_prefix("date_")).to_parquet(raw_dir / "visit_audit.parquet", index=False)

    binary = cohort.loc[cohort.category.isin(TARGETS)].copy()
    alternative = list(CONFIGURATIONS["without_cognitive"])
    summary["binary_before_feature_filter"] = len(binary)
    binary = binary.dropna(subset=alternative, how="all")
    summary["excluded_no_noncognitive_measurements"] = summary["binary_before_feature_filter"] - len(binary)
    binary["target"] = binary.category.map(TARGETS)
    circularity_report(binary, tables["BLCHANGE"], reports)
    summary.update(cohort_report(cohort, binary, reports))
    people = participants(binary)
    splits = split_people(people, ratios, seed)
    pd.testing.assert_series_equal(splits, split_people(people, ratios, seed))
    summary["splits"] = {key: {"participants": int(splits.eq(key).sum()),
                               "records": int(binary.RID.map(splits).eq(key).sum())}
                         for key in splits.unique()}
    summary["scenarios"] = {}
    for alpha in alphas:
        name = f"alpha_{alpha}"
        logging.info("Exporting %s", name)
        clients, metadata = assign_clients(people, splits, alpha, seed)
        repeated, repeated_metadata = assign_clients(people, splits, alpha, seed)
        pd.testing.assert_series_equal(clients, repeated)
        if metadata != repeated_metadata:
            raise ValueError("Dirichlet assignments are not reproducible")
        assignments = pd.concat([splits, clients], axis=1)
        assignments.to_parquet(raw_dir / f"{name}_participants.parquet")
        scenario = binary.join(assignments, on="RID", validate="many_to_one")
        if scenario[["split", "client"]].isna().any().any():
            raise ValueError("Missing participant assignment")
        scenario_reports = reports / name
        scenario_reports.mkdir()
        client_report(scenario, scenario_reports)
        written = export_scenario(scenario, out / "datasets" / name)
        summary["scenarios"][name] = {**metadata, "verified_text_records_across_feature_sets": written}
    summary["config"] = config
    (reports / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("ADNI"))
    parser.add_argument("--out", type=Path, required=True, help="New local output directory")
    parser.add_argument("--config", type=Path, default=Path("adni_config.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    source = args.data.resolve()
    destination = args.out.resolve()
    if not source.is_dir() or destination == source or source in destination.parents:
        parser.error("Specify an existing source and an output directory outside it")
    if destination.exists():
        parser.error("Output directory already exists. Choose a fresh run directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    with tempfile.TemporaryDirectory(prefix=".adni-", dir=destination.parent) as workspace:
        result = Path(workspace) / "result"
        result.mkdir(mode=0o700)
        summary = run(source, result, config)
        if destination.exists():
            raise FileExistsError(destination)
        result.rename(destination)
    logging.info("Verified %s visits from %s participants", summary["binary_records"], summary["binary_participants"])


if __name__ == "__main__":
    main()
