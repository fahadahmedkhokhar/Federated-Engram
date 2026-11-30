"""Build an auditable cohort using visit keys and measurement cutoffs."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

KEY = ["RID", "PTID", "PHASE", "VISCODE2"]
COGNITIVE = ("mmse", "adas13", "cdr_sb", "moca", "faq", "ravlt_immediate")


@dataclass(frozen=True)
class Source:
    table: str
    date: str
    features: dict[str, str]
    availability: str | None = None
    include_raw_visit: bool = True


SOURCES = (
    Source("MEDHIST", "VISDATE", {"MH4CARD": "cardiovascular_history", "MH9ENDO": "endocrine_history"}),
    Source("MMSE", "VISDATE", {"MMSCORE": "mmse"}),
    Source("ADAS", "VISDATE", {"TOTAL13": "adas13"}),
    Source("CDR", "VISDATE", {"CDRSB": "cdr_sb"}),
    Source("MOCA", "VISDATE", {"MOCA": "moca"}),
    Source("FAQ", "VISDATE", {"FAQTOTAL": "faq"}),
    Source("NEUROBAT", "VISDATE", {"ravlt_immediate": "ravlt_immediate"}),
    Source("UCSFFSX7", "EXAMDATE", {"ST29SV": "hippocampus_left", "ST88SV": "hippocampus_right",
                                   "ST37SV": "ventricle_left", "ST96SV": "ventricle_right"}, "RUNDATE", False),
    Source("FOXLABBSI", "EXAMDATE", {"BRAINVOL": "whole_brain"}, "RUNDATE", False),
    Source("UPENNBIOMK_ROCHE_ELECSYS", "EXAMDATE", {"ABETA42": "abeta42", "TAU": "tau",
                                                   "PTAU": "ptau"}, "RUNDATE", False),
)
FEATURES = ("age", "sex", "education", *COGNITIVE, "apoe4",
            "hippocampus_left", "hippocampus_right", "ventricle_left", "ventricle_right",
            "abeta42", "tau", "ptau", "whole_brain", "cardiovascular_history", "endocrine_history")


def normalize(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.rename(columns={"COLPROT": "PHASE"}).copy()
    frame["RID"] = pd.to_numeric(frame.RID, errors="coerce").astype("Int64")
    for col in ("PTID", "PHASE", "VISCODE", "VISCODE2"):
        if col in frame:
            frame[col] = frame[col].astype("string").str.strip().replace(
                {"": pd.NA, "-4": pd.NA, "-1": pd.NA}
            )
    return frame


def approved(frame: pd.DataFrame) -> pd.Series:
    if "HAS_QC_ERROR" not in frame:
        return pd.Series(True, index=frame.index)
    qc = frame.HAS_QC_ERROR.astype("string")
    return ~qc.str.match(r"(?i)^1(?:\.0)?$|^has qc error$", na=False)


def diagnosis(frame: pd.DataFrame) -> pd.Series:
    code = pd.to_numeric(frame.DIAGNOSIS, errors="coerce").astype(float)
    adni1 = frame.PHASE.fillna("").eq("ADNI1")
    later = frame.PHASE.isin(["ADNIGO", "ADNI2", "ADNI3", "ADNI4"])
    etiology = pd.to_numeric(frame.DXDDUE, errors="coerce").astype(float)
    legacy = pd.to_numeric(frame.DXAD, errors="coerce").astype(float)
    other = pd.to_numeric(frame.DXOTHDEM, errors="coerce").astype(float)
    category = pd.Series("Unknown", index=frame.index, dtype="string")
    category.loc[(adni1 | later) & code.eq(1)] = "CN"
    category.loc[(adni1 | later) & code.eq(2)] = "MCI"
    category.loc[(adni1 | later) & code.eq(3)] = "Unspecified dementia"
    category.loc[code.eq(3) & ((adni1 & other.eq(1)) | (later & etiology.eq(2)))] = "Other dementia"
    category.loc[code.eq(3) & ((adni1 & legacy.eq(1) & ~other.eq(1))
                               | (later & etiology.eq(1)))] = "AD"
    return category


def date_column(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, errors="coerce", format="mixed").dt.normalize()


def clean_diagnoses(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    dx = normalize(raw).reset_index(drop=True)
    dx["date"] = date_column(dx.EXAMDATE)
    dx["category"] = diagnosis(dx)
    diagnosed = dx.loc[approved(dx)].dropna(subset=[*KEY, "VISCODE", "date"])
    pairs = diagnosed[["RID", "PTID"]].drop_duplicates()
    verified = pairs.loc[~pairs.RID.duplicated(False) & ~pairs.PTID.duplicated(False)]
    visit_key = [*KEY, "VISCODE", "date"]
    identified = diagnosed.merge(verified, on=["RID", "PTID"], validate="many_to_one")
    unique = identified.drop_duplicates([*visit_key, "category"])
    # Coalesce repeat forms only when the documented diagnosis agrees.
    unique = unique.loc[~unique.duplicated(visit_key, keep=False)]
    unique = unique.sort_values(["RID", "date", "PHASE", "VISCODE2", "VISCODE"]).reset_index(drop=True)
    # Multiple coded visits on the same participant-day can be administrative duplicates.
    clean = unique.loc[~unique.duplicated(["RID", "date"], keep=False)].reset_index(drop=True)
    summary = {"raw_records": len(dx), "raw_participants": dx.RID.nunique(),
               "raw_exact_duplicates": int(raw.duplicated().sum()),
               "raw_diagnosis": dx.category.value_counts().to_dict(),
               "missing_visit_or_date_or_qc": len(dx) - len(diagnosed),
               "non_bijective_identity_rows": len(diagnosed) - len(identified),
               "duplicate_conflict_or_repeat_visit_rows_removed": len(identified) - len(unique),
               "ambiguous_participant_day_rows": len(unique) - len(clean)}
    return clean, summary


def link(anchors: pd.DataFrame, candidates: pd.DataFrame, keys: list[str], max_days: int,
         availability: bool = False, *, reusable: bool = False) -> tuple[pd.DataFrame, dict]:
    """Select a unique closest eligible measurement for each verified visit."""
    left = anchors.dropna(subset=keys)[keys + ["date"]].rename_axis("anchor").reset_index()
    right = candidates.dropna(subset=[*keys, "measured"]).drop_duplicates().reset_index(drop=True)
    right = right.rename_axis("source_row").reset_index()
    pairs = left.merge(right, on=keys, validate="many_to_many")
    days = (pairs.date - pairs.measured).dt.days
    eligible = pairs.loc[days.between(0, max_days)]
    if availability:
        eligible = eligible.loc[eligible.available.between(eligible.measured, eligible.date)]
    latest = eligible.groupby("anchor").measured.transform("max")
    best = eligible.loc[eligible.measured.eq(latest)]
    if availability:
        best = best.loc[best.available.eq(best.groupby("anchor").available.transform("max"))]
    winners = best.loc[~best.anchor.duplicated(False)].set_index("anchor")
    reused = winners.source_row.duplicated(keep=False) & (not reusable)
    winners = winners.loc[~reused]
    if not winners.index.is_unique or (winners.measured > winners.date).any():
        raise ValueError("Invalid visit link")
    return winners, {
        "source_candidates": len(right), "key_matched_visits": pairs.anchor.nunique(),
        "eligible_visits": eligible.anchor.nunique(), "linked_visits": len(winners),
        "no_key_match_visits": len(anchors) - pairs.anchor.nunique(),
        "outside_time_window_or_unavailable_visits": pairs.anchor.nunique() - eligible.anchor.nunique(),
        "ambiguous_visits": int(best.anchor.duplicated(False).groupby(best.anchor).any().sum()),
        "reused_source_links_removed": int(reused.sum()),
        "unlinked_source_candidates": len(right) - winners.source_row.nunique(),
    }


def integrate(dx: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cohort = dx[[*KEY, "VISCODE", "date", "category"]].copy()
    dates = pd.DataFrame(index=cohort.index)
    diagnostics = {}
    demo = normalize(tables["PTDEMOG"])
    demo = demo.loc[approved(demo)].copy()
    demo["measured"] = date_column(demo.VISDATE)
    demo["birth_year"] = date_column(demo.PTDOBYY).dt.year
    demo["sex"] = demo.PTGENDER.astype("string").str.lower().map(
        {"1": "Male", "2": "Female", "male": "Male", "female": "Female"}
    )
    education = pd.to_numeric(demo.PTEDUCAT, errors="coerce").astype(float)
    demo["education"] = education.where(education.between(0, 20))
    # Use the most recent dated demographic form, including screening before baseline.
    # Education is carried forward as recorded, without assuming later values.
    demographic_fields = ["birth_year", "sex", "education"]
    demo = demo.dropna(subset=demographic_fields, how="all")
    hits, diagnostics["PTDEMOG"] = link(
        cohort, demo[["RID", "PTID", "measured", *demographic_fields]],
        ["RID", "PTID"], 36525, reusable=True,
    )
    cohort = cohort.join(hits[demographic_fields], validate="one_to_one")
    dates["PTDEMOG"] = hits.measured
    for spec in SOURCES:
        raw = normalize(tables[spec.table])
        raw = raw.loc[approved(raw)].copy()
        raw["measured"] = date_column(raw[spec.date])
        if spec.availability:
            raw["available"] = date_column(raw[spec.availability])
        if spec.table == "UCSFFSX7":
            raw = raw.loc[raw.OVERALLQC.str.lower().eq("pass") & raw.STATUS.str.lower().eq("complete")]
        if spec.table == "FOXLABBSI":
            raw = raw.loc[raw.QC_PASS.astype("string").str.lower().isin(["1", "pass"])]
        if spec.table == "NEUROBAT":
            trials = raw[[f"AVTOT{i}" for i in range(1, 6)]].apply(pd.to_numeric, errors="coerce")
            raw["ravlt_immediate"] = trials.where(trials.ge(0) & trials.le(15)).sum(axis=1, min_count=5)
        cols = list(spec.features)
        for col in cols:
            if spec.table == "MEDHIST":
                raw[col] = raw[col].astype("string").str.lower().map({"0": 0, "1": 1, "no": 0, "yes": 1})
            numeric = pd.to_numeric(raw[col], errors="coerce").astype(float)
            raw[col] = numeric.where(np.isfinite(numeric) & numeric.ge(0))
        keys = [*KEY, "VISCODE"] if spec.include_raw_visit else KEY
        candidates = raw.dropna(subset=cols, how="all")
        extras = ["available"] if spec.availability else []
        hits, diagnostics[spec.table] = link(
            cohort, candidates[keys + ["measured", *extras, *cols]], keys,
            180 if spec.availability else 30, bool(spec.availability),
        )
        cohort = cohort.join(hits[cols].rename(columns=spec.features), validate="one_to_one")
        dates[spec.table] = hits.measured
        if spec.availability:
            dates[f"{spec.table}_available"] = hits.available

    # Genotype is time-invariant, but it must have been tested by the anchor date.
    gene = normalize(tables["APOERES"])
    gene["measured"] = date_column(gene.APTESTDT)
    genotypes = {"2/2": 0, "2/3": 0, "3/3": 0, "2/4": 1, "3/4": 1, "4/4": 2}
    gene["apoe4"] = gene.GENOTYPE.astype("string").str.strip().map(genotypes)
    gene = gene.dropna(subset=["apoe4", "measured"])
    discordant = gene.groupby(["RID", "PTID"]).apoe4.transform("nunique").gt(1)
    hits, diagnostics["APOERES"] = link(
        cohort, gene.loc[~discordant, ["RID", "PTID", "measured", "apoe4"]],
        ["RID", "PTID"], 36525, reusable=True,
    )
    cohort["apoe4"] = hits.apoe4
    dates["APOERES"] = hits.measured
    age = cohort.date.dt.year - cohort.pop("birth_year")
    cohort["age"] = age.where(age.between(18, 110))
    if dates.gt(cohort.date, axis=0).any().any():
        raise ValueError("A measurement or assay date is after its screening anchor")
    return cohort, dates, diagnostics
