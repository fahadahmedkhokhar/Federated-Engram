"""Select NACC UDS visits, assign multi-disease categories and clean measurement codes."""
from pathlib import Path

import numpy as np
import pandas as pd

ID, CENTER, VISIT = "NACCID", "NACCADC", "NACCVNUM"

# Category text is what the model must generate. Order fixes the class indices.
LABELS = ("Normal cognition", "Alzheimer's dementia", "Lewy body dementia",
          "FTLD-spectrum dementia", "Vascular dementia")
# NACCETPR (primary etiology) codes, checked against the per-etiology flags
# NACCALZP, NACCLBDP, PSPIF, CORTIF, FTLDMOIF, FTLDNOIF, CVDIF and VASCIF.
ETIOLOGY = {1: LABELS[1], 2: LABELS[2], 4: LABELS[3], 5: LABELS[3], 6: LABELS[3],
            7: LABELS[3], 8: LABELS[4]}
NORMAL, DEMENTIA = 1, 4  # NACCUDSD cognitive status codes

FAQ = ("BILLS", "TAXES", "SHOPPING", "GAMES", "STOVE", "MEALPREP", "EVENTS", "PAYATTN",
       "REMDATES", "TRAVEL")
NPIQ = ("DEL", "HALL", "AGIT", "DEPD", "ANX", "ELAT", "APA", "DISN", "IRR", "MOT", "NITE", "APP")
HISTORY = ("HYPERTEN", "DIABETES", "CBSTROKE")
# Valid ranges per source column. Everything else, including -4 (not collected) and the
# 8/9/88/99/888.8 unknown or not-applicable codes, becomes missing.
RANGES = {
    "NACCAGE": (18, 120), "NACCSEX": (1, 2), "EDUC": (0, 36), "NACCNE4S": (0, 2),
    "NACCBMI": (10, 100), "NACCGDS": (0, 15), "NACCMMSE": (0, 30), "NACCMOCA": (0, 30),
    "CDRSUM": (0, 18), **dict.fromkeys(HISTORY, (0, 2)), **dict.fromkeys(NPIQ, (0, 1)),
    **dict.fromkeys(FAQ, (0, 3)),
}
SOURCE = (ID, CENTER, VISIT, "NACCUDSD", "NACCETPR", *RANGES)

# Model features in prompt order, grouped by how closely they inform the clinical diagnosis.
BACKGROUND = ("age", "sex", "education", "apoe4", "bmi", "hypertension", "diabetes", "stroke")
BEHAVIOUR = ("gds", *(name.lower() for name in NPIQ))
COGNITIVE = ("mmse", "moca", "cdr_sum", "faq")
FEATURES = (*BACKGROUND, *BEHAVIOUR, *COGNITIVE)
CONFIGURATIONS = {
    "full": FEATURES,
    "without_cognitive": (*BACKGROUND, *BEHAVIOUR),
    "background": BACKGROUND,
}


def load(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    missing = [column for column in SOURCE if column not in header]
    if missing:
        raise ValueError(f"NACC file lacks expected columns: {missing}")
    frame = pd.read_csv(path, usecols=list(SOURCE), low_memory=False)
    if frame.duplicated([ID, VISIT]).any():
        raise ValueError("Duplicate participant visit numbers")
    return frame


def category(frame: pd.DataFrame) -> pd.Series:
    """Normal cognition, or dementia with a supported primary etiology; other visits are NA."""
    dementia = frame.NACCUDSD.eq(DEMENTIA)
    labels = frame.NACCETPR.map(ETIOLOGY).where(dementia)
    return labels.mask(frame.NACCUDSD.eq(NORMAL), LABELS[0]).astype("string")


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    values = {}
    for column, (low, high) in RANGES.items():
        series = pd.to_numeric(frame[column], errors="coerce")
        values[column] = series.where(series.between(low, high))
    raw = pd.DataFrame(values, index=frame.index)
    faq = raw[list(FAQ)]
    out = pd.DataFrame({
        "age": raw.NACCAGE, "sex": raw.NACCSEX.map({1: "Male", 2: "Female"}).astype("string"),
        "education": raw.EDUC, "apoe4": raw.NACCNE4S, "bmi": raw.NACCBMI.round(1),
        "hypertension": raw.HYPERTEN, "diabetes": raw.DIABETES, "stroke": raw.CBSTROKE,
        "gds": raw.NACCGDS, **{name.lower(): raw[name] for name in NPIQ},
        "mmse": raw.NACCMMSE, "moca": raw.NACCMOCA, "cdr_sum": raw.CDRSUM,
        # The FAQ total is reported only when every item was rated.
        "faq": faq.sum(axis=1).where(faq.notna().all(axis=1)),
    }, index=frame.index)
    return out[list(FEATURES)]


def cohort(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    labels = category(frame)
    features = clean(frame)
    selected = frame[[ID, CENTER, VISIT]].assign(category=labels).join(features)
    summary = {"source_visits": len(frame), "source_participants": int(frame[ID].nunique()),
               "visits_by_status": frame.NACCUDSD.value_counts().sort_index().to_dict()}
    selected = selected.loc[labels.notna()]
    summary["eligible_visits"] = len(selected)
    usable = selected[list(CONFIGURATIONS["background"])].notna().any(axis=1)
    summary["excluded_without_background_measurement"] = int((~usable).sum())
    selected = selected.loc[usable].sort_values([ID, VISIT]).reset_index(drop=True)
    if selected.groupby(ID)[CENTER].nunique().gt(1).any():
        raise ValueError("A participant appears at more than one center")
    summary["visits_by_category"] = selected.category.value_counts().reindex(LABELS, fill_value=0).to_dict()
    summary["participants_by_category"] = (selected.groupby("category").NACCID.nunique()
                                           .reindex(LABELS, fill_value=0).to_dict())
    return selected, {key: _plain(value) for key, value in summary.items()}


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    return value.item() if isinstance(value, np.generic) else value
