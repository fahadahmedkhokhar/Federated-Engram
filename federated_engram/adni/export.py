"""Export and validate local, identifier-free model inputs."""
import json
import re
from pathlib import Path

import pandas as pd

from .cohort import COGNITIVE, FEATURES
from .partition import CLIENTS, SPLITS, TARGETS

SYSTEM = ("Assign a binary research screening category from the listed clinical measurements. "
          "This is a non-diagnostic screening task. Respond with exactly Elevated or Not elevated.")
QUESTION = "Which screening category applies?"
NAMES = dict(zip(FEATURES, (
    "Approximate age in years", "Reported sex", "Years of education", "MMSE score",
    "ADAS-Cog 13 score", "CDR sum of boxes", "MoCA score", "FAQ score", "RAVLT immediate score",
    "APOE epsilon-4 allele count", "Left hippocampal volume", "Right hippocampal volume",
    "Left lateral ventricular volume", "Right lateral ventricular volume",
    "CSF Elecsys amyloid-beta 42", "CSF Elecsys total tau", "CSF Elecsys phosphorylated tau",
    "Whole brain volume", "Recorded cardiovascular history", "Recorded endocrine-metabolic history",
), strict=True))
CONFIGURATIONS = {"full": FEATURES, "without_cognitive": tuple(f for f in FEATURES if f not in COGNITIVE)}
FORBIDDEN = re.compile(r"\b(?:CN|AD|MCI|dementia|Alzheimer\w*|[0-9]{3}_S_[0-9]+|RID|PTID|VISCODE)\b", re.I)


def messages(row: dict, features: tuple[str, ...]) -> list[dict[str, str]]:
    observed = []
    for feature in features:
        value = row[feature]
        if pd.isna(value):
            continue
        if feature == "sex":
            if value not in {"Male", "Female"}:
                raise ValueError("Unexpected sex category")
            display = value
        elif feature.endswith("_history"):
            if value not in (0, 1):
                raise ValueError("Unexpected history category")
            display = "Yes" if value else "No"
        else:
            display = str(int(value)) if value == int(value) else repr(float(value))
        if feature in {"hippocampus_left", "hippocampus_right", "ventricle_left", "ventricle_right"}:
            display += " mm³"
        elif feature == "whole_brain":
            display += " mL"
        elif feature in {"abeta42", "tau", "ptau"}:
            display += " pg/mL"
        observed.append(f"{NAMES[feature]} is {display}.")
    if not observed:
        raise ValueError("A screening record requires at least one observed measurement")
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": " ".join([*observed, QUESTION])},
            {"role": "assistant", "content": row["target"]}]


def verify_shard(tabular: Path, textual: Path, features: tuple[str, ...]) -> int:
    frame = pd.read_parquet(tabular)
    if list(frame.columns) != [*features, "target"]:
        raise ValueError("Unexpected model table schema")
    with textual.open() as jsonl:
        for row, line in zip(frame.to_dict("records"), jsonl, strict=True):
            example = json.loads(line)
            if set(example) != {"messages"} or example["messages"] != messages(row, features):
                raise ValueError("Tabular and text rows disagree")
            system, user, target = example["messages"]
            if any(FORBIDDEN.search(msg["content"]) for msg in (system, user)):
                raise ValueError("Forbidden label or identifier in prompt")
            if target["content"] not in TARGETS.values():
                raise ValueError("Invalid screening target")
    return len(frame)


def export_scenario(frame: pd.DataFrame, out: Path) -> int:
    if frame.groupby("RID")[["client", "split"]].nunique().ne(1).any().any():
        raise ValueError("Participant overlap in federated data")
    if not frame.category.map(TARGETS).eq(frame.target).all():
        raise ValueError("Screening targets disagree with the documented diagnostic map")
    written = 0
    for name, features in CONFIGURATIONS.items():
        for (client, split), shard in frame.groupby(["client", "split"]):
            if client not in CLIENTS or split not in SPLITS:
                raise ValueError("Unexpected client or split")
            target_dir = out / name / client
            target_dir.mkdir(parents=True, exist_ok=True)
            columns = [*features, "target"]
            table = shard[columns].reset_index(drop=True)
            table.to_parquet(target_dir / f"{split}.parquet", index=False)
            with (target_dir / f"{split}.jsonl").open("w") as jsonl:
                for row in table.to_dict("records"):
                    jsonl.write(json.dumps({"messages": messages(row, features)}) + "\n")
            written += verify_shard(target_dir / f"{split}.parquet", target_dir / f"{split}.jsonl", features)
    if written != len(frame) * len(CONFIGURATIONS):
        raise ValueError("Missing examples in a scenario")
    return written
