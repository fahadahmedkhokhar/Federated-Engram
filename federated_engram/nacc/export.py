"""Write identifier-free chat records for each NACC client, split and feature set."""
import json
import re
from pathlib import Path

import pandas as pd

from .cohort import CONFIGURATIONS, ID, LABELS, NPIQ
from .partition import SPLITS

SYSTEM = ("Assign one research category from the listed clinical measurements. "
          "This is a non-diagnostic research task. Respond with exactly one of: "
          + ", ".join(LABELS) + ".")
QUESTION = "Which category applies?"
HISTORY_TEXT = {0: "absent", 1: "recent or active", 2: "remote or inactive"}
SYMPTOMS = dict(zip((name.lower() for name in NPIQ), (
    "delusions", "hallucinations", "agitation or aggression", "depression or dysphoria",
    "anxiety", "elation or euphoria", "apathy or indifference", "disinhibition",
    "irritability or lability", "motor disturbance", "nighttime behaviors",
    "appetite or eating problems"), strict=True))
NAMES = {
    "age": "Age in years", "sex": "Reported sex", "education": "Years of education",
    "apoe4": "APOE epsilon-4 allele count", "bmi": "Body mass index",
    "hypertension": "Hypertension history", "diabetes": "Diabetes history",
    "stroke": "Stroke history", "gds": "Geriatric Depression Scale score",
    **{key: f"Informant-reported {text} in the past month" for key, text in SYMPTOMS.items()},
    "mmse": "MMSE score", "moca": "MoCA score", "cdr_sum": "CDR sum of boxes",
    "faq": "Functional Activities Questionnaire total",
}
# Prompts must never reveal a category, an etiology or an identifier.
FORBIDDEN = re.compile(r"\b(?:Alzheimer\w*|dementia|Lewy|FTLD|frontotemporal|vascular|normal|"
                       r"MCI|NACC\w*|ADC|etiolog\w*)\b", re.I)


def display(feature: str, value) -> str:
    if feature == "sex":
        if value not in {"Male", "Female"}:
            raise ValueError("Unexpected sex category")
        return value
    if feature in {"hypertension", "diabetes", "stroke"}:
        return HISTORY_TEXT[int(value)]
    if feature in SYMPTOMS:
        return {0: "No", 1: "Yes"}[int(value)]
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def messages(row: dict, features: tuple[str, ...]) -> list[dict[str, str]]:
    observed = [f"{NAMES[feature]}: {display(feature, row[feature])}."
                for feature in features if not pd.isna(row[feature])]
    if not observed:
        raise ValueError("A record requires at least one observed measurement")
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
            _, user, target = example["messages"]
            if FORBIDDEN.search(user["content"]):
                raise ValueError("Forbidden label or identifier in prompt")
            if target["content"] not in LABELS:
                raise ValueError("Invalid target category")
    return len(frame)


def export(frame: pd.DataFrame, out: Path, order: list[str]) -> int:
    if frame.groupby(ID)[["client", "split"]].nunique().ne(1).any().any():
        raise ValueError("Participant overlap across clients or splits")
    frame = frame.assign(target=frame.category)
    written = 0
    for name, features in CONFIGURATIONS.items():
        for client in order:
            for split in SPLITS:
                shard = frame.loc[frame.client.eq(client) & frame.split.eq(split)]
                directory = out / name / client
                directory.mkdir(parents=True, exist_ok=True)
                table = shard[[*features, "target"]].reset_index(drop=True)
                table.to_parquet(directory / f"{split}.parquet", index=False)
                with (directory / f"{split}.jsonl").open("w") as stream:
                    for row in table.to_dict("records"):
                        stream.write(json.dumps({"messages": messages(row, features)}) + "\n")
                written += verify_shard(directory / f"{split}.parquet", directory / f"{split}.jsonl", features)
        (out / name / "clients.json").write_text(json.dumps({"clients": order, "labels": list(LABELS)}, indent=2) + "\n")
    return written
