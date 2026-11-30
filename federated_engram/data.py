"""Local JSONL records and participant-disjoint simulated partitions."""

import argparse
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Record:
    participant_id: str
    text: str
    label: int
    age: float | None = None
    education: float | None = None


def load_records(path: Path) -> list[Record]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = Record(**json.loads(line))
                if (
                    not isinstance(row.participant_id, str) or not row.participant_id.strip()
                    or not isinstance(row.text, str) or not row.text.strip()
                    or type(row.label) is not int or row.label not in (0, 1)
                    or any(value is not None and (
                        type(value) not in (int, float) or not math.isfinite(value)
                    ) for value in (row.age, row.education))
                ):
                    raise ValueError("Invalid record")
                rows.append(row)
            except (TypeError, ValueError):
                raise ValueError(f"Invalid local record at {path.name}:{line_no}") from None
    return rows


def write_records(path: Path, records: list[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(vars(row), ensure_ascii=False) + "\n")


def partition(records: list[Record], sites: int, seed: int) -> dict[str, list[Record]]:
    if sites < 1:
        raise ValueError("At least one training site is required")
    people = defaultdict(list)
    for record in records:
        people[record.participant_id].append(record)
    strata = {0: [], 1: []}
    for visits in people.values():
        # A longitudinal participant with an elevated visit belongs to the elevated stratum.
        strata[max(visit.label for visit in visits)].append(visits)
    rng = random.Random(seed)
    output = {"validation": [], "test": []}
    training = []
    for group in strata.values():
        rng.shuffle(group)
        if len(group) < 3:
            raise ValueError("Each participant-level class needs at least three participants")
        heldout = max(1, len(group) // 5)
        for key, members in (
            ("validation", group[:heldout]), ("test", group[heldout:2 * heldout])
        ):
            output[key].extend(record for visits in members for record in visits)
        training.extend(group[2 * heldout:])
    if len(training) < sites:
        raise ValueError("Too few training participants for the requested sites")
    rng.shuffle(training)
    training.sort(key=lambda visits: (
        visits[0].age if visits[0].age is not None else -1,
        visits[0].education if visits[0].education is not None else -1,
        max(record.label for record in visits),
    ))
    for site in range(sites):
        start, stop = site * len(training) // sites, (site + 1) * len(training) // sites
        output[f"site-{site}/train"] = [
            record for visits in training[start:stop] for record in visits
        ]
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--demo", action="store_true")
    parser.add_argument("--sites", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.demo:
        records = [
            Record(
                f"synthetic-{i}", ("A person reaches for a jar. " if i % 2
                                   else "A child reaches for a jar. ") + f"Sample {i}.",
                i % 2, 55 + i,
            )
            for i in range(24)
        ]
    else:
        records = load_records(args.input)
    splits = partition(records, args.sites, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in splits.items():
        write_records(args.output / f"{name}.jsonl", rows)


if __name__ == "__main__":
    main()
