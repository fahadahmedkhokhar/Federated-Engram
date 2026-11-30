"""Participant-level splits and simulated label-prevalence shifts."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SPLITS = ("train", "validation", "test")
CLIENTS = ("hospital", "research_center", "edge_device")
TARGETS = {"CN": "Not elevated", "AD": "Elevated"}


def participants(cohort: pd.DataFrame) -> pd.DataFrame:
    return (cohort.sort_values(["date", "RID"]).drop_duplicates("RID")
            .set_index("RID")[["category", "age", "education"]].sort_index())


def split_people(people: pd.DataFrame, ratios: list[float], seed: int) -> pd.Series:
    train, holdout = train_test_split(people, test_size=sum(ratios[1:]),
                                     stratify=people.category, random_state=seed)
    validation, test = train_test_split(holdout, test_size=ratios[2] / sum(ratios[1:]),
                                          stratify=holdout.category, random_state=seed)
    groups = [pd.Series(split, index=frame.index, dtype="string")
              for split, frame in zip(SPLITS, (train, validation, test), strict=True)]
    return pd.concat(groups).sort_index().rename("split")


def assign_clients(people: pd.DataFrame, splits: pd.Series, alpha: float,
                   seed: int) -> tuple[pd.Series, dict]:
    rng = np.random.default_rng(seed)
    labels = sorted(people.category.unique())
    weights = dict(zip(labels, rng.dirichlet([alpha] * len(CLIENTS), size=len(labels)), strict=True))
    # Use the same class-specific weights across splits. Require each client/split to
    # exist, but retain single-class shards when the draw is highly concentrated.
    strata = people.assign(split=splits).groupby(["category", "split"], sort=True)
    if splits.value_counts().reindex(SPLITS, fill_value=0).min() < len(CLIENTS):
        raise ValueError("Each split needs at least three participants")
    assignments = pd.Series(index=people.index, dtype="string", name="client")
    for attempt in range(100):
        for (category, _), group in strata:
            assignments.loc[group.index] = rng.choice(CLIENTS, len(group), p=weights[category])
        if pd.crosstab(splits, assignments).reindex(index=SPLITS, columns=CLIENTS, fill_value=0).min().min() > 0:
            return assignments, {"weights": {label: dict(zip(CLIENTS, values.tolist(), strict=True))
                                             for label, values in weights.items()},
                                 "attempts": attempt + 1}
        # Draw new proportions if the proposed scenario would leave unusable shards.
        weights = dict(zip(labels, rng.dirichlet([alpha] * len(CLIENTS), size=len(labels)), strict=True))
    raise ValueError(f"Could not populate every client split for alpha={alpha}")
