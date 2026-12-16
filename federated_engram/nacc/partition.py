"""Participant-level splits inside real NACC research centers, one federated client per center."""
import numpy as np
import pandas as pd

from .cohort import CENTER, ID, LABELS, VISIT

SPLITS = ("train", "validation", "test")
POOLED = "other_centers"


def participants(cohort: pd.DataFrame) -> pd.DataFrame:
    """One row per participant; the earliest eligible visit fixes the allocation stratum."""
    first = cohort.sort_values([ID, VISIT]).drop_duplicates(ID).set_index(ID)
    return first[[CENTER, "category"]].sort_index()


def clients(people: pd.DataFrame, min_participants: int) -> tuple[pd.Series, dict]:
    """Centers with enough participants become clients; smaller ones pool into one client."""
    sizes = people[CENTER].value_counts()
    large = sorted(int(center) for center in sizes.index[sizes >= min_participants])
    names = people[CENTER].map(lambda center: f"center_{int(center):02d}" if center in large else POOLED)
    pooled = int(names.eq(POOLED).sum())
    if 0 < pooled < min_participants:
        names = names.where(names.ne(POOLED))  # Too small to form a client of its own.
    order = [f"center_{center:02d}" for center in large] + ([POOLED] if pooled >= min_participants else [])
    return names.rename("client").astype("string"), {
        "clients": order, "pooled_centers": int(sizes.lt(min_participants).sum()),
        "pooled_participants": pooled if pooled >= min_participants else 0,
        "dropped_participants": pooled if 0 < pooled < min_participants else 0,
    }


def split_people(people: pd.DataFrame, ratios: list[float], seed: int) -> pd.Series:
    """Split each client x category stratum with largest-remainder rounding."""
    rng = np.random.default_rng(seed)
    result = pd.Series(pd.NA, index=people.index, dtype="string", name="split")
    for _, group in people.groupby(["client", "category"], sort=True):
        index = rng.permutation(group.index.to_numpy())
        exact = np.asarray(ratios) * len(index)
        counts = np.floor(exact).astype(int)
        for position in np.argsort(-(exact - counts), kind="stable")[:len(index) - counts.sum()]:
            counts[position] += 1
        result.loc[index] = np.repeat(SPLITS, counts)
    return result


def check(people: pd.DataFrame, order: list[str]) -> None:
    table = pd.crosstab(people.client, people.split).reindex(index=order, columns=SPLITS, fill_value=0)
    if table.eq(0).any().any():
        raise ValueError(f"Every client needs participants in every split:\n{table}")
    unknown = set(people.category) - set(LABELS)
    if unknown:
        raise ValueError(f"Unexpected categories: {unknown}")
