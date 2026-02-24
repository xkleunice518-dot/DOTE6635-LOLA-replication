from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"test_id", "headline", "impressions", "clicks"}


def load_headlines_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "clickability_test_id" in df.columns and "test_id" not in df.columns:
        df = df.rename(columns={"clickability_test_id": "test_id"})
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)} in {path}")

    # Basic cleaning / types
    df = df.copy()
    df["test_id"] = df["test_id"].astype(str)  # keep as string to be safe
    df["headline"] = df["headline"].astype(str)
    df["impressions"] = pd.to_numeric(df["impressions"], errors="coerce")
    df["clicks"] = pd.to_numeric(df["clicks"], errors="coerce")
    df = df.dropna(subset=["impressions", "clicks", "headline", "test_id"])
    df = df[df["impressions"] > 0]
    df = df[df["clicks"] >= 0]

    if "ctr" not in df.columns:
        df["ctr"] = df["clicks"] / df["impressions"]

    # Ensure at least 2 arms per test
    counts = df.groupby("test_id").size()
    good_tests = counts[counts >= 2].index
    df = df[df["test_id"].isin(good_tests)].reset_index(drop=True)

    return df


def load_test_id_list(path: str) -> List[str]:
    ids_df = pd.read_csv(path)
    if ids_df.shape[1] == 1:
        col = ids_df.columns[0]
        return ids_df[col].astype(str).tolist()
    if "test_id" in ids_df.columns:
        return ids_df["test_id"].astype(str).tolist()
    raise ValueError(f"Cannot infer test_id column from {path}")


def iter_tests(
    df: pd.DataFrame,
    test_ids: Optional[Sequence[str]] = None,
    max_tests: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> Iterator[Tuple[str, pd.DataFrame]]:
    if test_ids is not None:
        test_ids = [str(x) for x in test_ids]
        df = df[df["test_id"].isin(test_ids)]

    test_list = df["test_id"].drop_duplicates().tolist()

    if rng is not None:
        rng.shuffle(test_list)

    if max_tests is not None:
        test_list = test_list[: int(max_tests)]

    for tid in test_list:
        yield tid, df[df["test_id"] == tid]
