#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare Upworthy headline test data for LOLA replication.")
    p.add_argument("--raw_dir", type=str, required=True, help="Directory containing raw Upworthy CSV files.")
    p.add_argument("--out_dir", type=str, required=True, help="Output directory for processed data.")
    p.add_argument("--seed", type=int, default=123, help="Random seed for splitting.")
    p.add_argument("--train_frac", type=float, default=0.7)
    p.add_argument("--tune_frac", type=float, default=0.1)
    p.add_argument("--drop_problem_tests", type=int, default=1, help="1=drop tests flagged as problem/randomization risk")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise SystemExit(f"No CSV files found in {raw_dir}")

    dfs: List[pd.DataFrame] = []
    for f in csv_files:
        print(f"Reading {f.name} ...")
        df = pd.read_csv(f)
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)

    # Normalize column names
    if "clickability_test_id" in df.columns and "test_id" not in df.columns:
        df = df.rename(columns={"clickability_test_id": "test_id"})
    required = {"test_id", "headline", "impressions", "clicks"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}. Available columns: {list(df.columns)}")

    # Basic cleaning
    df = df.copy()
    df["test_id"] = df["test_id"].astype(str)
    df["headline"] = df["headline"].astype(str)
    df["impressions"] = pd.to_numeric(df["impressions"], errors="coerce")
    df["clicks"] = pd.to_numeric(df["clicks"], errors="coerce")
    df = df.dropna(subset=["test_id", "headline", "impressions", "clicks"])
    df = df[df["impressions"] > 0]
    df = df[df["clicks"] >= 0]

    # Drop problem tests if requested
    if args.drop_problem_tests == 1:
        problem_col = None
        if "problem" in df.columns:
            problem_col = "problem"
        elif "randomization_imbalace_risk" in df.columns:
            problem_col = "randomization_imbalace_risk"
        if problem_col is not None:
            bad_tests = df.loc[df[problem_col].astype(int) == 1, "test_id"].unique().tolist()
            print(f"Dropping {len(bad_tests)} tests flagged in column '{problem_col}' ...")
            df = df[~df["test_id"].isin(bad_tests)]
        else:
            print("Warning: no 'problem' or 'randomization_imbalace_risk' column found; skip dropping problem tests.")

    # Keep only tests with >=2 arms
    counts = df.groupby("test_id").size()
    good_tests = counts[counts >= 2].index
    df = df[df["test_id"].isin(good_tests)].reset_index(drop=True)

    # Compute CTR
    df["ctr"] = df["clicks"] / df["impressions"]

    # Arm id within test
    df["arm_id"] = df.groupby("test_id").cumcount()

    # K per test
    df["K"] = df.groupby("test_id")["arm_id"].transform("max") + 1

    out_csv = out_dir / "headlines_all.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved processed data: {out_csv}  (rows={len(df)})")

    # Split by test_id
    test_ids = df["test_id"].drop_duplicates().tolist()
    rng = np.random.default_rng(args.seed)
    rng.shuffle(test_ids)

    n = len(test_ids)
    n_train = int(round(args.train_frac * n))
    n_tune = int(round(args.tune_frac * n))
    n_test = n - n_train - n_tune
    if n_test <= 0:
        raise SystemExit("Split fractions leave no test set. Please adjust train_frac/tune_frac.")

    train_ids = test_ids[:n_train]
    tune_ids = test_ids[n_train : n_train + n_tune]
    test_ids_ = test_ids[n_train + n_tune :]

    pd.DataFrame({"test_id": train_ids}).to_csv(out_dir / "split_train_test_ids.csv", index=False)
    pd.DataFrame({"test_id": tune_ids}).to_csv(out_dir / "split_tune_test_ids.csv", index=False)
    pd.DataFrame({"test_id": test_ids_}).to_csv(out_dir / "split_test_test_ids.csv", index=False)

    print(f"Split complete: train={len(train_ids)}, tune={len(tune_ids)}, test={len(test_ids_)}")
    print(f"Saved split files to: {out_dir}")


if __name__ == "__main__":
    main()
