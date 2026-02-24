#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a CTR predictor (TF-IDF + Ridge) for LOLA replication.")
    p.add_argument("--data_csv", type=str, required=True, help="Processed headlines CSV (from 01_prepare_data.py).")
    p.add_argument("--train_ids", type=str, required=True, help="CSV with train test_id list.")
    p.add_argument("--tune_ids", type=str, required=True, help="CSV with tune test_id list.")
    p.add_argument("--model_out", type=str, required=True, help="Path to save the trained predictor (joblib).")
    p.add_argument("--max_features", type=int, default=50000)
    p.add_argument("--ngram_max", type=int, default=2)
    p.add_argument("--ridge_alphas", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0], help="Candidate Ridge alphas.")
    return p.parse_args()


def load_ids(path: str) -> List[str]:
    df = pd.read_csv(path)
    if "test_id" in df.columns:
        return df["test_id"].astype(str).tolist()
    if df.shape[1] == 1:
        return df.iloc[:, 0].astype(str).tolist()
    raise ValueError(f"Cannot infer test_id column from {path}")


def winner_accuracy(df: pd.DataFrame, pred_col: str = "pred_ctr") -> float:
    """Compute accuracy of selecting the best headline per test."""
    correct = 0
    total = 0
    for tid, g in df.groupby("test_id"):
        # true winner by observed CTR in archive
        true_idx = int(np.argmax(g["ctr"].to_numpy()))
        pred_idx = int(np.argmax(g[pred_col].to_numpy()))
        correct += int(true_idx == pred_idx)
        total += 1
    return float(correct / max(total, 1))


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data_csv)
    df["test_id"] = df["test_id"].astype(str)
    df["headline"] = df["headline"].astype(str)

    train_ids = set(load_ids(args.train_ids))
    tune_ids = set(load_ids(args.tune_ids))

    train_df = df[df["test_id"].isin(train_ids)].copy()
    tune_df = df[df["test_id"].isin(tune_ids)].copy()

    if train_df.empty or tune_df.empty:
        raise SystemExit("Train/tune split is empty. Check your split files.")

    X_train = train_df["headline"].tolist()
    y_train = train_df["ctr"].to_numpy()

    X_tune = tune_df["headline"].tolist()
    y_tune = tune_df["ctr"].to_numpy()

    best = None
    best_acc = -1.0
    best_mse = float("inf")

    for a in args.ridge_alphas:
        pipe = Pipeline(
            steps=[
                ("tfidf", TfidfVectorizer(max_features=args.max_features, ngram_range=(1, args.ngram_max), min_df=2)),
                ("ridge", Ridge(alpha=float(a))),
            ]
        )
        print(f"Training Ridge(alpha={a}) ...")
        pipe.fit(X_train, y_train)

        pred = pipe.predict(X_tune)
        pred = np.clip(pred, 0.0, 1.0)
        tune_df["pred_ctr"] = pred

        acc = winner_accuracy(tune_df, pred_col="pred_ctr")
        mse = float(mean_squared_error(y_tune, pred))
        print(f"  tune winner-accuracy={acc:.4f}, tune MSE={mse:.6f}")

        # primary metric: winner accuracy; tie-break with MSE
        if (acc > best_acc) or (acc == best_acc and mse < best_mse):
            best_acc = acc
            best_mse = mse
            best = pipe

    assert best is not None
    out_path = Path(args.model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, out_path)

    metrics = {"tune_winner_accuracy": best_acc, "tune_mse": best_mse}
    metrics_path = out_path.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved model to: {out_path}")
    print(f"Saved metrics to: {metrics_path}")
    print(metrics)


if __name__ == "__main__":
    main()
