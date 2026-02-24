#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from tqdm import tqdm

from lola.bandits import (
    BanditParams,
    run_explore_and_commit,
    run_lola_llm_2ucb,
    run_pure_llm,
    run_ucb,
    run_ucb_with_llm_priors,
)
from lola.data import iter_tests, load_headlines_csv, load_test_id_list
from lola.utils import clip01


ALGS = [
    "LOLA_LLM-2UCBs",
    "UCB_with_LLM_priors",
    "UCB",
    "Pure_LLM",
    "Explore_and_Commit",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run regret/click simulations for LOLA replication (Figure 5/Table 7 style).")
    p.add_argument("--data_csv", type=str, required=True, help="Headlines CSV with columns: test_id, headline, impressions, clicks, ctr.")
    p.add_argument("--test_ids", type=str, default=None, help="Optional CSV listing test_id to evaluate (e.g., split_test_test_ids.csv).")
    p.add_argument("--predictor_joblib", type=str, default=None, help="Optional joblib predictor (sklearn pipeline). If not provided, use pred_ctr column if exists.")
    p.add_argument("--out_dir", type=str, required=True, help="Output directory.")
    p.add_argument("--taus", type=int, nargs="+", default=[50, 100, 200, 400, 600, 800, 1000])
    p.add_argument("--alpha", type=float, default=0.08)
    p.add_argument("--n_aux", type=int, default=1000)
    p.add_argument("--ec_explore_prop", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--max_tests", type=int, default=500, help="Limit number of tests for speed (0 or negative means no limit).")
    return p.parse_args()


def _ensure_predictions(df: pd.DataFrame, predictor_joblib: Optional[str]) -> pd.DataFrame:
    df = df.copy()
    if predictor_joblib is not None:
        model = joblib.load(predictor_joblib)
        pred = model.predict(df["headline"].astype(str).tolist())
        df["pred_ctr"] = clip01(np.asarray(pred, dtype=float))
        return df

    if "pred_ctr" in df.columns:
        df["pred_ctr"] = clip01(pd.to_numeric(df["pred_ctr"], errors="coerce").to_numpy())
        return df

    # fallback: a weak baseline (global mean CTR)
    mu = float(df["ctr"].mean())
    df["pred_ctr"] = mu
    print("Warning: no predictor provided and no pred_ctr column found; using global mean CTR as prediction baseline.")
    return df


def paired_ttest(a: np.ndarray, b: np.ndarray) -> float:
    # Paired t-test; return p-value
    if a.size != b.size:
        raise ValueError("paired arrays must have same length")
    if a.size < 2:
        return float("nan")
    res = stats.ttest_rel(a, b, nan_policy="omit")
    return float(res.pvalue)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_headlines_csv(args.data_csv)
    df = _ensure_predictions(df, args.predictor_joblib)

    test_ids = None
    if args.test_ids is not None:
        test_ids = load_test_id_list(args.test_ids)

    max_tests = None if args.max_tests <= 0 else int(args.max_tests)

    params = BanditParams(alpha=float(args.alpha), n_aux=int(args.n_aux), ec_explore_prop=float(args.ec_explore_prop))

    rng_master = np.random.default_rng(int(args.seed))

    rows = []
    # We shuffle tests once for consistent sub-sampling across taus
    tests_iter = list(iter_tests(df, test_ids=test_ids, max_tests=max_tests, rng=rng_master))
    print(f"Evaluating {len(tests_iter)} tests, taus={args.taus}, algs={ALGS}")

    for tau in args.taus:
        for tid, g in tqdm(tests_iter, desc=f"tau={tau}"):
            true_ctr = g["ctr"].to_numpy(dtype=float)
            mu_aux = g["pred_ctr"].to_numpy(dtype=float)

            K = int(true_ctr.size)
            T = int(tau) * K

            seed_base = int(rng_master.integers(1, 2**32 - 1))
            # independent RNG per algorithm to avoid draw interference
            rng_pure = np.random.default_rng(seed_base + 11)
            rng_ec = np.random.default_rng(seed_base + 22)
            rng_ucb = np.random.default_rng(seed_base + 33)
            rng_ucb_prior = np.random.default_rng(seed_base + 44)
            rng_lola = np.random.default_rng(seed_base + 55)

            clicks_pure = run_pure_llm(true_ctr, mu_aux, T, rng_pure)
            clicks_ec = run_explore_and_commit(true_ctr, T, params.ec_explore_prop, rng_ec)
            clicks_ucb = run_ucb(true_ctr, T, params.alpha, rng_ucb)
            clicks_ucb_prior = run_ucb_with_llm_priors(true_ctr, mu_aux, T, params.alpha, params.n_aux, rng_ucb_prior)
            clicks_lola = run_lola_llm_2ucb(true_ctr, mu_aux, T, params.alpha, params.n_aux, rng_lola)

            # paper's Y metric: average clicks per test per period (divide by tau, not by T)
            row = {
                "tau": int(tau),
                "test_id": tid,
                "Pure_LLM": clicks_pure / float(tau),
                "Explore_and_Commit": clicks_ec / float(tau),
                "UCB": clicks_ucb / float(tau),
                "UCB_with_LLM_priors": clicks_ucb_prior / float(tau),
                "LOLA_LLM-2UCBs": clicks_lola / float(tau),
            }
            rows.append(row)

    per_test = pd.DataFrame(rows)
    per_test_path = out_dir / "per_test_results.csv"
    per_test.to_csv(per_test_path, index=False)
    print(f"Saved per-test results: {per_test_path}")

    # Mean by tau
    results_by_tau = per_test.groupby("tau")[["LOLA_LLM-2UCBs","UCB_with_LLM_priors","UCB","Pure_LLM","Explore_and_Commit"]].mean().reset_index()
    results_by_tau_path = out_dir / "results_by_tau.csv"
    results_by_tau.to_csv(results_by_tau_path, index=False)
    print(f"Saved results_by_tau: {results_by_tau_path}")

    # Pairwise improvement + paired t-tests (Table 7 style)
    pairs = [
        ("LOLA_LLM-2UCBs", "UCB"),
        ("LOLA_LLM-2UCBs", "Pure_LLM"),
        ("LOLA_LLM-2UCBs", "Explore_and_Commit"),
        ("UCB", "Pure_LLM"),
        ("UCB", "Explore_and_Commit"),
        ("Pure_LLM", "Explore_and_Commit"),
        ("LOLA_LLM-2UCBs", "UCB_with_LLM_priors"),
    ]
    pair_rows = []
    for tau, g in per_test.groupby("tau"):
        for a, b in pairs:
            mean_a = float(g[a].mean())
            mean_b = float(g[b].mean())
            improve = mean_a / mean_b - 1.0 if mean_b != 0 else float("nan")
            pval = paired_ttest(g[a].to_numpy(), g[b].to_numpy())
            pair_rows.append(
                {
                    "tau": int(tau),
                    "A": a,
                    "B": b,
                    "mean_A": mean_a,
                    "mean_B": mean_b,
                    "rel_improvement": improve,
                    "p_value_paired_t": pval,
                }
            )
    pairwise = pd.DataFrame(pair_rows)
    pairwise_path = out_dir / "pairwise_tests.csv"
    pairwise.to_csv(pairwise_path, index=False)
    print(f"Saved pairwise tests: {pairwise_path}")

    # Plot (Figure 5 style)
    plt.figure()
    for col in ["LOLA_LLM-2UCBs","UCB_with_LLM_priors","UCB","Pure_LLM","Explore_and_Commit"]:
        plt.plot(results_by_tau["tau"], results_by_tau[col], marker="o", label=col)
    plt.xlabel("tau (impressions per headline)")
    plt.ylabel("Average clicks per test per period (clicks / tau)")
    plt.title("LOLA replication: average clicks per period vs tau")
    plt.legend()
    fig_path = out_dir / "figure_avg_clicks_per_period.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
