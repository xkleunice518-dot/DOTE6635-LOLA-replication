from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional

import numpy as np

from .utils import argmax_random_tie


AlgorithmName = Literal[
    "LOLA_LLM-2UCBs",
    "UCB",
    "UCB_with_LLM_priors",
    "Explore_and_Commit",
    "Pure_LLM",
]


@dataclass(frozen=True)
class BanditParams:
    alpha: float = 0.08          # confidence control (paper tunes and selects 0.08)
    n_aux: int = 1000            # pseudo-sample size for LOLA (paper tunes and selects 1000)
    ec_explore_prop: float = 0.2 # Explore&Commit explore proportion (paper tunes and selects 0.2)


def run_ucb(true_ctr: np.ndarray, T: int, alpha: float, rng: np.random.Generator) -> int:
    """Standard UCB (U1 in the paper), with initialization n_k=1, c_k=0."""
    K = int(true_ctr.size)
    n = np.ones(K, dtype=np.int64)
    c = np.zeros(K, dtype=np.int64)

    for t in range(1, T + 1):
        logt = np.log(t)
        u = (c / n) + alpha * np.sqrt(logt / n)
        a = argmax_random_tie(u, rng)
        r = rng.random() < true_ctr[a]
        c[a] += int(r)
        n[a] += 1
    return int(c.sum())


def run_ucb_with_llm_priors(
    true_ctr: np.ndarray,
    mu_aux: np.ndarray,
    T: int,
    alpha: float,
    n_aux: int,
    rng: np.random.Generator,
) -> int:
    """UCB that uses only the LLM-augmented UCB (U2), without the 2-UCBs min rule."""
    K = int(true_ctr.size)
    n = np.ones(K, dtype=np.int64)
    c = np.zeros(K, dtype=np.int64)

    n_aux_f = float(n_aux)

    for t in range(1, T + 1):
        logt = np.log(t)
        denom = n + n_aux_f
        mean = (c + n_aux_f * mu_aux) / denom
        u = mean + alpha * np.sqrt(logt / denom)
        a = argmax_random_tie(u, rng)
        r = rng.random() < true_ctr[a]
        c[a] += int(r)
        n[a] += 1
    return int(c.sum())


def run_lola_llm_2ucb(
    true_ctr: np.ndarray,
    mu_aux: np.ndarray,
    T: int,
    alpha: float,
    n_aux: int,
    rng: np.random.Generator,
) -> int:
    """LOLA / LLM-2UCBs: choose argmax_k min{U1_k, U2_k}."""
    K = int(true_ctr.size)
    n = np.ones(K, dtype=np.int64)
    c = np.zeros(K, dtype=np.int64)

    n_aux_f = float(n_aux)

    for t in range(1, T + 1):
        logt = np.log(t)

        u1 = (c / n) + alpha * np.sqrt(logt / n)

        denom2 = n + n_aux_f
        mean2 = (c + n_aux_f * mu_aux) / denom2
        u2 = mean2 + alpha * np.sqrt(logt / denom2)

        u = np.minimum(u1, u2)
        a = argmax_random_tie(u, rng)

        r = rng.random() < true_ctr[a]
        c[a] += int(r)
        n[a] += 1
    return int(c.sum())


def run_pure_llm(true_ctr: np.ndarray, mu_aux: np.ndarray, T: int, rng: np.random.Generator) -> int:
    """Pure LLM / greedy: always pick the arm with the highest predicted CTR."""
    a = int(np.argmax(mu_aux))
    # Equivalent to sequential Bernoulli draws, but faster.
    return int(rng.binomial(T, true_ctr[a]))


def run_explore_and_commit(
    true_ctr: np.ndarray,
    T: int,
    explore_prop: float,
    rng: np.random.Generator,
) -> int:
    """Explore & Commit:
    - Explore for a fixed proportion of periods with equal allocation across arms (round-robin)
    - Commit to best empirical arm for remaining periods
    """
    K = int(true_ctr.size)
    T_exp = int(np.floor(explore_prop * T))
    T_exp = max(T_exp, K)  # ensure at least one pull each arm when possible
    T_exp = min(T_exp, T)

    n = np.zeros(K, dtype=np.int64)
    c = np.zeros(K, dtype=np.int64)

    for t in range(T_exp):
        a = t % K
        r = rng.random() < true_ctr[a]
        c[a] += int(r)
        n[a] += 1

    mean = c / np.maximum(n, 1)
    best = argmax_random_tie(mean, rng)

    remaining = T - T_exp
    total_clicks = int(c.sum())
    if remaining > 0:
        total_clicks += int(rng.binomial(remaining, true_ctr[best]))
    return total_clicks


def simulate_one_test(
    true_ctr: np.ndarray,
    mu_aux: np.ndarray,
    tau: int,
    params: BanditParams,
    rng: np.random.Generator,
) -> Dict[str, int]:
    """Simulate all algorithms on one test for a given tau.
    Paper sets horizon T = tau * K.
    Returns total clicks for each algorithm.
    """
    K = int(true_ctr.size)
    T = int(tau) * K

    out: Dict[str, int] = {}
    out["Pure_LLM"] = run_pure_llm(true_ctr, mu_aux, T, rng)
    out["Explore_and_Commit"] = run_explore_and_commit(true_ctr, T, params.ec_explore_prop, rng)
    out["UCB"] = run_ucb(true_ctr, T, params.alpha, rng)
    out["UCB_with_LLM_priors"] = run_ucb_with_llm_priors(true_ctr, mu_aux, T, params.alpha, params.n_aux, rng)
    out["LOLA_LLM-2UCBs"] = run_lola_llm_2ucb(true_ctr, mu_aux, T, params.alpha, params.n_aux, rng)
    return out
