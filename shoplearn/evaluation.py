"""Evaluation and three-route comparison reporting."""

from __future__ import annotations

import hashlib

import numpy as np

from lab08_core import (
    ShopParams, compare_strategies, greedy_policy, run_value_iteration, score_policy,
)
from .learners import bellman_backup, epsilon_greedy, q_update
from .training import GAMMA


def evaluate_checkpoint(data: dict) -> dict:
    params = ShopParams(order_fixed_cost=int(data["fee"]))
    q = np.asarray(data["q"], dtype=np.float64)
    mask = np.zeros((11, 11), dtype=bool)
    for stock in range(11):
        mask[stock, : 11 - stock] = True
    policy = greedy_policy(q, mask, "trained policy")
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    digest = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    return {
        "days_trained": int(data["days_trained"]),
        "fee": int(data["fee"]),
        "seed": int(data["seed"]),
        "score": float(score),
        "optimum": float(optimum),
        "regret": float(optimum - score),
        "policy": [int(value) for value in policy.probs.argmax(axis=1)],
        "q_sha256": digest,
    }


def compare(fee: int, days: int, n_seeds: int) -> dict:
    if fee < 0 or days < 1 or n_seeds < 2:
        raise ValueError("--fee must be >= 0, --days >= 1 and --n-seeds >= 2")
    result = compare_strategies(
        ShopParams(order_fixed_cost=fee), GAMMA,
        backup=bellman_backup,
        choose_action=epsilon_greedy,
        update=q_update,
        q_steps=days,
        seeds=tuple(range(n_seeds)),
    )
    return {
        "fee": fee,
        "days": days,
        "n_seeds": n_seeds,
        "optimum": float(result.optimum),
        "routes": result.rows(),
    }
