"""The three reinforcement-learning functions required by Lab 08."""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """Compute R(s,a) + gamma * sum_s' P(s'|s,a)V(s') for legal actions."""
    continuation = np.einsum("ast,t->sa", p_next, v, optimize=True)
    values = np.asarray(reward, dtype=float) + gamma * continuation
    return np.where(mask, values, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float,
                   mask: np.ndarray, rng: np.random.Generator) -> int:
    """Choose a legal action; greedy ties go to the smallest order."""
    legal_actions = np.flatnonzero(mask[state])
    if legal_actions.size == 0:
        raise ValueError(f"state {state} has no legal actions")
    if rng.random() < epsilon:
        return int(rng.choice(legal_actions))
    best = int(np.argmax(q[state, legal_actions]))
    return int(legal_actions[best])


def q_update(q: np.ndarray, state: int, action: int, reward: float,
             next_state: int, alpha: float, gamma: float,
             mask: np.ndarray) -> None:
    """Apply one in-place Q-learning update to Q[state, action]."""
    legal_next = np.flatnonzero(mask[next_state])
    if legal_next.size == 0:
        raise ValueError(f"next state {next_state} has no legal actions")
    best_next = float(np.max(q[next_state, legal_next]))
    target = float(reward) + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
