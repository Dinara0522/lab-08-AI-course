import numpy as np

from lab08_core import (
    ShopParams, check_bellman_backup, check_q_learning, legal_mask, transition_model,
)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_template_self_checks():
    check_bellman_backup(bellman_backup)
    check_q_learning(epsilon_greedy, q_update)


def test_bellman_masks_illegal_actions():
    params = ShopParams()
    p_next, reward = transition_model(params)
    mask = legal_mask(params)
    values = bellman_backup(p_next, reward, mask, np.zeros(11), 0.95)
    assert np.isneginf(values[~mask]).all()
    assert np.isfinite(values[mask]).all()


def test_epsilon_greedy_never_selects_illegal_actions():
    mask = legal_mask(ShopParams())
    q = np.zeros((11, 11))
    q[~mask] = -np.inf
    rng = np.random.default_rng(2026)
    for epsilon in (0.0, 0.2, 1.0):
        for state in range(11):
            for _ in range(30):
                assert mask[state, epsilon_greedy(q, state, epsilon, mask, rng)]
