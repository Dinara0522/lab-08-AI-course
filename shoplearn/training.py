"""Deterministic, exactly resumable Q-learning sessions and checkpoint I/O."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from .learners import epsilon_greedy, q_update

FORMAT_VERSION = 1
GAMMA = 0.95


def _rng_state(rng: np.random.Generator) -> dict[str, Any]:
    """Return a JSON-compatible copy of a generator state."""
    return json.loads(json.dumps(rng.bit_generator.state))


def _restore_rng(state: dict[str, Any]) -> np.random.Generator:
    rng = np.random.default_rng(0)
    rng.bit_generator.state = state
    return rng


def _validate_settings(alpha: float, half_life: float, epsilon: float) -> None:
    if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise ValueError("--alpha must be in (0, 1]")
    if math.isnan(half_life) or half_life <= 0.0:
        raise ValueError("--half-life must be greater than 0 (or inf)")
    if not math.isfinite(epsilon) or not 0.0 <= epsilon <= 1.0:
        raise ValueError("--epsilon must be in [0, 1]")


def _new_state(fee: int, seed: int, alpha: float,
               half_life: float, epsilon: float) -> dict[str, Any]:
    env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
    params = ShopParams(order_fixed_cost=fee)
    env = InventoryEnv(params)
    env.reset(seed=env_seed)
    mask = legal_mask(params)
    q = np.zeros(mask.shape, dtype=np.float64)
    q[~mask] = -np.inf
    agent_rng = np.random.default_rng(agent_seed)
    return {
        "format_version": FORMAT_VERSION,
        "algorithm": "tabular-q-learning",
        "gamma": GAMMA,
        "fee": fee,
        "seed": seed,
        "alpha": alpha,
        "half_life": half_life,
        "epsilon": epsilon,
        "days_trained": 0,
        "q": q.tolist(),
        "visits": np.zeros(mask.shape, dtype=np.float64).tolist(),
        "environment": env.get_state(),
        "agent_rng": _rng_state(agent_rng),
        "state": params.start_stock,
    }


def validate_checkpoint(data: Any) -> dict[str, Any]:
    """Validate the complete checkpoint before it is used or overwritten."""
    if not isinstance(data, dict) or data.get("format_version") != FORMAT_VERSION:
        raise ValueError("unsupported or damaged checkpoint format")
    required = {
        "algorithm", "gamma", "fee", "seed", "alpha", "half_life", "epsilon",
        "days_trained", "q", "visits", "environment", "agent_rng", "state",
    }
    if required.difference(data):
        raise ValueError("checkpoint is missing required fields")
    if data["algorithm"] != "tabular-q-learning" or data["gamma"] != GAMMA:
        raise ValueError("checkpoint algorithm or discount factor is incompatible")

    for name in ("fee", "seed", "days_trained", "state"):
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"checkpoint field {name} is invalid")
    _validate_settings(float(data["alpha"]), float(data["half_life"]), float(data["epsilon"]))

    params = ShopParams(order_fixed_cost=data["fee"])
    mask = legal_mask(params)
    q = np.asarray(data["q"], dtype=np.float64)
    visits = np.asarray(data["visits"], dtype=np.float64)
    if q.shape != (11, 11) or visits.shape != (11, 11):
        raise ValueError("checkpoint Q/visit table has an invalid shape")
    if not np.isneginf(q[~mask]).all() or not np.isfinite(q[mask]).all():
        raise ValueError("checkpoint Q table contains invalid values")
    if (not np.isfinite(visits).all() or (visits < 0).any()
            or not np.equal(visits, np.floor(visits)).all()):
        raise ValueError("checkpoint visit counts are invalid")
    if data["state"] > 10:
        raise ValueError("checkpoint current state is invalid")

    env = InventoryEnv(params)
    env.set_state(data["environment"])
    restored_environment = env.get_state()
    if restored_environment["stock"] is None or data["state"] != restored_environment["stock"]:
        raise ValueError("checkpoint learner and environment states do not match")
    _restore_rng(data["agent_rng"])
    return data


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Read a checkpoint and convert file/format problems into concise errors."""
    checkpoint_path = Path(path)
    try:
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        return validate_checkpoint(data)
    except FileNotFoundError as exc:
        raise ValueError(f"checkpoint not found: {checkpoint_path}") from exc
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, KeyError,
            OverflowError, AttributeError) as exc:
        raise ValueError(f"cannot read checkpoint: {exc}") from exc


def save_checkpoint(data: dict[str, Any], path: str | Path) -> None:
    """Atomically replace a checkpoint; an interrupted write leaves the old file intact."""
    destination = Path(path)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.",
                                         suffix=".tmp", dir=destination.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
    except OSError as exc:
        raise ValueError(f"cannot write checkpoint: {exc}") from exc


def train(fee: int, days: int, seed: int, out: str | Path,
          alpha: float | None = None, half_life: float | None = None,
          epsilon: float | None = None,
          resume: str | Path | None = None) -> dict[str, Any]:
    """Train for new days, continuing from a saved state without replay."""
    if fee < 0 or days < 1 or seed < 0:
        raise ValueError("--fee and --seed must be >= 0; --days must be >= 1")

    if resume is None:
        alpha = 0.5 if alpha is None else alpha
        half_life = 50.0 if half_life is None else half_life
        epsilon = 0.2 if epsilon is None else epsilon
        _validate_settings(alpha, half_life, epsilon)
        data = _new_state(fee, seed, alpha, half_life, epsilon)
    else:
        data = load_checkpoint(resume)
        if fee != data["fee"]:
            raise ValueError("--fee does not match checkpoint")
        if seed != data["seed"]:
            raise ValueError("--seed does not match checkpoint")
        requested = (
            ("--alpha", alpha, float(data["alpha"])),
            ("--half-life", half_life, float(data["half_life"])),
            ("--epsilon", epsilon, float(data["epsilon"])),
        )
        for label, supplied, saved in requested:
            if supplied is not None and supplied != saved:
                raise ValueError(f"{label} does not match checkpoint")

    params = ShopParams(order_fixed_cost=fee)
    env = InventoryEnv(params)
    env.set_state(data["environment"])
    agent_rng = _restore_rng(data["agent_rng"])
    mask = legal_mask(params)
    q = np.asarray(data["q"], dtype=np.float64)
    visits = np.asarray(data["visits"], dtype=np.float64)
    state = int(data["state"])
    alpha_value = float(data["alpha"])
    half_life_value = float(data["half_life"])
    epsilon_value = float(data["epsilon"])

    for _ in range(days):
        action = epsilon_greedy(q, state, epsilon_value, mask, agent_rng)
        next_state, reward, terminated, truncated, _ = env.step(action)
        step_size = alpha_value / (1.0 + visits[state, action] / half_life_value)
        visits[state, action] += 1.0
        q_update(q, state, action, reward, next_state, step_size, GAMMA, mask)
        state = int(next_state)
        if terminated or truncated:
            state, _ = env.reset()

    data.update({
        "days_trained": int(data["days_trained"]) + days,
        "q": q.tolist(),
        "visits": visits.tolist(),
        "environment": env.get_state(),
        "agent_rng": _rng_state(agent_rng),
        "state": state,
    })
    save_checkpoint(data, out)
    return data
