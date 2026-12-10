# Lab 08 — The learner that remembers

**CSS4007 Artificial Intelligence · Narxoz University**

A deterministic, resumable tabular Q-learning command-line program for the inventory shop from Lab 08. It supports training, exact checkpoint resume, greedy-policy evaluation, and the three-route comparison from Lab 07.

## Requirements

- Python 3.12
- Git

The instructor-supplied `lab08_core.py` is kept unchanged at the repository root.

## Install

Create and activate a virtual environment from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Train

```bash
python -m shoplearn train --fee 200 --days 3000 --seed 42 --out artifacts/policy.json
```

Continue the same run for another 1000 days:

```bash
python -m shoplearn train --fee 200 --days 1000 --seed 42 --out artifacts/policy.json --resume artifacts/policy.json
```

Optional settings for a new run: `--alpha` (default 0.5), `--half-life` (default 50; `inf` is accepted), and `--epsilon` (default 0.2). When resuming, saved settings apply; explicitly supplied settings must match the checkpoint. Fee and seed must always match.

The checkpoint preserves Q, visit counts, the shop's stock/day and demand RNG state, the agent RNG state, hyperparameters, and total trained days. This is sufficient to continue without replaying prior days.

## Evaluate

```bash
python -m shoplearn evaluate artifacts/policy.json
```

Prints one JSON object with the trained-day count, fee, seed, greedy-policy score, value-iteration optimum, regret, policy for all 11 stock levels, and Q-table SHA-256.

## Compare the Lab 07 routes

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

Runs order-up-to sweep, value iteration, and Q-learning through the supplied `compare_strategies` harness. Seeds are 0 through K−1 and sweep settings remain at their defaults.

## Tests

```bash
python -m pytest
```

Tests include the instructor's `check_bellman_backup` and `check_q_learning`, deterministic split/resume equivalence, crossing a 100-day episode boundary, CLI errors, and checkpoint corruption. GitHub Actions runs the suite on pushes and pull requests.

## Layout

```text
lab08_core.py
shoplearn/
tests/
.github/workflows/tests.yml
README.md
DESIGN.md
pyproject.toml
requirements.txt
```

Do not commit virtual environments, caches, or generated checkpoints.

## Reproducibility

The discount factor is fixed at 0.95. The environment and agent generators are split from `numpy.random.SeedSequence(seed)`, matching the supplied Q-learning harness. The visit-based step-size schedule and truncation update order are also preserved. The same command and dependency versions produce the same learned table.
