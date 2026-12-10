import subprocess
import sys

import numpy as np

from shoplearn.training import load_checkpoint, train


def test_split_training_is_bitwise_identical(tmp_path):
    one = tmp_path / "one.json"
    split = tmp_path / "split.json"
    train(200, 237, 17, one)
    train(200, 91, 17, split)
    train(200, 146, 17, split, resume=split)

    one_data = load_checkpoint(one)
    split_data = load_checkpoint(split)
    one_q = np.asarray(one_data["q"], dtype=np.float64)
    split_q = np.asarray(split_data["q"], dtype=np.float64)
    assert one_q.tobytes() == split_q.tobytes()
    assert np.asarray(one_data["visits"]).tobytes() == np.asarray(split_data["visits"]).tobytes()
    assert one_data["environment"] == split_data["environment"]
    assert one_data["agent_rng"] == split_data["agent_rng"]
    assert one_data["days_trained"] == split_data["days_trained"] == 237


def test_resume_across_episode_boundary(tmp_path):
    whole = tmp_path / "whole.json"
    parts = tmp_path / "parts.json"
    train(75, 250, 4, whole, alpha=0.4, half_life=30, epsilon=0.15)
    train(75, 100, 4, parts, alpha=0.4, half_life=30, epsilon=0.15)
    train(75, 150, 4, parts, resume=parts)
    assert np.asarray(load_checkpoint(whole)["q"]).tobytes() == np.asarray(
        load_checkpoint(parts)["q"]
    ).tobytes()


def test_corrupt_checkpoint_is_rejected(tmp_path):
    corrupt = tmp_path / "broken.json"
    corrupt.write_text('{"format_version":', encoding="utf-8")
    process = subprocess.run(
        [sys.executable, "-m", "shoplearn", "evaluate", str(corrupt)],
        text=True, capture_output=True,
    )
    assert process.returncode != 0
    assert process.stdout == ""
    assert "Traceback" not in process.stderr
    assert "error:" in process.stderr


def test_resume_mismatch_does_not_overwrite_output(tmp_path):
    original = tmp_path / "saved.json"
    destination = tmp_path / "must_not_exist.json"
    train(200, 10, 3, original)
    before = original.read_bytes()
    try:
        train(201, 10, 3, destination, resume=original)
    except ValueError as exc:
        assert "fee" in str(exc)
    else:
        raise AssertionError("mismatched fee should fail")
    assert original.read_bytes() == before
    assert not destination.exists()

def test_checkpoint_rejects_unknown_version_and_invalid_rng(tmp_path):
    import json

    checkpoint = tmp_path / "valid.json"
    train(100, 12, 9, checkpoint)
    original = json.loads(checkpoint.read_text(encoding="utf-8"))

    wrong_version = tmp_path / "wrong-version.json"
    changed = dict(original)
    changed["format_version"] = 999
    wrong_version.write_text(json.dumps(changed), encoding="utf-8")

    bad_rng = tmp_path / "bad-rng.json"
    changed = dict(original)
    changed["agent_rng"] = {"bit_generator": "not-a-generator"}
    bad_rng.write_text(json.dumps(changed), encoding="utf-8")

    for path in (wrong_version, bad_rng):
        result = subprocess.run(
            [sys.executable, "-m", "shoplearn", "evaluate", str(path)],
            text=True, capture_output=True,
        )
        assert result.returncode != 0
        assert result.stdout == ""
        assert "Traceback" not in result.stderr
        assert "error:" in result.stderr


def test_training_matches_supplied_run_q_learning_loop(tmp_path):
    from lab08_core import ShopParams, run_q_learning
    from shoplearn.learners import epsilon_greedy, q_update

    checkpoint = tmp_path / "trained.json"
    fee, days, seed = 125, 313, 29
    train(fee, days, seed, checkpoint)
    saved = np.asarray(load_checkpoint(checkpoint)["q"], dtype=np.float64)

    captured = {}

    def capture_q_and_choose(q, state, epsilon, mask, rng):
        captured["q"] = q
        return epsilon_greedy(q, state, epsilon, mask, rng)

    run_q_learning(
        ShopParams(order_fixed_cost=fee), 0.95, days, seed,
        capture_q_and_choose, q_update,
    )
    reference = captured["q"]
    assert saved.tobytes() == reference.tobytes()
