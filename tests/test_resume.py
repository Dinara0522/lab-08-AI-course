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
