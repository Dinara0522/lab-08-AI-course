import json
import subprocess
import sys


def run(*args):
    return subprocess.run(
        [sys.executable, "-m", "shoplearn", *map(str, args)],
        text=True, capture_output=True,
    )


def test_train_then_evaluate_emits_one_json_object(tmp_path):
    checkpoint = tmp_path / "policy.json"
    trained = run("train", "--fee", 200, "--days", 80, "--seed", 7, "--out", checkpoint)
    assert trained.returncode == 0, trained.stderr
    evaluated = run("evaluate", checkpoint)
    assert evaluated.returncode == 0, evaluated.stderr
    result = json.loads(evaluated.stdout)
    assert result["days_trained"] == 80
    assert len(result["policy"]) == 11
    assert len(result["q_sha256"]) == 64
    assert "Traceback" not in evaluated.stderr


def test_missing_checkpoint_has_concise_error(tmp_path):
    missing = run("evaluate", tmp_path / "missing.json")
    assert missing.returncode != 0
    assert missing.stdout == ""
    assert "Traceback" not in missing.stderr
    assert "not found" in missing.stderr


def test_invalid_arguments_are_rejected_without_traceback():
    invalid = run("train", "--fee", -1, "--days", 0, "--seed", 1, "--out", "x.json")
    assert invalid.returncode != 0
    assert "Traceback" not in invalid.stderr

def test_compare_emits_all_three_routes_as_json():
    compared = run("compare", "--fee", 0, "--days", 20, "--n-seeds", 2)
    assert compared.returncode == 0, compared.stderr
    result = json.loads(compared.stdout)
    assert result["fee"] == 0
    assert result["days"] == 20
    assert result["n_seeds"] == 2
    assert [row["route"] for row in result["routes"]] == [
        "order-up-to sweep", "value iteration", "Q-learning"
    ]
    assert "Traceback" not in compared.stderr
