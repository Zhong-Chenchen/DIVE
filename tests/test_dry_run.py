import json
import os
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO_ROOT, "scripts", "run_weave_eval.py")


def _run(*args, expect_ok=True):
    completed = subprocess.run(
        [sys.executable, SCRIPT, *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if expect_ok:
        assert completed.returncode == 0, completed.stderr
        return json.loads(completed.stdout)
    return completed


@pytest.mark.parametrize("method", ["weave", "tile", "vanilla"])
def test_dry_run_methods(method):
    payload = _run("--dry-run", "--method", method, "--budget", "96")
    assert payload["dry_run"] is True
    assert payload["passed"] is True
    assert payload["method"] == method
    checks = payload["checks"]
    assert checks["grid"] == [24, 24]
    assert checks["num_visual_tokens"] == 576
    if method == "vanilla":
        assert checks["kept_visual_tokens"] == 576
    else:
        assert checks["kept_visual_tokens"] <= 96
    assert checks["order_preserved"] is True
    for key in (
        "compression_ratio",
        "num_blocks",
        "budget",
    ):
        assert key in checks


def test_dry_run_weave_checks_shape_sync():
    payload = _run(
        "--dry-run",
        "--method",
        "weave",
        "--budget",
        "64",
        "--block-size",
        "8",
        "--grid-h",
        "12",
        "--grid-w",
        "12",
        "--image-token-length",
        "144",
        "--levels",
        "fine,coarse",
    )
    checks = payload["checks"]
    assert checks["grid"] == [12, 12]
    assert checks["kept_visual_tokens"] <= 64
    assert checks["position_ids_equal_keep_indices"] is True
    assert checks["prefix_suffix_preserved"] is True
    assert checks["attention_mask_shape"][-1] == checks["hidden_states_shape"][1]
    assert checks["levels"].get("medium", 0) == 0


def test_dry_run_writes_json(tmp_path):
    output = tmp_path / "dry.json"
    payload = _run("--dry-run", "--output", str(output))
    assert output.exists()
    written = json.loads(output.read_text())
    assert written["passed"] is True
    assert written["method"] == payload["method"]


def test_dry_run_rejects_bad_arguments():
    completed = _run("--dry-run", "--levels", "bogus", expect_ok=False)
    assert completed.returncode != 0
    assert "Unknown granularity level" in completed.stderr

    completed = _run("--dry-run", "--grid-h", "5", "--image-token-length", "576", expect_ok=False)
    assert completed.returncode != 0
    assert "error:" in completed.stderr
