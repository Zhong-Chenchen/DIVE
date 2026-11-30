import json
import os
import subprocess
import sys
import types

import pytest
import torch

from weave.offline_runtime import (
    install_method,
    level_blocks_from_recorder,
    load_local_llava,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO_ROOT, "scripts", "smoke_forward.py")


def _run(*args):
    completed = subprocess.run(
        [sys.executable, SCRIPT, *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


@pytest.mark.parametrize("method", ["vanilla", "tile", "weave"])
def test_smoke_forward_dry_run(method):
    payload = _run("--dry-run", "--method", method, "--budget", "64")
    assert payload["dry_run"] is True
    assert payload["passed"] is True
    assert payload["method"] == method
    checks = payload["checks"]
    assert checks["grid"] == [24, 24]
    assert checks["num_visual_tokens"] == 576
    assert checks["original_visual_tokens"] == 576
    if method != "vanilla":
        assert checks["retained_tokens"] <= 64
    assert 0.0 <= checks["compression_ratio"] <= 1.0
    assert set(checks["level_blocks"]) == {"fine", "medium", "coarse"}


def test_smoke_forward_dry_run_custom_grid_and_levels():
    payload = _run(
        "--dry-run",
        "--method",
        "weave",
        "--budget",
        "40",
        "--block-size",
        "4",
        "--grid-h",
        "12",
        "--grid-w",
        "12",
        "--image-token-length",
        "144",
        "--levels",
        "fine,coarse",
        "--max-new-tokens",
        "8",
        "--vision-tower",
        "/tmp/local-clip",
    )
    checks = payload["checks"]
    assert checks["grid"] == [12, 12]
    assert checks["retained_tokens"] <= 40
    assert checks["level_blocks"]["medium"] == 0
    assert payload["args"]["max_new_tokens"] == 8
    assert payload["args"]["vision_tower"] == "/tmp/local-clip"
    assert checks["anchors_sorted"] is True


def test_smoke_forward_rejects_bad_grid():
    completed = subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--dry-run",
            "--grid-h",
            "5",
            "--image-token-length",
            "576",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert "error:" in completed.stderr


class _FakeDiveModel:
    def __init__(self):
        self.config = types.SimpleNamespace(DIVE_config=None, text_length=None)
        self.layers = []

    def _merge_dropped_tokens(
        self, hidden_states, keep_indices, retained_idx, img_start, img_len, last_layer_state
    ):
        return hidden_states[:, keep_indices, :]


@pytest.mark.parametrize("method", ["vanilla", "tile", "weave"])
def test_install_method_reuses_hooks(method):
    model = _FakeDiveModel()
    recorder = install_method(
        model,
        method,
        budget=12,
        block_size=2,
        levels=(0, 1, 2),
        image_token_start_index=3,
        image_token_length=16,
        grid_h=4,
        grid_w=4,
        tile_size=2,
    )
    if method == "vanilla":
        assert recorder is None
        assert model.config.DIVE_config is None
        return
    assert model.config.DIVE_config is not None
    assert model.config.DIVE_config["K"] == 2
    hidden = torch.randn(1, 3 + 16 + 2, 6)
    normed = torch.nn.functional.normalize(hidden, dim=-1)
    retained = model._select_tokens(model.config, normed, (hidden,))
    assert retained.numel() <= 12
    assert torch.equal(retained, retained.unique())
    levels = level_blocks_from_recorder(
        recorder, method, grid_h=4, grid_w=4, block_size=2
    )
    assert set(levels) == {"fine", "medium", "coarse"}
    assert sum(levels.values()) >= 0


def test_load_local_llava_rejects_hub_ids_without_downloading():
    with pytest.raises(ValueError):
        load_local_llava("openai/clip-vit-large-patch14-336")
