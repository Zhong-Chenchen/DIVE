"""Unit tests for --limit plumbing (no model weights, all lmms-eval stubbed)."""

import importlib.util
import os
import sys
import types

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO_ROOT, "scripts", "run_weave_eval.py")


def _load_script():
    spec = importlib.util.spec_from_file_location("run_weave_eval_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeRecorder:
    def summary(self):
        return {
            "calls": 1,
            "avg_kept_tokens": 64.0,
            "avg_original_visual_tokens": 576.0,
            "compression_ratio": 1.0 - 64.0 / 576.0,
            "level_blocks_avg": {"fine": 0.0, "medium": 0.0, "coarse": 0.0},
        }


def _install_fake_lmms(monkeypatch):
    """Register stub lmms_eval modules and return the captured evaluate kwargs."""
    calls = {}

    evaluator = types.ModuleType("lmms_eval.evaluator")

    def fake_evaluate(**kwargs):
        calls.update(kwargs)
        limit = kwargs.get("limit")
        effective = int(limit) if limit is not None else 100
        return {
            "results": {"fake_task": {"accuracy": 0.5}},
            "n-samples": {"fake_task": {"original": 100, "effective": effective}},
        }

    evaluator.evaluate = fake_evaluate

    llava_module = types.ModuleType("lmms_eval.models.llava")

    class FakeLlava:
        def __init__(self, **kwargs):
            self.init_kwargs = kwargs
            self.model = types.SimpleNamespace()

    llava_module.Llava = FakeLlava

    tasks_module = types.ModuleType("lmms_eval.tasks")

    class FakeTaskManager:
        def __init__(self, **kwargs):
            self.init_kwargs = kwargs

    def fake_get_task_dict(task_names, task_manager):
        return {name: object() for name in task_names}

    tasks_module.TaskManager = FakeTaskManager
    tasks_module.get_task_dict = fake_get_task_dict

    models_module = types.ModuleType("lmms_eval.models")
    models_module.llava = llava_module
    lmms_module = types.ModuleType("lmms_eval")
    lmms_module.evaluator = evaluator
    lmms_module.models = models_module
    lmms_module.tasks = tasks_module

    for name, module in {
        "lmms_eval": lmms_module,
        "lmms_eval.evaluator": evaluator,
        "lmms_eval.models": models_module,
        "lmms_eval.models.llava": llava_module,
        "lmms_eval.tasks": tasks_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return calls


@pytest.mark.parametrize("method", ["vanilla", "tile", "weave"])
def test_limit_is_forwarded_for_every_method(monkeypatch, method):
    script = _load_script()
    calls = _install_fake_lmms(monkeypatch)
    monkeypatch.setattr(script.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(script, "install_weave", lambda model, cfg: _FakeRecorder())
    monkeypatch.setattr(
        script, "install_tile", lambda model, tile_cfg=None, cfg=None: _FakeRecorder()
    )
    monkeypatch.setattr(script, "install_vanilla", lambda model: None)

    args = script.build_parser().parse_args(
        [
            "--method",
            method,
            "--model-path",
            "fake-model",
            "--task",
            "fake_task",
            "--limit",
            "8",
        ]
    )
    payload = script.run_evaluation(args)

    assert calls["limit"] == 8
    assert payload["samples_evaluated"] == 8
    assert payload["args"]["limit"] == 8
    assert payload["metrics"]["fake_task"]["accuracy"] == 0.5


def test_limit_default_is_none_and_full_task_is_reported(monkeypatch):
    script = _load_script()
    calls = _install_fake_lmms(monkeypatch)
    monkeypatch.setattr(script.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(script, "install_vanilla", lambda model: None)

    args = script.build_parser().parse_args(
        ["--method", "vanilla", "--model-path", "fake-model", "--task", "fake_task"]
    )
    assert args.limit is None
    payload = script.run_evaluation(args)

    assert calls["limit"] is None
    assert payload["args"]["limit"] is None
    # Stub reports the full 100-doc task when limit is omitted.
    assert payload["samples_evaluated"] == 100


def test_limit_zero_is_forwarded(monkeypatch):
    script = _load_script()
    calls = _install_fake_lmms(monkeypatch)
    monkeypatch.setattr(script.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(script, "install_vanilla", lambda model: None)

    args = script.build_parser().parse_args(
        [
            "--method",
            "vanilla",
            "--model-path",
            "fake-model",
            "--task",
            "fake_task",
            "--limit",
            "0",
        ]
    )
    payload = script.run_evaluation(args)
    assert calls["limit"] == 0
    assert payload["args"]["limit"] == 0
    assert payload["samples_evaluated"] == 0


def test_samples_evaluated_falls_back_to_limit_without_n_samples():
    script = _load_script()
    assert script._samples_evaluated({}, 8) == 8
    assert script._samples_evaluated({}, None) == 0
    results = {
        "results": {"task_a": {"accuracy": 1.0}, "task_b": {"accuracy": 0.0}},
        "n-samples": {
            "task_a": {"original": 20, "effective": 4},
            "task_b": {"original": 20, "effective": 4},
        },
    }
    assert script._samples_evaluated(results, 4) == 8
