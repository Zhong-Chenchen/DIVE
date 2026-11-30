#!/usr/bin/env python3
"""Evaluate vanilla / tile-baseline / block-weave on an lmms-eval task.

The script is intentionally a thin driver:

* ``--method vanilla`` leaves the existing DIVE path disabled (full 576 tokens).
* ``--method tile``   installs ``baselines/tile_dip.py`` at the DIVE prune point.
* ``--method weave``  installs ``weave/hooks.py`` at the same point.

Reported JSON: task metrics, average kept visual tokens, compression ratio,
peak GPU memory, and prefill latency measured with CUDA events.

``--dry-run`` never loads weights or imports transformers/lmms-eval: it only
validates shapes and parameter combinations on synthetic tensors.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from baselines.tile_dip import TileDIPConfig, resolve_budget, tile_dip_select
from weave.blocks import infer_grid, parse_levels, plan_blocks
from weave.hooks import (
    GranularityRecorder,
    WeaveConfig,
    install_tile,
    install_vanilla,
    install_weave,
    weave_hidden_states,
)

METHODS = ("vanilla", "tile", "weave")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Training-free block-level weave evaluation (LLaVA / lmms-eval)"
    )
    parser.add_argument("--model-path", default="", help="LLaVA checkpoint path or HF id")
    parser.add_argument("--model-name", default="", help="optional LLaVA model name override")
    parser.add_argument("--task", default="textvqa_val", help="lmms-eval task name")
    parser.add_argument("--method", default="weave", choices=list(METHODS))
    parser.add_argument("--budget", type=int, default=128, help="total visual-token budget K")
    parser.add_argument("--block-size", type=int, default=4, help="block height/width (sub-tile)")
    parser.add_argument("--block-size-w", type=int, default=0, help="block width (0: same as block-size)")
    parser.add_argument(
        "--levels",
        default="fine,medium,coarse",
        help='allowed granularities, e.g. "fine,medium,coarse" or "fine,coarse"',
    )
    parser.add_argument("--density", default="dispersion", choices=["dispersion", "highfreq"])
    parser.add_argument(
        "--density-mode", default="variance", choices=["variance", "cosine"],
        help="dispersion sub-mode (variance or mean pairwise cosine distance)",
    )
    parser.add_argument(
        "--density-normalize", default="minmax", choices=["minmax", "rank", "none"]
    )
    parser.add_argument("--coarse-mode", default="mean", choices=["mean", "pool"])
    parser.add_argument(
        "--budget-alpha", type=float, default=0.5,
        help="diminishing-returns exponent for greedy upgrades",
    )
    parser.add_argument("--weave-layer", type=int, default=2, help="DIVE prune layer j")
    parser.add_argument("--image-token-start-index", type=int, default=35)
    parser.add_argument("--image-token-length", type=int, default=576)
    parser.add_argument("--grid-h", type=int, default=0, help="visual grid height (0: infer)")
    parser.add_argument("--grid-w", type=int, default=0, help="visual grid width (0: infer)")
    parser.add_argument("--tile-size", type=int, default=4, help="tile baseline tile size")
    parser.add_argument("--tile-size-w", type=int, default=0)
    parser.add_argument(
        "--tile-ratio", type=float, default=0.0,
        help="tile baseline keep ratio (>0 overrides --budget for the tile method)",
    )
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--conv-template", default="vicuna_v1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--limit", type=int, default=None,
        help="evaluate at most N samples per task (default: full task)",
    )
    parser.add_argument("--output", default="", help="JSON output path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="validate shapes/parameters on synthetic tensors, do not load weights",
    )
    return parser


def resolve_grid(args) -> Tuple[int, int]:
    return infer_grid(
        int(args.image_token_length),
        int(args.grid_h) or None,
        int(args.grid_w) or None,
    )


def validate_args(args) -> Tuple[int, int, Tuple[int, ...]]:
    if int(args.image_token_length) <= 0:
        raise ValueError("--image-token-length must be positive")
    if int(args.image_token_start_index) < 0:
        raise ValueError("--image-token-start-index must be non-negative")
    if int(args.budget) < 0:
        raise ValueError("--budget must be non-negative")
    if int(args.weave_layer) < 0:
        raise ValueError("--weave-layer must be non-negative")
    if int(args.block_size) <= 0:
        raise ValueError("--block-size must be positive")
    if int(args.block_size_w) < 0:
        raise ValueError("--block-size-w must be non-negative")
    if int(args.tile_size) <= 0:
        raise ValueError("--tile-size must be positive")
    if int(args.tile_size_w) < 0:
        raise ValueError("--tile-size-w must be non-negative")
    if not (0.0 <= float(args.tile_ratio) <= 1.0):
        raise ValueError("--tile-ratio must be in [0, 1]")
    if float(args.budget_alpha) < 0.0:
        raise ValueError("--budget-alpha must be non-negative")
    if args.limit is not None and int(args.limit) < 0:
        raise ValueError("--limit must be non-negative or omitted")
    levels = parse_levels(args.levels)
    grid_h, grid_w = resolve_grid(args)
    if not args.dry_run and not args.model_path:
        raise ValueError("--model-path is required unless --dry-run is set")
    if not args.dry_run and not args.task:
        raise ValueError("--task is required unless --dry-run is set")
    return grid_h, grid_w, levels


def weave_config_from_args(args, grid_h: int, grid_w: int, levels, budget: int) -> WeaveConfig:
    return WeaveConfig(
        block_size=int(args.block_size),
        block_size_w=int(args.block_size_w) or None,
        budget=int(budget),
        levels=levels,
        density_metric=args.density,
        dispersion_mode=args.density_mode,
        density_normalize=args.density_normalize,
        coarse_mode=args.coarse_mode,
        budget_alpha=float(args.budget_alpha),
        layer=int(args.weave_layer),
        image_token_start_index=int(args.image_token_start_index),
        image_token_length=int(args.image_token_length),
        grid_h=int(grid_h),
        grid_w=int(grid_w),
    )


def tile_config_from_args(args, grid_h: int, grid_w: int, budget: int) -> TileDIPConfig:
    return TileDIPConfig(
        tile_size=int(args.tile_size),
        tile_size_w=int(args.tile_size_w) or None,
        budget=int(budget),
        keep_ratio=float(args.tile_ratio) if float(args.tile_ratio) > 0 else 0.2222,
        layer=int(args.weave_layer),
        image_token_start_index=int(args.image_token_start_index),
        image_token_length=int(args.image_token_length),
        grid_h=int(grid_h),
        grid_w=int(grid_w),
        density_metric=args.density,
        dispersion_mode=args.density_mode,
    )


def tile_budget_from_args(args, num_tokens: int) -> int:
    if float(args.tile_ratio) > 0.0:
        return resolve_budget(num_tokens, budget=0, keep_ratio=float(args.tile_ratio))
    return resolve_budget(num_tokens, budget=int(args.budget), keep_ratio=None)


def _dry_run_payload(args) -> dict:
    grid_h, grid_w, levels = validate_args(args)
    num_tokens = int(grid_h) * int(grid_w)
    if num_tokens != int(args.image_token_length):
        raise ValueError(
            "grid {}x{} does not match --image-token-length {}".format(
                grid_h, grid_w, args.image_token_length
            )
        )

    torch.manual_seed(int(args.seed))
    features = torch.randn(num_tokens, 16, dtype=torch.float32)
    hidden_dim = 32
    text_tokens = 3
    hidden_states = torch.randn(
        1, int(args.image_token_start_index) + num_tokens + text_tokens, hidden_dim
    )
    seq_length = int(hidden_states.shape[1])
    attention_mask = torch.zeros(1, 1, seq_length, seq_length)
    attention_mask[:, :, torch.tril(torch.ones(seq_length, seq_length, dtype=torch.bool))] = 1.0
    position_ids = torch.arange(seq_length, dtype=torch.long).unsqueeze(0)

    payload: Dict[str, object] = {
        "dry_run": True,
        "method": args.method,
        "task": args.task,
        "args": {
            "budget": int(args.budget),
            "block_size": int(args.block_size),
            "block_size_w": int(args.block_size_w) or int(args.block_size),
            "levels": [int(l) for l in levels],
            "density": args.density,
            "density_mode": args.density_mode,
            "coarse_mode": args.coarse_mode,
            "budget_alpha": float(args.budget_alpha),
            "weave_layer": int(args.weave_layer),
            "image_token_start_index": int(args.image_token_start_index),
            "image_token_length": int(args.image_token_length),
            "grid": [int(grid_h), int(grid_w)],
            "tile_size": int(args.tile_size),
            "tile_ratio": float(args.tile_ratio),
            "limit": args.limit,
        },
        "samples_evaluated": 0,
    }

    checks: Dict[str, object] = {
        "grid": [int(grid_h), int(grid_w)],
        "num_visual_tokens": int(num_tokens),
        "num_blocks": 0,
        "kept_visual_tokens": int(num_tokens),
        "compression_ratio": 0.0,
        "order_preserved": True,
    }

    if args.method == "weave":
        cfg = weave_config_from_args(args, grid_h, grid_w, levels, int(args.budget))
        step = weave_hidden_states(
            hidden_states,
            attention_mask,
            position_ids,
            cfg,
            image_token_start=int(args.image_token_start_index),
            image_token_length=int(args.image_token_length),
        )
        if step.step.num_tokens > int(args.budget):
            raise AssertionError(
                "weave kept {} tokens > budget {}".format(
                    step.step.num_tokens, args.budget
                )
            )
        anchors = step.step.keep_visual_indices
        order_ok = bool(torch.all(anchors[1:] >= anchors[:-1]).item()) if anchors.numel() > 1 else True
        checks.update(
            {
                "num_blocks": int(len(step.step.blocks)),
                "kept_visual_tokens": int(step.step.num_tokens),
                "compression_ratio": 1.0 - float(step.step.num_tokens) / float(num_tokens),
                "order_preserved": order_ok,
                "budget": step.step.allocation.summary(),
                "levels": step.step.output.level_histogram(),
                "hidden_states_shape": list(step.hidden_states.shape),
                "attention_mask_shape": list(step.attention_mask.shape),
                "position_ids_shape": list(step.position_ids.shape),
                "position_ids_equal_keep_indices": bool(
                    torch.equal(step.position_ids, step.step.keep_indices.unsqueeze(0))
                ),
                "prefix_suffix_preserved": bool(
                    torch.equal(
                        step.hidden_states[:, : int(args.image_token_start_index)],
                        hidden_states[:, : int(args.image_token_start_index)],
                    )
                    and torch.equal(
                        step.hidden_states[:, -text_tokens:], hidden_states[:, -text_tokens:]
                    )
                ),
            }
        )
    elif args.method == "tile":
        budget = tile_budget_from_args(args, num_tokens)
        result = tile_dip_select(
            features,
            grid_h=grid_h,
            grid_w=grid_w,
            tile_size=int(args.tile_size),
            tile_size_w=int(args.tile_size_w) or None,
            budget=int(budget),
            keep_ratio=None,
            density_metric=args.density,
            dispersion_mode=args.density_mode,
        )
        unique_sorted = bool(
            torch.unique(result.indices).numel() == result.indices.numel()
            and (
                result.indices.numel() <= 1
                or bool(torch.all(result.indices[1:] >= result.indices[:-1]).item())
            )
        )
        if result.indices.numel() > budget:
            raise AssertionError(
                "tile kept {} tokens > budget {}".format(
                    result.indices.numel(), budget
                )
            )
        checks.update(
            {
                "num_blocks": int(len(plan_blocks(grid_h, grid_w, int(args.tile_size), int(args.tile_size_w) or None))),
                "kept_visual_tokens": int(result.total_tokens),
                "compression_ratio": 1.0 - float(result.total_tokens) / float(num_tokens),
                "order_preserved": unique_sorted,
                "tile_budget": int(budget),
                "budget": result.summary(),
            }
        )
    else:  # vanilla
        checks["kept_visual_tokens"] = int(num_tokens)
        checks["compression_ratio"] = 0.0
        checks["budget"] = {"budget": int(args.budget), "total_tokens": int(num_tokens)}

    payload["checks"] = checks
    payload["passed"] = True
    return payload


class PrefillTimer:
    """Measure end-to-end prefill latency with CUDA events."""

    def __init__(self, enabled: bool):
        self.enabled = bool(enabled and torch.cuda.is_available())
        self.events: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def install(self, model) -> None:
        if not self.enabled:
            return
        original = model.forward

        def timed(*call_args, **call_kwargs):
            input_ids = call_kwargs.get("input_ids")
            inputs_embeds = call_kwargs.get("inputs_embeds")
            if inputs_embeds is not None:
                seq_len = int(inputs_embeds.shape[1])
            elif input_ids is not None:
                seq_len = int(input_ids.shape[1])
            else:
                seq_len = 0
            is_prefill = seq_len > 1
            if not is_prefill:
                return original(*call_args, **call_kwargs)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                return original(*call_args, **call_kwargs)
            finally:
                end.record()
                self.events.append((start, end))

        model.forward = timed

    def summary(self) -> dict:
        if not self.enabled or not self.events:
            return {"mean_ms": 0.0, "p50_ms": 0.0, "p90_ms": 0.0, "count": 0}
        torch.cuda.synchronize()
        times = sorted(start.elapsed_time(end) for start, end in self.events)
        count = len(times)
        return {
            "mean_ms": sum(times) / count,
            "p50_ms": times[count // 2],
            "p90_ms": times[min(count - 1, int(math.ceil(0.9 * count)) - 1)],
            "count": count,
        }


def _collect_metrics(results: dict) -> Dict[str, Dict[str, float]]:
    raw = results.get("results", results) if isinstance(results, dict) else {}
    metrics: Dict[str, Dict[str, float]] = {}
    for task_name, task_metrics in raw.items():
        if not isinstance(task_metrics, dict):
            continue
        numeric = {}
        for key, value in task_metrics.items():
            if isinstance(value, bool):
                numeric[key] = float(value)
            elif isinstance(value, (int, float)):
                numeric[key] = float(value)
        metrics[str(task_name)] = numeric
    return metrics


def _samples_evaluated(results: dict, limit: Optional[int] = None) -> int:
    """Actual number of evaluated samples, from lmms-eval's ``n-samples`` block."""
    if limit is not None and int(limit) == 0:
        return 0
    if not isinstance(results, dict):
        return int(limit) if limit is not None else 0
    n_samples = results.get("n-samples") or {}
    result_keys = set((results.get("results") or {}).keys())
    entries = list(n_samples.items())
    if result_keys:
        selected = [(name, info) for name, info in entries if name in result_keys]
        if selected:
            entries = selected
    effective = []
    for _name, info in entries:
        if isinstance(info, dict) and "effective" in info:
            try:
                effective.append(int(info["effective"]))
            except (TypeError, ValueError):
                continue
    if effective:
        return int(sum(effective))
    return int(limit) if limit is not None else 0


def run_evaluation(args) -> dict:
    grid_h, grid_w, levels = validate_args(args)
    num_tokens = int(grid_h) * int(grid_w)

    import lmms_eval  # noqa: F401  (ensures the package is importable)
    from lmms_eval import evaluator
    from lmms_eval.models.llava import Llava
    from lmms_eval.tasks import TaskManager, get_task_dict

    torch.manual_seed(int(args.seed))

    lm = Llava(
        pretrained=args.model_path,
        model_name=args.model_name or None,
        device=args.device,
        batch_size=int(args.batch_size),
        conv_template=args.conv_template,
        attn_implementation=args.attn_implementation,
        truncation=True,
        use_cache=True,
        Sparse=False,
    )
    model = lm.model

    recorder: Optional[GranularityRecorder] = None
    tile_cfg = None
    budget_used = int(args.budget)
    if args.method == "weave":
        cfg = weave_config_from_args(args, grid_h, grid_w, levels, int(args.budget))
        recorder = install_weave(model, cfg)
    elif args.method == "tile":
        budget_used = tile_budget_from_args(args, num_tokens)
        tile_cfg = tile_config_from_args(args, grid_h, grid_w, budget_used)
        cfg = weave_config_from_args(args, grid_h, grid_w, levels, budget_used)
        recorder = install_tile(model, tile_cfg=tile_cfg, cfg=cfg)
    else:
        install_vanilla(model)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    timer = PrefillTimer(enabled=True)
    timer.install(model)

    task_manager = TaskManager(verbosity="WARNING", model_name="llava")
    task_dict = get_task_dict([args.task], task_manager)
    results = evaluator.evaluate(
        lm=lm,
        task_dict=task_dict,
        limit=args.limit,
        log_samples=False,
        bootstrap_iters=0,
        cli_args=argparse.Namespace(process_with_media=False),
    )

    peak_mb = 0.0
    if torch.cuda.is_available():
        peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)

    if recorder is not None:
        records = recorder.summary()
        avg_kept = records["avg_kept_tokens"]
        avg_original = records["avg_original_visual_tokens"]
    else:
        avg_kept = float(num_tokens)
        avg_original = float(num_tokens)
        records = {
            "calls": 0,
            "avg_kept_tokens": avg_kept,
            "avg_original_visual_tokens": avg_original,
            "compression_ratio": 0.0,
            "level_blocks_avg": {},
        }

    payload = {
        "method": args.method,
        "task": args.task,
        "budget": int(args.budget),
        "effective_budget": int(budget_used),
        "block_size": int(args.block_size),
        "tile_size": int(args.tile_size),
        "levels": [int(l) for l in levels],
        "density": args.density,
        "density_mode": args.density_mode,
        "coarse_mode": args.coarse_mode,
        "weave_layer": int(args.weave_layer),
        "grid": [int(grid_h), int(grid_w)],
        "metrics": _collect_metrics(results),
        "samples_evaluated": _samples_evaluated(results, args.limit),
        "avg_retained_tokens": float(avg_kept),
        "avg_original_visual_tokens": float(avg_original),
        "compression_ratio": float(1.0 - avg_kept / avg_original) if avg_original else 0.0,
        "peak_gpu_mem_mb": peak_mb,
        "prefill_latency": timer.summary(),
        "records": records,
        "elapsed_sec": None,
        "args": vars(args),
    }
    return payload


def default_output_path(args) -> str:
    task = str(args.task).replace("/", "_")
    return str(
        REPO_ROOT
        / "results"
        / "weave"
        / "{}__{}__K{}.json".format(args.method, task, int(args.budget))
    )


def write_json(path: str, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    started = time.time()
    try:
        if args.dry_run:
            payload = _dry_run_payload(args)
            payload["elapsed_sec"] = time.time() - started
            text = json.dumps(payload, indent=2, sort_keys=True, default=str)
            print(text)
            if args.output:
                write_json(args.output, payload)
            return 0
        payload = run_evaluation(args)
        payload["elapsed_sec"] = time.time() - started
        output = args.output or default_output_path(args)
        write_json(output, payload)
        summary = {
            "method": payload["method"],
            "task": payload["task"],
            "avg_retained_tokens": payload["avg_retained_tokens"],
            "compression_ratio": payload["compression_ratio"],
            "peak_gpu_mem_mb": payload["peak_gpu_mem_mb"],
            "prefill_latency": payload["prefill_latency"],
            "output": output,
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    except (ValueError, AssertionError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
