#!/usr/bin/env python3
"""Offline single-image forward smoke test for vanilla / tile / weave.

This script never touches the HuggingFace Hub: it requires a local model
directory, sets the offline environment before model imports, and loads with
``local_files_only=True``.  It is a pipeline/numerical sanity check, not a
benchmark.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from baselines.tile_dip import tile_dip_select
from scripts.run_weave_eval import PrefillTimer, write_json
from weave.blocks import infer_grid, parse_levels, plan_blocks
from weave.hooks import WeaveConfig, plan_weave_step
from weave.offline_runtime import (
    generate_single,
    install_method,
    level_blocks_from_recorder,
    load_image,
    load_local_llava,
    visual_counts,
)

METHODS = ("vanilla", "tile", "weave")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline single-image LLaVA forward smoke test (no Hub, no dataset)"
    )
    parser.add_argument("--model-path", default="", help="local LLaVA checkpoint directory")
    parser.add_argument("--image", default="", help="local image path")
    parser.add_argument("--question", default="Describe the image.")
    parser.add_argument("--method", default="weave", choices=list(METHODS))
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument("--block-size-w", type=int, default=0)
    parser.add_argument("--levels", default="fine,medium,coarse")
    parser.add_argument("--density", default="dispersion", choices=["dispersion", "highfreq"])
    parser.add_argument("--density-mode", default="variance", choices=["variance", "cosine"])
    parser.add_argument("--density-normalize", default="minmax", choices=["minmax", "rank", "none"])
    parser.add_argument("--coarse-mode", default="mean", choices=["mean", "pool"])
    parser.add_argument("--budget-alpha", type=float, default=0.5)
    parser.add_argument("--tile-size", type=int, default=4)
    parser.add_argument("--tile-size-w", type=int, default=0)
    parser.add_argument("--tile-ratio", type=float, default=0.0)
    parser.add_argument("--weave-layer", type=int, default=2)
    parser.add_argument("--image-token-start-index", type=int, default=35)
    parser.add_argument("--image-token-length", type=int, default=576)
    parser.add_argument("--grid-h", type=int, default=0)
    parser.add_argument("--grid-w", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--conv-template", default="vicuna_v1")
    parser.add_argument(
        "--vision-tower", default="",
        help="local CLIP directory; overrides mm_vision_tower for offline loading",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="", help="optional JSON output path")
    parser.add_argument("--dry-run", action="store_true", help="validate parameters/shapes only")
    return parser


def _resolve_grid(args) -> Tuple[int, int]:
    return infer_grid(
        int(args.image_token_length),
        int(args.grid_h) or None,
        int(args.grid_w) or None,
    )


def _validate_args(args) -> Tuple[int, int, Tuple[int, ...]]:
    if int(args.budget) < 0:
        raise ValueError("--budget must be non-negative")
    if int(args.block_size) <= 0:
        raise ValueError("--block-size must be positive")
    if int(args.block_size_w) < 0:
        raise ValueError("--block-size-w must be non-negative")
    if int(args.tile_size) <= 0:
        raise ValueError("--tile-size must be positive")
    if int(args.tile_size_w) < 0:
        raise ValueError("--tile-size-w must be non-negative")
    if int(args.weave_layer) < 0:
        raise ValueError("--weave-layer must be non-negative")
    if int(args.image_token_length) <= 0:
        raise ValueError("--image-token-length must be positive")
    if int(args.image_token_start_index) < 0:
        raise ValueError("--image-token-start-index must be non-negative")
    if int(args.max_new_tokens) < 0:
        raise ValueError("--max-new-tokens must be non-negative")
    if float(args.budget_alpha) < 0.0:
        raise ValueError("--budget-alpha must be non-negative")
    if not (0.0 <= float(args.tile_ratio) <= 1.0):
        raise ValueError("--tile-ratio must be in [0, 1]")
    levels = parse_levels(args.levels)
    grid_h, grid_w = _resolve_grid(args)
    if not args.dry_run:
        if not args.model_path:
            raise ValueError("--model-path is required (local directory)")
        if not args.image:
            raise ValueError("--image is required")
        image_path = Path(args.image).expanduser().resolve()
        if not image_path.is_file():
            raise ValueError("--image file not found: {}".format(image_path))
        model_path = Path(args.model_path).expanduser().resolve()
        if not model_path.is_dir():
            raise ValueError(
                "offline mode requires a local model directory, got {!r}".format(
                    args.model_path
                )
            )
    return grid_h, grid_w, levels


def _dry_run_payload(args) -> dict:
    grid_h, grid_w, levels = _validate_args(args)
    num_tokens = int(grid_h) * int(grid_w)
    args_dict = {
        "model_path": args.model_path,
        "image": args.image,
        "question": args.question,
        "method": args.method,
        "budget": int(args.budget),
        "block_size": int(args.block_size),
        "block_size_w": int(args.block_size_w) or int(args.block_size),
        "levels": [int(level) for level in levels],
        "density": args.density,
        "density_mode": args.density_mode,
        "weave_layer": int(args.weave_layer),
        "image_token_start_index": int(args.image_token_start_index),
        "image_token_length": int(args.image_token_length),
        "grid": [int(grid_h), int(grid_w)],
        "max_new_tokens": int(args.max_new_tokens),
        "vision_tower": args.vision_tower,
    }
    torch.manual_seed(int(args.seed))
    features = torch.randn(num_tokens, 16)
    checks: Dict[str, object] = {
        "grid": [int(grid_h), int(grid_w)],
        "num_visual_tokens": int(num_tokens),
        "image_exists": bool(args.image and Path(args.image).expanduser().is_file()),
    }

    if args.method == "weave":
        cfg = WeaveConfig(
            block_size=int(args.block_size),
            block_size_w=int(args.block_size_w) or None,
            budget=int(args.budget),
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
        blocks, _counts, _density, allocation, output = plan_weave_step(features, cfg)
        if output.num_tokens > int(args.budget):
            raise AssertionError("weave kept more tokens than the budget")
        checks.update(
            {
                "num_blocks": len(blocks),
                "retained_tokens": int(output.num_tokens),
                "original_visual_tokens": int(num_tokens),
                "compression_ratio": 1.0 - float(output.num_tokens) / float(num_tokens),
                "level_blocks": output.level_histogram(),
                "budget": allocation.summary(),
                "anchors_sorted": bool(
                    output.anchor_indices.numel() <= 1
                    or torch.all(output.anchor_indices[1:] >= output.anchor_indices[:-1])
                ),
            }
        )
    elif args.method == "tile":
        result = tile_dip_select(
            features,
            grid_h=grid_h,
            grid_w=grid_w,
            tile_size=int(args.tile_size),
            tile_size_w=int(args.tile_size_w) or None,
            budget=int(args.budget),
            keep_ratio=None,
        )
        checks.update(
            {
                "num_blocks": len(
                    plan_blocks(grid_h, grid_w, int(args.tile_size), int(args.tile_size_w) or None)
                ),
                "retained_tokens": int(result.total_tokens),
                "original_visual_tokens": int(num_tokens),
                "compression_ratio": 1.0 - float(result.total_tokens) / float(num_tokens),
                "level_blocks": {
                    "fine": int(result.tile_indices.numel()),
                    "medium": 0,
                    "coarse": 0,
                },
                "budget": result.summary(),
            }
        )
    else:
        checks.update(
            {
                "num_blocks": len(
                    plan_blocks(grid_h, grid_w, int(args.block_size), int(args.block_size_w) or None)
                ),
                "retained_tokens": int(args.image_token_length),
                "original_visual_tokens": int(args.image_token_length),
                "compression_ratio": 0.0,
                "level_blocks": {
                    "fine": len(
                        plan_blocks(
                            grid_h, grid_w, int(args.block_size), int(args.block_size_w) or None
                        )
                    ),
                    "medium": 0,
                    "coarse": 0,
                },
            }
        )

    return {
        "dry_run": True,
        "passed": True,
        "method": args.method,
        "args": args_dict,
        "checks": checks,
    }


def _run_real(args) -> dict:
    grid_h, grid_w, levels = _validate_args(args)
    bundle = load_local_llava(
        args.model_path,
        device=args.device,
        attn_implementation=args.attn_implementation,
        vision_tower=args.vision_tower or None,
    )
    recorder = install_method(
        bundle.model,
        args.method,
        budget=int(args.budget),
        block_size=int(args.block_size),
        block_size_w=int(args.block_size_w) or None,
        levels=levels,
        density=args.density,
        density_mode=args.density_mode,
        density_normalize=args.density_normalize,
        coarse_mode=args.coarse_mode,
        budget_alpha=float(args.budget_alpha),
        tile_size=int(args.tile_size),
        tile_size_w=int(args.tile_size_w) or None,
        tile_ratio=float(args.tile_ratio),
        weave_layer=int(args.weave_layer),
        image_token_start_index=int(args.image_token_start_index),
        image_token_length=int(args.image_token_length),
        grid_h=int(grid_h),
        grid_w=int(grid_w),
    )

    image = load_image(args.image)
    timer = PrefillTimer(enabled=torch.cuda.is_available())
    timer.install(bundle.model)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    started = time.time()
    generation = generate_single(
        bundle,
        image,
        args.question,
        max_new_tokens=int(args.max_new_tokens),
        conv_template=args.conv_template,
    )
    elapsed = time.time() - started

    peak_mb = 0.0
    if torch.cuda.is_available():
        peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    latency = timer.summary()
    retained, original = visual_counts(recorder, args.method, int(args.image_token_length))
    answer = generation["answer"]
    level_blocks = level_blocks_from_recorder(
        recorder,
        args.method,
        grid_h=grid_h,
        grid_w=grid_w,
        block_size=int(args.block_size),
        block_size_w=int(args.block_size_w) or None,
    )
    payload = {
        "dry_run": False,
        "method": args.method,
        "answer": answer,
        "answer_empty": len(answer) == 0,
        "retained_tokens": int(retained),
        "original_visual_tokens": int(original),
        "compression_ratio": (1.0 - float(retained) / float(original)) if original else 0.0,
        "peak_gpu_mem_mb": peak_mb,
        "prefill_latency_ms": float(latency.get("mean_ms", 0.0)),
        "prefill_latency": latency,
        "level_blocks": level_blocks,
        "levels": level_blocks,
        "samples_evaluated": 1,
        "prompt_tokens": generation.get("prompt_tokens"),
        "max_new_tokens": generation.get("max_new_tokens"),
        "elapsed_sec": elapsed,
        "grid": [int(grid_h), int(grid_w)],
        "args": vars(args),
    }
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        payload = _dry_run_payload(args) if args.dry_run else _run_real(args)
        text = json.dumps(payload, indent=2, sort_keys=True, default=str, ensure_ascii=False)
        print(text)
        if args.output:
            write_json(args.output, payload)
        return 0
    except (ValueError, AssertionError, RuntimeError, FileNotFoundError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
