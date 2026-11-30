#!/usr/bin/env python3
"""Offline local-manifest inference smoke test (vanilla / tile / weave).

Reads samples with ``weave/local_manifest.py``, runs the same hook installation
and generation path as ``scripts/run_weave_eval.py``, and reports accuracy plus
retention/efficiency statistics.  No HuggingFace Hub access or dataset download.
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

from scripts.run_weave_eval import PrefillTimer, write_json
from weave.blocks import infer_grid, parse_levels, plan_blocks
from weave.hooks import WeaveConfig, plan_weave_step
from weave.local_manifest import (
    DEFAULT_SCORING,
    SCORING_MODES,
    load_manifest,
    score_answer,
)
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
        description="Offline local-manifest smoke test for vanilla/tile/weave"
    )
    parser.add_argument("--manifest", required=True, help="local manifest JSON")
    parser.add_argument("--model-path", default="", help="local LLaVA checkpoint directory")
    parser.add_argument("--method", default="weave", choices=list(METHODS))
    parser.add_argument("--limit", type=int, default=None, help="first N samples only")
    parser.add_argument(
        "--scoring", default=DEFAULT_SCORING, choices=list(SCORING_MODES),
        help="textvqa (default, TextVQAAccuracyEvaluator) / exact / lenient",
    )
    parser.add_argument("--image-root", default="", help="override image directory/prefix")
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
    parser.add_argument("--dry-run", action="store_true", help="validate manifest/params only")
    return parser


def _resolve_grid(args) -> Tuple[int, int]:
    return infer_grid(
        int(args.image_token_length),
        int(args.grid_h) or None,
        int(args.grid_w) or None,
    )


def _validate_args(args) -> Tuple[int, int, Tuple[int, ...]]:
    if args.limit is not None and int(args.limit) < 0:
        raise ValueError("--limit must be non-negative or omitted")
    if int(args.budget) < 0:
        raise ValueError("--budget must be non-negative")
    if int(args.block_size) <= 0:
        raise ValueError("--block-size must be positive")
    if int(args.tile_size) <= 0:
        raise ValueError("--tile-size must be positive")
    if int(args.max_new_tokens) < 0:
        raise ValueError("--max-new-tokens must be non-negative")
    if float(args.tile_ratio) < 0.0 or float(args.tile_ratio) > 1.0:
        raise ValueError("--tile-ratio must be in [0, 1]")
    levels = parse_levels(args.levels)
    grid_h, grid_w = _resolve_grid(args)
    return grid_h, grid_w, levels


def _load_samples(args) -> list:
    return load_manifest(
        args.manifest,
        limit=args.limit,
        image_root=args.image_root or None,
    )


def _dry_run_payload(args) -> dict:
    grid_h, grid_w, levels = _validate_args(args)
    samples = _load_samples(args)
    missing = [str(sample.image_path) for sample in samples if not sample.image_path.is_file()]
    if missing:
        raise ValueError(
            "manifest references {} missing image(s), first: {}".format(
                len(missing), missing[0]
            )
        )

    num_tokens = int(grid_h) * int(grid_w)
    torch.manual_seed(int(args.seed))
    features = torch.randn(num_tokens, 16)
    checks: Dict[str, object] = {
        "grid": [int(grid_h), int(grid_w)],
        "num_visual_tokens": int(num_tokens),
        "samples_loaded": len(samples),
        "scoring": args.scoring,
        "scoring_smoke": {
            "exact_empty": score_answer("", [], mode="exact"),
            "lenient_empty": score_answer("", [""], mode="lenient"),
            "lenient_any": score_answer("Yes.", ["no", "yes"], mode="lenient"),
        },
    }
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
    _blocks, _counts, _density, allocation, output = plan_weave_step(features, cfg)
    checks["planned_weave"] = {
        "retained_tokens": int(output.num_tokens),
        "total_tokens": int(allocation.total_tokens),
        "budget": int(allocation.budget),
        "level_blocks": output.level_histogram(),
    }
    checks["num_blocks"] = len(plan_blocks(grid_h, grid_w, int(args.block_size), int(args.block_size_w) or None))
    return {
        "dry_run": True,
        "passed": True,
        "method": args.method,
        "manifest": str(Path(args.manifest).expanduser().resolve()),
        "samples_evaluated": len(samples),
        "accuracy": 0.0,
        "checks": checks,
        "args": vars(args),
    }


def _last_retained(recorder, method: str, original: int) -> int:
    if recorder is not None and recorder.last:
        if method == "weave":
            value = recorder.last.get("visual_tokens_kept")
            if value is not None:
                return int(value)
        if method == "tile":
            value = recorder.last.get("total_tokens")
            if value is not None:
                return int(value)
    return int(original)


def _run_real(args) -> dict:
    grid_h, grid_w, levels = _validate_args(args)
    samples = _load_samples(args)
    if not args.model_path:
        raise ValueError("--model-path is required (local directory)")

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
    timer = PrefillTimer(enabled=torch.cuda.is_available())
    timer.install(bundle.model)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    started = time.time()
    results = []
    correct = 0
    error_count = 0
    score_sum = 0.0
    for sample in samples:
        record = {
            "index": int(sample.index),
            "question_id": sample.question_id,
            "image_id": sample.image_id,
            "image_path": str(sample.image_path),
            "question": sample.question,
            "answers": list(sample.answers),
            "prediction": "",
            "score": 0.0,
            "correct": False,
            "retained_tokens": int(args.image_token_length),
            "level_blocks": {"fine": 0, "medium": 0, "coarse": 0},
        }
        try:
            image = load_image(sample.image_path)
            generation = generate_single(
                bundle,
                image,
                sample.question,
                max_new_tokens=int(args.max_new_tokens),
                conv_template=args.conv_template,
            )
            prediction = generation["answer"]
            record["prediction"] = prediction
            score = float(score_answer(prediction, sample.answers, mode=args.scoring))
            record["score"] = score
            record["correct"] = bool(score >= 1.0)
            record["retained_tokens"] = _last_retained(
                recorder, args.method, int(args.image_token_length)
            )
            record["level_blocks"] = level_blocks_from_recorder(
                recorder,
                args.method,
                grid_h=grid_h,
                grid_w=grid_w,
                block_size=int(args.block_size),
                block_size_w=int(args.block_size_w) or None,
            )
            correct += int(record["correct"])
            score_sum += score
        except Exception as exc:  # keep the smoke running, report the error
            error_count += 1
            record["error"] = "{}: {}".format(type(exc).__name__, exc)
        results.append(record)

    elapsed = time.time() - started
    peak_mb = 0.0
    if torch.cuda.is_available():
        peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    retained, original = visual_counts(
        recorder, args.method, int(args.image_token_length)
    )
    level_totals = {"fine": 0, "medium": 0, "coarse": 0}
    for record in results:
        for key in level_totals:
            level_totals[key] += int(record["level_blocks"].get(key, 0))
    n = max(1, len(results))
    payload = {
        "dry_run": False,
        "method": args.method,
        "manifest": str(Path(args.manifest).expanduser().resolve()),
        "limit": args.limit,
        "scoring": args.scoring,
        "samples_evaluated": len(results),
        "correct": int(correct),
        "accuracy": float(score_sum) / float(len(results)) if results else 0.0,
        "errors": int(error_count),
        "avg_retained_tokens": float(retained),
        "avg_original_visual_tokens": float(original),
        "compression_ratio": (1.0 - float(retained) / float(original)) if original else 0.0,
        "level_blocks_avg": {key: float(value) / float(n) for key, value in level_totals.items()},
        "peak_gpu_mem_mb": peak_mb,
        "prefill_latency": timer.summary(),
        "elapsed_sec": elapsed,
        "results": results,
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
