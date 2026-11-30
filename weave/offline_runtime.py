"""Offline-only local runtime shared by the smoke scripts.

No HuggingFace Hub access is allowed here: the module forces the offline
environment variables before transformers is imported, requires a local model
directory, and passes ``local_files_only=True`` to every ``from_pretrained``
call it can control (the repository CLIP tower loader is patched temporarily).
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch

from .blocks import COARSE, FINE, MEDIUM, infer_grid, plan_blocks
from .hooks import (
    GranularityRecorder,
    WeaveConfig,
    install_tile,
    install_vanilla,
    install_weave,
)

# Must be set before any transformers/llava import in the process.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


@dataclass
class LocalModelBundle:
    model: torch.nn.Module
    tokenizer: object
    image_processor: object
    device: str
    model_path: str


@contextmanager
def _local_clip_only():
    """Force ``local_files_only=True`` on the CLIP loaders used by LLaVA."""
    from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel

    targets = (CLIPVisionModel, CLIPVisionConfig, CLIPImageProcessor)
    originals = [(cls, cls.from_pretrained) for cls in targets]
    try:
        for cls, original in originals:
            def patched(*args, __original=original, **kwargs):
                kwargs.setdefault("local_files_only", True)
                return __original(*args, **kwargs)

            cls.from_pretrained = patched
        yield
    finally:
        for cls, original in originals:
            cls.from_pretrained = original


def _require_local_dir(model_path) -> Path:
    path = Path(str(model_path)).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(
            "offline smoke requires a local model directory, got {!r}; "
            "Hub ids and downloads are not supported".format(str(model_path))
        )
    if not (path / "config.json").is_file():
        raise ValueError("local model directory has no config.json: {}".format(path))
    return path


def _require_local_clip_dir(vision_tower) -> Path:
    path = Path(str(vision_tower)).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(
            "offline mode requires a local CLIP directory for --vision-tower, "
            "got {!r}".format(str(vision_tower))
        )
    if not (path / "config.json").is_file():
        raise ValueError("local CLIP directory has no config.json: {}".format(path))
    return path


def load_local_llava(
    model_path,
    device: str = "cuda:0",
    attn_implementation: str = "sdpa",
    vision_tower: Optional[str] = None,
) -> LocalModelBundle:
    """Load a LLaVA checkpoint strictly from a local directory.

    ``vision_tower`` may point at a local CLIP directory; it overrides
    ``mm_vision_tower`` before the vision tower is constructed, because
    ``HF_HUB_OFFLINE=1`` alone does not rewrite a Hub name to a local path.
    """
    path = _require_local_dir(model_path)
    tower_path = _require_local_clip_dir(vision_tower) if vision_tower else None
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")

    from transformers import AutoTokenizer
    from llava.constants import (
        DEFAULT_IMAGE_PATCH_TOKEN,
        DEFAULT_IM_END_TOKEN,
        DEFAULT_IM_START_TOKEN,
    )
    from llava.model.language_model.llava_llama import (
        LlavaConfig,
        LlavaLlamaForCausalLM,
    )

    dtype = torch.float32 if str(device) == "cpu" else torch.float16
    device_map = {"": str(device)}
    tokenizer = AutoTokenizer.from_pretrained(
        str(path), use_fast=False, local_files_only=True
    )
    config = LlavaConfig.from_pretrained(str(path), local_files_only=True)
    if tower_path is not None:
        config.mm_vision_tower = str(tower_path)
    with _local_clip_only():
        model = LlavaLlamaForCausalLM.from_pretrained(
            str(path),
            config=config,
            low_cpu_mem_usage=True,
            torch_dtype=dtype,
            device_map=device_map,
            local_files_only=True,
            attn_implementation=attn_implementation,
        )
        mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
        mm_use_im_patch_token = getattr(model.config, "mm_use_im_patch_token", True)
        if mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if mm_use_im_start_end:
            tokenizer.add_tokens(
                [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True
            )
        model.resize_token_embeddings(len(tokenizer))

        vision_tower = model.get_vision_tower()
        if vision_tower is None:
            raise ValueError("checkpoint has no vision tower (not a LLaVA model)")
        if not vision_tower.is_loaded:
            vision_tower.load_model(device_map=device)
        vision_tower.to(device=str(device), dtype=dtype)
        image_processor = vision_tower.image_processor

    model.eval()
    return LocalModelBundle(
        model=model,
        tokenizer=tokenizer,
        image_processor=image_processor,
        device=str(device),
        model_path=str(path),
    )


def load_image(path):
    from PIL import Image

    with Image.open(str(path)) as image:
        return image.convert("RGB")


def build_prompt(question: str, conv_template: str = "vicuna_v1") -> str:
    from llava.constants import DEFAULT_IMAGE_TOKEN
    from llava.conversation import conv_templates

    if conv_template not in conv_templates:
        raise ValueError(
            "unknown conv_template {!r}; available: {}".format(
                conv_template, ", ".join(sorted(conv_templates))
            )
        )
    question = "" if question is None else str(question)
    if DEFAULT_IMAGE_TOKEN not in question:
        question = DEFAULT_IMAGE_TOKEN + "\n" + question
    conv = conv_templates[conv_template].copy()
    conv.append_message(conv.roles[0], question)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


def generate_single(
    bundle: LocalModelBundle,
    image,
    question: str,
    max_new_tokens: int = 32,
    conv_template: str = "vicuna_v1",
) -> dict:
    """Run one LLaVA prefill+decode; returns the answer and prompt metadata."""
    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.mm_utils import process_images, tokenizer_image_token

    prompt = build_prompt(question, conv_template=conv_template)
    input_ids = tokenizer_image_token(
        prompt, bundle.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0)
    input_ids = input_ids.to(bundle.device)

    image_tensor = process_images([image], bundle.image_processor, bundle.model.config)
    if isinstance(image_tensor, list):
        image_tensor = [
            tensor.to(dtype=bundle.model.dtype, device=bundle.device)
            for tensor in image_tensor
        ]
    else:
        image_tensor = image_tensor.to(
            dtype=bundle.model.dtype, device=bundle.device
        )

    with torch.inference_mode():
        output_ids = bundle.model.generate(
            input_ids,
            images=image_tensor,
            image_sizes=[image.size],
            do_sample=False,
            temperature=0.0,
            max_new_tokens=int(max_new_tokens),
            use_cache=True,
        )
    answer = bundle.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
    return {
        "answer": answer.strip(),
        "prompt_tokens": int(input_ids.shape[1]),
        "max_new_tokens": int(max_new_tokens),
    }


def install_method(
    model,
    method: str,
    *,
    budget: int = 128,
    block_size: int = 4,
    block_size_w: Optional[int] = None,
    levels: Sequence[int] = (FINE, MEDIUM, COARSE),
    density: str = "dispersion",
    density_mode: str = "variance",
    density_normalize: str = "minmax",
    coarse_mode: str = "mean",
    budget_alpha: float = 0.5,
    tile_size: int = 4,
    tile_size_w: Optional[int] = None,
    tile_ratio: float = 0.0,
    weave_layer: int = 2,
    image_token_start_index: int = 35,
    image_token_length: int = 576,
    grid_h: Optional[int] = None,
    grid_w: Optional[int] = None,
):
    """Install vanilla/tile/weave exactly like ``run_weave_eval.py`` does."""
    method = str(method).lower()
    if method == "vanilla":
        install_vanilla(model)
        return None
    if method == "weave":
        cfg = WeaveConfig(
            block_size=int(block_size),
            block_size_w=int(block_size_w) if block_size_w else None,
            budget=int(budget),
            levels=levels,
            density_metric=density,
            dispersion_mode=density_mode,
            density_normalize=density_normalize,
            coarse_mode=coarse_mode,
            budget_alpha=float(budget_alpha),
            layer=int(weave_layer),
            image_token_start_index=int(image_token_start_index),
            image_token_length=int(image_token_length),
            grid_h=int(grid_h) if grid_h else None,
            grid_w=int(grid_w) if grid_w else None,
        )
        return install_weave(model, cfg)

    from baselines.tile_dip import TileDIPConfig

    from .blocks import infer_grid

    resolved_h, resolved_w = infer_grid(
        int(image_token_length),
        int(grid_h) if grid_h else None,
        int(grid_w) if grid_w else None,
    )
    if float(tile_ratio) > 0.0:
        tile_budget = max(
            1, int(round(float(tile_ratio) * float(resolved_h * resolved_w)))
        )
    else:
        tile_budget = int(budget)
    tile_cfg = TileDIPConfig(
        tile_size=int(tile_size),
        tile_size_w=int(tile_size_w) if tile_size_w else None,
        budget=tile_budget,
        keep_ratio=float(tile_ratio) if float(tile_ratio) > 0 else 0.2222,
        layer=int(weave_layer),
        image_token_start_index=int(image_token_start_index),
        image_token_length=int(image_token_length),
        grid_h=int(resolved_h),
        grid_w=int(resolved_w),
        density_metric=density,
        dispersion_mode=density_mode,
    )
    cfg = WeaveConfig(
        block_size=int(block_size),
        block_size_w=int(block_size_w) if block_size_w else None,
        budget=int(tile_budget),
        image_token_start_index=int(image_token_start_index),
        image_token_length=int(image_token_length),
        layer=int(weave_layer),
        grid_h=int(resolved_h),
        grid_w=int(resolved_w),
    )
    return install_tile(model, tile_cfg=tile_cfg, cfg=cfg)


def _empty_levels() -> dict:
    return {"fine": 0, "medium": 0, "coarse": 0}


def level_blocks_from_recorder(
    recorder: Optional[GranularityRecorder],
    method: str,
    *,
    grid_h: int,
    grid_w: int,
    block_size: int = 4,
    block_size_w: Optional[int] = None,
) -> dict:
    """Per-level block counts actually used for the last generation."""
    levels = _empty_levels()
    method = str(method).lower()
    if method == "weave" and recorder is not None and recorder.last:
        raw = recorder.last.get("levels") or {}
        for key in levels:
            levels[key] = int(raw.get(key, 0))
        return levels
    if method == "tile" and recorder is not None and recorder.last:
        levels["fine"] = int(recorder.last.get("selected_tiles", 0))
        return levels
    if method == "vanilla":
        levels["fine"] = int(len(plan_blocks(grid_h, grid_w, block_size, block_size_w)))
    return levels


def visual_counts(
    recorder: Optional[GranularityRecorder],
    method: str,
    original_visual_tokens: int,
) -> Tuple[int, int]:
    """(retained, original) visual-token counts for the last call."""
    if recorder is not None and recorder.calls:
        summary = recorder.summary()
        return int(round(summary["avg_kept_tokens"])), int(
            round(summary["avg_original_visual_tokens"])
        )
    if str(method).lower() == "vanilla":
        return int(original_visual_tokens), int(original_visual_tokens)
    return 0, int(original_visual_tokens)
