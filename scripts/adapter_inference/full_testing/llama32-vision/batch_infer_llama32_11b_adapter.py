#!/usr/bin/env python3
"""
Batch-generate Frame2KG predictions from HF Datasets test split using Llama 3.2 11B Vision + a PEFT adapter.

This is the Llama 3.2 11B Vision equivalent of batch_infer_qwen35_adapter.py:
- same dataset inputs
- same manifest/output layout
- same JSON extraction flow
- same adapter loading via PEFT
- same sequential, one-example-at-a-time inference loop

Llama 3.2 Vision uses `MllamaForConditionalGeneration` and `AutoProcessor`.
Unlike Qwen/Gemma, the official Llama 3.2 Vision prompt format does not support
a separate system role when an image is present, so this script preserves the
same system/user instruction text by prepending the system prompt to the user
message.

The image-budget control is also backend-specific: Mllama uses `max_image_tiles`
instead of Qwen's `max_pixels`. By default this script leaves Mllama at its
documented 4-tile maximum. If `--max_pixels` is supplied for command-line
compatibility with Qwen/Gemma runs, it is converted to the nearest Mllama tile
budget using the documented 448x448 tile size, capped at 4 tiles.

Example:
  python batch_infer_llama32_11b_adapter.py \
    --model meta-llama/Llama-3.2-11B-Vision-Instruct \
    --adapters /path/to/llama32-11b-vision-adapter \
    --out_dir preds_test_llama32_11b \
    --max_new_tokens 4096 \
    --resize_to_720p \
    --repetition_penalty 1.1 \
    --dtype fp16
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
from datasets import disable_caching, load_dataset
from PIL import Image, ImageOps
from peft import PeftModel
from transformers import AutoProcessor

SMART_QUOTES = {"\u2018": "'", "\u2019": "'", "\u201C": '"', "\u201D": '"'}

LLAMA32_11B_MODEL_ID = "meta-llama/Llama-3.2-11B-Vision-Instruct"
LLAMA32_11B_MODEL_ALIASES = {
    "11b": LLAMA32_11B_MODEL_ID,
    "vision-11b": LLAMA32_11B_MODEL_ID,
    "llama32-11b": LLAMA32_11B_MODEL_ID,
    "llama3.2-11b": LLAMA32_11B_MODEL_ID,
    "llama-3.2-11b": LLAMA32_11B_MODEL_ID,
    "llama32-11b-vision": LLAMA32_11B_MODEL_ID,
    "llama3.2-11b-vision": LLAMA32_11B_MODEL_ID,
    "llama-3.2-11b-vision": LLAMA32_11B_MODEL_ID,
    "llama32-11b-vision-instruct": LLAMA32_11B_MODEL_ID,
    "llama3.2-11b-vision-instruct": LLAMA32_11B_MODEL_ID,
    "llama-3.2-11b-vision-instruct": LLAMA32_11B_MODEL_ID,
    "meta-llama/llama-3.2-11b-vision-instruct": LLAMA32_11B_MODEL_ID,
}

SUPPORTED_MLLAMA_IMAGE_TILES = (1, 2, 3, 4)
DEFAULT_MAX_IMAGE_TILES = 4
MLLAMA_TILE_PIXELS = 448 * 448


def _normalise_json_text(s: str) -> str:
    s = s.replace("\ufeff", "")
    s = re.sub(r"```(?:json)?", "", s, flags=re.IGNORECASE)
    s = s.replace("<|begin_of_text|>", "").replace("<|end_of_text|>", "")
    s = s.replace("<|eot_id|>", "").replace("<|eom_id|>", "")
    s = s.replace("</s>", "")
    s = re.sub(
        r"<\|start_header_id\|>\s*assistant\s*<\|end_header_id\|>",
        "assistant",
        s,
        flags=re.IGNORECASE,
    )
    s = s.replace("<|start_header_id|>", "").replace("<|end_header_id|>", "")
    for k, v in SMART_QUOTES.items():
        s = s.replace(k, v)
    return s


def _slice_from_assistant(s: str) -> str:
    cut = 0
    for m in re.finditer(r"(?im)^\s*assistant\s*$", s):
        cut = m.end()
    return s[cut:] if cut else s


def first_json_object(text: str):
    """Extract the last JSON object that includes "nodes" or "edges"."""
    if not text:
        return None
    s = _normalise_json_text(text).strip()
    s = _slice_from_assistant(s)
    positions = [m.start() for m in re.finditer(r"\{", s)]
    for start in reversed(positions):
        depth = 0
        end = -1
        for i, ch in enumerate(s[start:], start=start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end == -1:
            continue
        cand = s[start:end]
        try:
            obj = json.loads(cand)
        except Exception:
            cand2 = re.sub(r",(\s*[}\]])", r"\1", cand)
            try:
                obj = json.loads(cand2)
            except Exception:
                continue
        if isinstance(obj, dict) and ("nodes" in obj or "edges" in obj):
            return obj
    return None


DEFAULT_SYSTEM_PROMPT = (
    'Return ONLY a valid JSON object with keys "nodes" and "edges". '
    'Use valid JSON: double-quoted keys/strings, no code fences, no prose. '
    'Schema - nodes:[{"id":"str","label":"str","location":"x1,y1,x2,y2,confidence","attributes":{...}}], '
    'edges:[{"predicate":"str","source":"node.id","target":"node.id"}].'
)


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _read_filearg_or_value(value: Optional[str], fallback: str) -> str:
    if not value:
        return fallback
    if value.startswith("FILE:"):
        return Path(value[5:]).read_text(encoding="utf-8")
    return value


def _select_dtype(name: str) -> torch.dtype:
    name = (name or "fp16").lower()
    if name in {"fp16", "float16", "half"}:
        return torch.float16
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def _resolve_model_id(model: str) -> str:
    return LLAMA32_11B_MODEL_ALIASES.get(model.lower(), model)


def _validate_max_image_tiles(value: int) -> int:
    if value not in SUPPORTED_MLLAMA_IMAGE_TILES:
        raise ValueError(
            f"Mllama max_image_tiles must be one of {SUPPORTED_MLLAMA_IMAGE_TILES}, got {value}"
        )
    return value


def _select_max_image_tiles(max_image_tiles: Optional[int], max_pixels: Optional[int]) -> int:
    if max_image_tiles is not None:
        return _validate_max_image_tiles(max_image_tiles)
    if max_pixels is not None:
        approx_tiles = max(1, math.ceil(max_pixels / MLLAMA_TILE_PIXELS))
        return _validate_max_image_tiles(min(approx_tiles, SUPPORTED_MLLAMA_IMAGE_TILES[-1]))
    return DEFAULT_MAX_IMAGE_TILES


def maybe_resize(image: Image.Image, to_720p: bool) -> Tuple[Image.Image, Tuple[int, int]]:
    """
    If to_720p: fit image inside 1280x720 preserving aspect ratio (no upscale).
    Returns (image, (w, h)).
    """
    image = image.convert("RGB") if image.mode != "RGB" else image
    if not to_720p:
        return image, image.size
    max_w, max_h = 1280, 720
    resized = ImageOps.contain(image, (max_w, max_h), Image.Resampling.LANCZOS)
    return resized, resized.size


def _resolve_mllama_generation_class():
    import transformers

    class_names = (
        "MllamaForConditionalGeneration",
        "AutoModelForImageTextToText",
    )
    errors = []
    for class_name in class_names:
        try:
            return getattr(transformers, class_name), class_name
        except Exception as exc:
            errors.append(f"{class_name}: {type(exc).__name__}: {exc}")
    raise ImportError(
        "Could not import a Mllama generation class. Tried "
        + ", ".join(class_names)
        + ". Errors: "
        + " | ".join(errors)
    )


def _load_processor(processor_id: str, max_image_tiles: int):
    variants = (
        {"max_image_tiles": max_image_tiles, "use_fast": True},
        {"max_image_tiles": max_image_tiles},
        {"use_fast": True},
        {},
    )
    last_exc: Optional[Exception] = None
    for kwargs in variants:
        try:
            proc = AutoProcessor.from_pretrained(processor_id, **kwargs)
            break
        except TypeError as exc:
            last_exc = exc
            continue
    else:
        if last_exc is not None:
            raise last_exc
        proc = AutoProcessor.from_pretrained(processor_id)

    image_processor = getattr(proc, "image_processor", None)
    if image_processor is not None and hasattr(image_processor, "max_image_tiles"):
        image_processor.max_image_tiles = max_image_tiles
    setattr(proc, "_frame2kg_max_image_tiles", max_image_tiles)
    return proc


def load_artifacts(
    model_id: str,
    adapters: str,
    processor_dir: Optional[str],
    max_image_tiles: int,
    dtype: torch.dtype,
):
    proc = _load_processor(processor_dir or model_id, max_image_tiles=max_image_tiles)

    if getattr(proc, "tokenizer", None) is not None:
        if proc.tokenizer.pad_token is None:
            proc.tokenizer.pad_token = proc.tokenizer.eos_token
        proc.tokenizer.padding_side = "left"

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    model_cls, requested_loader = _resolve_mllama_generation_class()

    try:
        model = model_cls.from_pretrained(
            model_id,
            torch_dtype=dtype,
            attn_implementation="flash_attention_2",
        )
    except Exception:
        model = model_cls.from_pretrained(
            model_id,
            torch_dtype=dtype,
        )

    model_cls_name = model.__class__.__name__
    if requested_loader != model_cls_name:
        model_cls_name = f"{requested_loader}->{model_cls_name}"

    model = PeftModel.from_pretrained(model, adapters)

    pad_id = getattr(proc.tokenizer, "pad_token_id", None)
    if pad_id is not None:
        model.config.pad_token_id = pad_id
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.pad_token_id = pad_id
            model.generation_config.use_cache = True
    model.eval()

    return model, proc, model_cls_name


def _merged_user_text(system_prompt: str, user_prompt: str) -> str:
    if system_prompt:
        return f"{system_prompt}\n\n{user_prompt}"
    return user_prompt


def build_inputs(proc: Any, image: Image.Image, system_prompt: str, user_prompt: str):
    chat = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": _merged_user_text(system_prompt, user_prompt)},
            ],
        }
    ]
    prompt = proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

    processor_kwargs = {
        "add_special_tokens": False,
    }
    max_image_tiles = getattr(proc, "_frame2kg_max_image_tiles", None)
    if max_image_tiles is not None:
        processor_kwargs["max_image_tiles"] = max_image_tiles

    try:
        inputs = proc(text=[prompt], images=[image], return_tensors="pt", padding=True, **processor_kwargs)
    except TypeError:
        inputs = proc(
            text=[prompt],
            images=[image],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
    inputs.pop("token_type_ids", None)
    return inputs


def extract_json(text: str) -> Tuple[Optional[dict], str]:
    obj = first_json_object(text)
    if isinstance(obj, dict):
        try:
            frag = json.dumps(obj, ensure_ascii=False)
        except Exception:
            frag = str(obj)
        return obj, frag
    return None, text


def _token_id_if_known(tokenizer: Any, token: str) -> Optional[int]:
    try:
        vocab = tokenizer.get_vocab()
        added_vocab = tokenizer.get_added_vocab()
        if token not in vocab and token not in added_vocab:
            return None
    except Exception:
        pass
    try:
        token_id = tokenizer.convert_tokens_to_ids(token)
    except Exception:
        return None
    if token_id is None:
        return None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    unk_token = getattr(tokenizer, "unk_token", None)
    if unk_id is not None and token_id == unk_id and token != unk_token:
        return None
    return token_id


def _append_eos_candidate(candidates: list[int], value: Any):
    if value is None:
        return
    if isinstance(value, (list, tuple, set)):
        for item in value:
            _append_eos_candidate(candidates, item)
        return
    try:
        item = int(value)
    except Exception:
        return
    if item not in candidates:
        candidates.append(item)


def _mllama_eos_ids(model: Any, proc: Any):
    eos_candidates: list[int] = []
    tokenizer = proc.tokenizer
    _append_eos_candidate(eos_candidates, _token_id_if_known(tokenizer, "<|eot_id|>"))
    _append_eos_candidate(eos_candidates, _token_id_if_known(tokenizer, "<|eom_id|>"))
    _append_eos_candidate(eos_candidates, getattr(tokenizer, "eos_token_id", None))
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        _append_eos_candidate(eos_candidates, getattr(generation_config, "eos_token_id", None))
    return eos_candidates if eos_candidates else None


class _SafeRepetitionPenaltyLogitsProcessor:
    """Repetition penalty that ignores multimodal sentinel ids outside text logits."""

    def __init__(self, penalty: float):
        if not isinstance(penalty, float) or penalty <= 0:
            raise ValueError(f"`repetition_penalty` must be a positive float, got {penalty!r}")
        self.penalty = penalty

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.penalty == 1.0:
            return scores

        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)

        vocab_size = scores.shape[-1]
        scores_processed = scores.clone()
        target_scores = scores_processed[:, -1, :] if scores_processed.dim() == 3 else scores_processed

        for batch_idx in range(input_ids.shape[0]):
            token_ids = input_ids[batch_idx]
            token_ids = token_ids[(token_ids >= 0) & (token_ids < vocab_size)]
            if token_ids.numel() == 0:
                continue
            token_ids = torch.unique(token_ids)
            token_scores = target_scores[batch_idx, token_ids]
            penalized = torch.where(
                token_scores < 0,
                token_scores * self.penalty,
                token_scores / self.penalty,
            )
            target_scores[batch_idx, token_ids] = penalized

        return scores_processed


@torch.inference_mode()
def generate_one(
    model,
    proc: Any,
    image: Image.Image,
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
    use_cache: bool,
):
    image = image.convert("RGB") if image.mode != "RGB" else image
    inputs = build_inputs(proc, image, system_prompt, user_prompt)
    inputs = {
        k: (v.to(model.device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in inputs.items()
    }

    eos_id = _mllama_eos_ids(model, proc)

    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "use_cache": use_cache,
        "eos_token_id": eos_id,
        "no_repeat_ngram_size": (no_repeat_ngram_size if no_repeat_ngram_size > 0 else None),
    }
    if repetition_penalty != 1.0:
        generate_kwargs["logits_processor"] = [
            _SafeRepetitionPenaltyLogitsProcessor(float(repetition_penalty))
        ]

    t0 = time.perf_counter()
    out = model.generate(**inputs, **generate_kwargs)
    t1 = time.perf_counter()

    out_cpu = out.to("cpu")
    prompt_len = inputs["input_ids"].shape[1]
    del out, inputs
    gc.collect()

    seq = out_cpu[0]
    gen_only = seq[prompt_len:].tolist()
    text = proc.tokenizer.decode(
        gen_only,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    num_tokens = int(len(gen_only))
    wall = t1 - t0
    tps = (num_tokens / wall) if (num_tokens and wall > 0) else None
    return text, wall, num_tokens, tps, prompt_len


def infer_ckpt_id(adapters_path: Path, explicit: Optional[str]) -> str:
    return explicit or adapters_path.name


def main():
    ap = argparse.ArgumentParser(description="HF Datasets batch inference for Frame2KG with Llama 3.2 11B Vision + PEFT.")
    ap.add_argument(
        "--model",
        type=str,
        default=LLAMA32_11B_MODEL_ID,
        help="HF model id/path or Llama 3.2 11B Vision alias: 11b, llama32-11b, llama32-11b-vision-instruct",
    )
    ap.add_argument("--adapters", type=str, required=True)
    ap.add_argument("--processor", type=str, default=None)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--ckpt_id", type=str, default=None)
    ap.add_argument(
        "--system_prompt",
        type=str,
        default=DEFAULT_SYSTEM_PROMPT,
        help='Use "FILE:path.txt" to load from file',
    )
    ap.add_argument(
        "--user_prompt",
        type=str,
        default="Extract data in JSON.",
        help='Use "FILE:path.txt" to load from file',
    )
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--max_items", type=int, default=None, help="Optional cap for quick runs")
    ap.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--no_repeat_ngram_size", type=int, default=0, help="0 disables; try 6-10 if loops persist")
    ap.add_argument("--resize_to_720p", action="store_true", help="Fit images inside 1280x720 at runtime")
    ap.add_argument(
        "--max_pixels",
        type=int,
        default=None,
        help="Compatibility with Qwen/Gemma scripts; converted to the nearest Mllama max_image_tiles",
    )
    ap.add_argument(
        "--max_image_tiles",
        type=int,
        default=None,
        choices=SUPPORTED_MLLAMA_IMAGE_TILES,
        help="Mllama image budget; default is the documented 4-tile maximum",
    )
    ap.add_argument("--gc_every", type=int, default=100, help="Run GC/empty_cache every N items")
    ap.add_argument(
        "--split",
        type=str,
        default="testing",
        help="HF dataset split to use (e.g., testing, validation, validation_dev)",
    )
    args = ap.parse_args()

    dev = _device()
    disable_caching()

    dtype = _select_dtype(args.dtype)
    model_id = _resolve_model_id(args.model)
    processor_id = _resolve_model_id(args.processor) if args.processor else None
    max_image_tiles = _select_max_image_tiles(args.max_image_tiles, args.max_pixels)
    model, proc, model_cls_name = load_artifacts(
        model_id,
        args.adapters,
        processor_id,
        max_image_tiles,
        dtype,
    )
    model.to(dev)

    system_prompt = _read_filearg_or_value(args.system_prompt, DEFAULT_SYSTEM_PROMPT)
    user_prompt = _read_filearg_or_value(args.user_prompt, "Extract data in JSON.")

    ds = load_dataset("lewiswatson/Frame2KG-YC2")[args.split]
    n_total = len(ds)
    n = n_total if args.max_items is None else min(args.max_items, n_total)
    print(f"[INFO] Split={args.split} items: {n_total}  (processing: {n})")
    print(f"[INFO] Loader: {model_cls_name}")
    print(f"[INFO] Mllama max_image_tiles={max_image_tiles}")
    print("[INFO] Llama 3.2 Vision prompt format: system prompt text is prepended to the user message.")

    out_root = Path(args.out_dir).expanduser().resolve()
    adapters_path = Path(args.adapters).expanduser().resolve()
    ckpt_id = infer_ckpt_id(adapters_path, args.ckpt_id)
    pred_dir = out_root / ckpt_id
    pred_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = pred_dir / "manifest.csv"
    fieldnames = [
        "pred_path",
        "raw_path",
        "json_valid",
        "video_id",
        "frame_number",
        "ckpt_id",
        "model_id",
        "model_loader",
        "adapters_path",
        "processor_override",
        "device",
        "dtype",
        "img_w",
        "img_h",
        "prompt_len",
        "gen_wall_time_s",
        "num_new_tokens",
        "decode_tps",
        "timestamp_epoch",
    ]
    with open(manifest_path, "w", encoding="utf-8", newline="") as mf:
        writer = csv.DictWriter(mf, fieldnames=fieldnames)
        writer.writeheader()

        for i in range(n):
            ex = ds[i]
            video_id: str = ex["video_id"]
            frame_number: int = int(ex["frame_number"])
            raw_image: Image.Image = ex["image"]

            image, (img_w, img_h) = maybe_resize(raw_image, args.resize_to_720p)

            try:
                text, wall, num_tokens, tps, prompt_len = generate_one(
                    model,
                    proc,
                    image,
                    system_prompt,
                    user_prompt,
                    args.max_new_tokens,
                    args.repetition_penalty,
                    args.no_repeat_ngram_size,
                    use_cache=True,
                )
            except Exception as e:
                print(f"[ERROR] generate failed idx={i} ({video_id}:{frame_number}): {e}")
                _empty_cache()
                gc.collect()
                continue

            parsed, fragment = extract_json(text)
            json_valid = parsed is not None

            stem = f"{video_id}.{frame_number}"
            out_json = pred_dir / f"{stem}.json"
            out_raw = pred_dir / f"{stem}.raw.txt"

            if json_valid:
                out_json.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
                raw_path = ""
            else:
                out_raw.write_text(fragment, encoding="utf-8")
                raw_path = str(out_raw)

            writer.writerow(
                {
                    "pred_path": str(out_json) if json_valid else "",
                    "raw_path": raw_path,
                    "json_valid": int(json_valid),
                    "video_id": video_id,
                    "frame_number": frame_number,
                    "ckpt_id": ckpt_id,
                    "model_id": model_id,
                    "model_loader": model_cls_name,
                    "adapters_path": str(adapters_path),
                    "processor_override": str(processor_id or ""),
                    "device": dev,
                    "dtype": str(dtype).replace("torch.", ""),
                    "img_w": img_w,
                    "img_h": img_h,
                    "prompt_len": prompt_len,
                    "gen_wall_time_s": f"{wall:.6f}",
                    "num_new_tokens": num_tokens if num_tokens is not None else "",
                    "decode_tps": f"{tps:.3f}" if tps is not None else "",
                    "timestamp_epoch": f"{time.time():.3f}",
                }
            )

            status = "OK " if json_valid else "BAD"
            print(
                f"[{i + 1:>5}/{n}] {status} {video_id}:{frame_number} -> "
                f"{out_json.name if json_valid else out_raw.name} "
                f"(img {img_w}x{img_h}, prompt_len={prompt_len}, tokens={num_tokens}, {wall:.2f}s)"
            )

            if args.gc_every > 0 and (i + 1) % args.gc_every == 0:
                _empty_cache()
                gc.collect()

    print(f"[DONE] Wrote predictions to {pred_dir}")
    print(f"[DONE] Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
