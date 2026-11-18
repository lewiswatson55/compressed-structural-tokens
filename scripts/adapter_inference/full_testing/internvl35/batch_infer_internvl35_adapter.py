#!/usr/bin/env python3
"""
Batch-generate Frame2KG predictions from HF Datasets test split using InternVL3.5-HF models + a PEFT adapter.

This is the InternVL3.5-HF equivalent of batch_infer_qwen35_adapter.py:
- same dataset inputs
- same manifest/output layout
- same JSON extraction flow
- same adapter loading via PEFT
- same sequential, one-example-at-a-time inference loop

InternVL3.5-HF uses the standard Transformers image-text-to-text path:
`AutoProcessor` + `AutoModelForImageTextToText`. The aliases `1b`, `2b`, and
`4b` resolve to the corresponding `OpenGVLab/InternVL3_5-*-HF` checkpoints.

The default `max_patches=4` gives 4 * 256 = 1024 visual tokens, which is the
closest InternVL patch budget to the Qwen/Gemma default visual-token budget of
1120 without exceeding the upstream InternVL patch range.

Examples:
  python batch_infer_internvl35_adapter.py \
    --model 1b \
    --adapters /path/to/internvl35-1b-adapter \
    --out_dir preds_test_internvl35_1b \
    --max_new_tokens 4096 \
    --resize_to_720p \
    --repetition_penalty 1.1 \
    --dtype fp16

  python batch_infer_internvl35_adapter.py --model 2b ...
  python batch_infer_internvl35_adapter.py --model 4b ...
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
from transformers import AutoModelForImageTextToText, AutoProcessor

SMART_QUOTES = {"\u2018": "'", "\u2019": "'", "\u201C": '"', "\u201D": '"'}

INTERNVL35_MODEL_ALIASES = {
    "1b": "OpenGVLab/InternVL3_5-1B-HF",
    "internvl35-1b": "OpenGVLab/InternVL3_5-1B-HF",
    "internvl3.5-1b": "OpenGVLab/InternVL3_5-1B-HF",
    "internvl3_5-1b": "OpenGVLab/InternVL3_5-1B-HF",
    "opengvlab/internvl3_5-1b-hf": "OpenGVLab/InternVL3_5-1B-HF",
    "2b": "OpenGVLab/InternVL3_5-2B-HF",
    "internvl35-2b": "OpenGVLab/InternVL3_5-2B-HF",
    "internvl3.5-2b": "OpenGVLab/InternVL3_5-2B-HF",
    "internvl3_5-2b": "OpenGVLab/InternVL3_5-2B-HF",
    "opengvlab/internvl3_5-2b-hf": "OpenGVLab/InternVL3_5-2B-HF",
    "4b": "OpenGVLab/InternVL3_5-4B-HF",
    "internvl35-4b": "OpenGVLab/InternVL3_5-4B-HF",
    "internvl3.5-4b": "OpenGVLab/InternVL3_5-4B-HF",
    "internvl3_5-4b": "OpenGVLab/InternVL3_5-4B-HF",
    "opengvlab/internvl3_5-4b-hf": "OpenGVLab/InternVL3_5-4B-HF",
}

DEFAULT_MAX_PATCHES = 4
MAX_ALLOWED_PATCHES = 12
QWEN_VISUAL_TOKEN_PIXELS = 28 * 28
INTERNVL_TOKENS_PER_PATCH = 256


def _normalise_json_text(s: str) -> str:
    s = s.replace("\ufeff", "")
    s = re.sub(r"```(?:json)?", "", s, flags=re.IGNORECASE)
    s = s.replace("<|im_start|>", "").replace("<|im_end|>", "")
    s = s.replace("<|end|>", "").replace("</s>", "")
    for k, v in SMART_QUOTES.items():
        s = s.replace(k, v)
    return s


def _slice_from_assistant(s: str) -> str:
    cut = 0
    for m in re.finditer(r"(?im)^\s*assistant\s$", s):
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
    return INTERNVL35_MODEL_ALIASES.get(model.lower(), model)


def _validate_max_patches(value: int) -> int:
    if not (1 <= value <= MAX_ALLOWED_PATCHES):
        raise ValueError(f"InternVL max_patches must be in [1, {MAX_ALLOWED_PATCHES}], got {value}")
    return value


def _select_max_patches(max_patches: Optional[int], max_pixels: Optional[int]) -> int:
    if max_patches is not None:
        return _validate_max_patches(max_patches)
    if max_pixels is not None:
        target_visual_tokens = max(1, math.ceil(max_pixels / QWEN_VISUAL_TOKEN_PIXELS))
        patches = max(1, math.ceil(target_visual_tokens / INTERNVL_TOKENS_PER_PATCH))
        return _validate_max_patches(min(patches, MAX_ALLOWED_PATCHES))
    return DEFAULT_MAX_PATCHES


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


def _set_max_patches(proc: Any, max_patches: int):
    image_processor = getattr(proc, "image_processor", None)
    if image_processor is not None and hasattr(image_processor, "max_patches"):
        image_processor.max_patches = max_patches


def load_artifacts(
    model_id: str,
    adapters: str,
    processor_dir: Optional[str],
    max_patches: int,
    dtype: torch.dtype,
):
    proc = AutoProcessor.from_pretrained(processor_dir or model_id, trust_remote_code=True)
    _set_max_patches(proc, max_patches)

    if getattr(proc, "tokenizer", None) is not None:
        if proc.tokenizer.pad_token is None:
            proc.tokenizer.pad_token = proc.tokenizer.eos_token
        proc.tokenizer.padding_side = "left"

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model_cls_name = model.__class__.__name__
    model = PeftModel.from_pretrained(model, adapters)

    pad_id = getattr(proc.tokenizer, "pad_token_id", None)
    if pad_id is not None:
        model.config.pad_token_id = pad_id
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.pad_token_id = pad_id
            model.generation_config.use_cache = True
    model.eval()

    return model, proc, model_cls_name


def build_inputs(proc: Any, image: Image.Image, system_prompt: str, user_prompt: str):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": f"{system_prompt}\n\n{user_prompt}"},
            ],
        }
    ]
    return proc.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )


def extract_json(text: str) -> Tuple[Optional[dict], str]:
    obj = first_json_object(text)
    if isinstance(obj, dict):
        try:
            frag = json.dumps(obj, ensure_ascii=False)
        except Exception:
            frag = str(obj)
        return obj, frag
    return None, text


def _internvl_eos_ids(model: Any, proc: Any):
    eos_candidates: list[int] = []
    tokenizer = proc.tokenizer
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if im_end_id is not None and im_end_id != unk_id:
        eos_candidates.append(int(im_end_id))
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_candidates.append(int(tokenizer.eos_token_id))
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        config_eos = getattr(generation_config, "eos_token_id", None)
        if isinstance(config_eos, list):
            eos_candidates.extend(int(e) for e in config_eos if e is not None)
        elif config_eos is not None:
            eos_candidates.append(int(config_eos))
    return list(dict.fromkeys(eos_candidates)) if eos_candidates else None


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
    dtype: torch.dtype,
):
    image = image.convert("RGB") if image.mode != "RGB" else image
    inputs = build_inputs(proc, image, system_prompt, user_prompt)
    inputs = inputs.to(model.device, dtype=dtype)
    eos_id = _internvl_eos_ids(model, proc)

    t0 = time.perf_counter()
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        use_cache=use_cache,
        eos_token_id=eos_id,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=(no_repeat_ngram_size if no_repeat_ngram_size > 0 else None),
    )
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
    ap = argparse.ArgumentParser(description="HF Datasets batch inference for Frame2KG with InternVL3.5-HF + PEFT.")
    ap.add_argument(
        "--model",
        type=str,
        default="1b",
        help="HF model id/path or InternVL3.5-HF alias: 1b, 2b, 4b",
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
        help="Compatibility with Qwen scripts; converted to the nearest InternVL max_patches budget",
    )
    ap.add_argument(
        "--max_patches",
        type=int,
        default=None,
        help="InternVL image patch budget; default mirrors Qwen/Gemma visual-token budget as closely as possible",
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
    max_patches = _select_max_patches(args.max_patches, args.max_pixels)
    model, proc, model_cls_name = load_artifacts(
        model_id,
        args.adapters,
        processor_id,
        max_patches,
        dtype,
    )
    model.to(dev)

    system_prompt = _read_filearg_or_value(args.system_prompt, DEFAULT_SYSTEM_PROMPT)
    user_prompt = _read_filearg_or_value(args.user_prompt, "Extract data in JSON.")

    ds = load_dataset("lewiswatson/Frame2KG-YC2")[args.split]
    n_total = len(ds)
    n = n_total if args.max_items is None else min(args.max_items, n_total)
    print(f"[INFO] Split={args.split} items: {n_total}  (processing: {n})")
    print(f"[INFO] Loader: AutoModelForImageTextToText->{model_cls_name}")
    print(f"[INFO] InternVL max_patches={max_patches}")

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
                    dtype=dtype,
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
