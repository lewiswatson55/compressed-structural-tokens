#!/usr/bin/env python3
"""
Batch-generate Frame2KG textual compressed-token predictions from HF Datasets
using Qwen 3.x VL models + a PEFT adapter.

This matches the compressed-token inference layout, but intentionally treats the
graph delimiters as ordinary text. It does not load a custom tokenizer extension
from the adapter, does not resize token embeddings, and does not use
<|end_graph|> as an EOS token.
"""

from __future__ import annotations

import argparse
import csv
import gc
import time
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
from PIL import Image, ImageOps

TEXTUAL_CT_SYSTEM_PROMPT = (
    "You are a VLM that outputs ONLY one Frame2KG compressed graph string. "
    "Use these delimiter strings exactly as plain text: "
    "<|graph|>, <|nodes|>, <|node|>, <|id|>, <|label|>, <|bbox|>, <|conf|>, <|attrs|>, "
    "<|edges|>, <|edge|>, <|src|>, <|pred|>, <|tgt|>, <|end_graph|>. "
    "Do not output JSON, code fences, role tags, prefixes, suffixes, or prose. "
    "The first text must be <|graph|>, and the last text must be <|end_graph|>."
)

TEXTUAL_CT_USER_PROMPT = "Extract data as a compressed graph string."


def extract_compressed_graph(text: str) -> Tuple[Optional[str], str]:
    if not text:
        return None, ""
    start = text.find("<|graph|>")
    end = text.find("<|end_graph|>", start if start >= 0 else 0)
    if start >= 0 and end >= 0:
        end += len("<|end_graph|>")
        graph = text[start:end].strip()
        return graph, graph
    return None, text.strip()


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


def maybe_resize(image: Image.Image, to_720p: bool) -> Tuple[Image.Image, Tuple[int, int]]:
    image = image.convert("RGB") if image.mode != "RGB" else image
    if not to_720p:
        return image, image.size
    resized = ImageOps.contain(image, (1280, 720), Image.Resampling.LANCZOS)
    return resized, resized.size


def _resolve_qwen_generation_class():
    import transformers

    class_names = (
        "Qwen3_5ForConditionalGeneration",
        "Qwen3VLForConditionalGeneration",
    )
    errors = []
    for class_name in class_names:
        try:
            return getattr(transformers, class_name), class_name
        except Exception as exc:
            errors.append(f"{class_name}: {type(exc).__name__}: {exc}")
    from transformers import AutoModelForImageTextToText

    return AutoModelForImageTextToText, f"AutoModelForImageTextToText fallback ({' | '.join(errors)})"


def load_artifacts(
    model_id: str,
    adapters: str,
    processor_dir: Optional[str],
    max_pixels: Optional[int],
    dtype: torch.dtype,
):
    from peft import PeftModel
    from transformers import AutoProcessor

    default_max_pixels = 1120 * 28 * 28
    min_pixels = 256 * 28 * 28
    processor_source = processor_dir or model_id

    try:
        proc = AutoProcessor.from_pretrained(
            processor_source,
            min_pixels=min_pixels,
            max_pixels=max_pixels or default_max_pixels,
            use_fast=True,
        )
    except TypeError:
        proc = AutoProcessor.from_pretrained(
            processor_source,
            min_pixels=min_pixels,
            max_pixels=max_pixels or default_max_pixels,
        )

    if getattr(proc, "tokenizer", None) is not None:
        if proc.tokenizer.pad_token is None:
            proc.tokenizer.pad_token = proc.tokenizer.eos_token
        proc.tokenizer.padding_side = "left"

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    model_cls, model_cls_name = _resolve_qwen_generation_class()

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

    model = PeftModel.from_pretrained(model, adapters)

    pad_id = getattr(proc.tokenizer, "pad_token_id", None)
    if pad_id is not None:
        model.config.pad_token_id = pad_id
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.pad_token_id = pad_id
            model.generation_config.use_cache = True
    model.eval()

    return model, proc, model_cls_name, processor_source


def build_inputs(proc: Any, image: Image.Image, system_prompt: str, user_prompt: str):
    chat = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user_prompt},
            ],
        },
    ]

    template_kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    try:
        prompt = proc.apply_chat_template(chat, **template_kwargs)
    except TypeError:
        template_kwargs.pop("enable_thinking", None)
        prompt = proc.apply_chat_template(chat, **template_kwargs)

    inputs = proc(text=[prompt], images=[image], return_tensors="pt", padding=True)
    inputs.pop("token_type_ids", None)
    return inputs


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

    eos_candidates = []
    try:
        eos_candidates.append(proc.tokenizer.convert_tokens_to_ids("<|im_end|>"))
    except Exception:
        pass
    if getattr(proc.tokenizer, "eos_token_id", None) is not None:
        eos_candidates.append(proc.tokenizer.eos_token_id)
    eos_candidates = [e for e in eos_candidates if e is not None]
    eos_id = eos_candidates if eos_candidates else None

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
    ap = argparse.ArgumentParser(
        description="HF Datasets batch inference for Frame2KG textual compressed tokens with Qwen 3.x VL + PEFT."
    )
    ap.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--adapters", type=str, required=True)
    ap.add_argument("--processor", type=str, default=None)
    ap.add_argument("--dataset", type=str, default="lewiswatson/Frame2KG-YC2")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--ckpt_id", type=str, default=None)
    ap.add_argument(
        "--system_prompt",
        type=str,
        default=TEXTUAL_CT_SYSTEM_PROMPT,
        help='Use "FILE:path.txt" to load from file',
    )
    ap.add_argument(
        "--user_prompt",
        type=str,
        default=TEXTUAL_CT_USER_PROMPT,
        help='Use "FILE:path.txt" to load from file',
    )
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--max_items", type=int, default=None, help="Optional cap for quick runs")
    ap.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--no_repeat_ngram_size", type=int, default=0, help="0 disables; try 6-10 if loops persist")
    ap.add_argument("--resize_to_720p", action="store_true", help="Fit images inside 1280x720 at runtime")
    ap.add_argument("--max_pixels", type=int, default=None, help="Override processor max_pixels")
    ap.add_argument("--gc_every", type=int, default=100, help="Run GC/empty_cache every N items")
    ap.add_argument("--num_shards", type=int, default=1, help="Split the selected dataset items into this many shards")
    ap.add_argument("--shard_index", type=int, default=0, help="Zero-based shard index to process")
    ap.add_argument(
        "--split",
        type=str,
        default="testing",
        help="HF dataset split to use (e.g., testing, validation, validation_dev)",
    )
    args = ap.parse_args()

    from datasets import disable_caching, load_dataset

    dev = _device()
    disable_caching()

    dtype = _select_dtype(args.dtype)
    model, proc, model_cls_name, processor_source = load_artifacts(
        args.model,
        args.adapters,
        args.processor,
        args.max_pixels,
        dtype,
    )
    model.to(dev)

    system_prompt = _read_filearg_or_value(args.system_prompt, TEXTUAL_CT_SYSTEM_PROMPT)
    user_prompt = _read_filearg_or_value(args.user_prompt, TEXTUAL_CT_USER_PROMPT)

    ds = load_dataset(args.dataset)[args.split]
    n_total = len(ds)
    n = n_total if args.max_items is None else min(args.max_items, n_total)
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard_index must satisfy 0 <= shard_index < num_shards")
    shard_base = n // args.num_shards
    shard_remainder = n % args.num_shards
    shard_start = args.shard_index * shard_base + min(args.shard_index, shard_remainder)
    shard_len = shard_base + (1 if args.shard_index < shard_remainder else 0)
    shard_stop = shard_start + shard_len
    selected_indices = list(range(shard_start, shard_stop))
    print(f"[INFO] Dataset={args.dataset} split={args.split} items: {n_total}  (processing: {n})")
    if args.num_shards > 1:
        print(
            f"[INFO] Shard {args.shard_index + 1}/{args.num_shards}: "
            f"indices [{shard_start}, {shard_stop})  (processing: {len(selected_indices)})"
        )
    print(f"[INFO] Loader: {model_cls_name}")
    print(f"[INFO] Processor/tokenizer: {processor_source}")
    print("[INFO] Textual CT mode: no custom tokenizer extension, no embedding resize")

    out_root = Path(args.out_dir).expanduser().resolve()
    adapters_path = Path(args.adapters).expanduser().resolve()
    ckpt_id = infer_ckpt_id(adapters_path, args.ckpt_id)
    pred_dir = out_root / ckpt_id
    pred_dir.mkdir(parents=True, exist_ok=True)

    if args.num_shards > 1:
        manifest_path = pred_dir / f"manifest.shard{args.shard_index + 1:02d}-of-{args.num_shards:02d}.csv"
    else:
        manifest_path = pred_dir / "manifest.csv"
    fieldnames = [
        "pred_path",
        "raw_path",
        "compressed_valid",
        "video_id",
        "frame_number",
        "ckpt_id",
        "model_id",
        "model_loader",
        "adapters_path",
        "processor_source",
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

        for item_pos, i in enumerate(selected_indices):
            ex = ds[i]
            video_id = str(ex["video_id"])
            frame_number = int(ex["frame_number"])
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

            graph_text, fragment = extract_compressed_graph(text)
            compressed_valid = graph_text is not None

            stem = f"{video_id}.{frame_number}"
            out_graph = pred_dir / f"{stem}.graph.txt"
            out_raw = pred_dir / f"{stem}.raw.txt"

            if compressed_valid:
                out_graph.write_text(graph_text, encoding="utf-8")
                raw_path = ""
            else:
                out_raw.write_text(fragment, encoding="utf-8")
                raw_path = str(out_raw)

            writer.writerow(
                {
                    "pred_path": str(out_graph) if compressed_valid else "",
                    "raw_path": raw_path,
                    "compressed_valid": int(compressed_valid),
                    "video_id": video_id,
                    "frame_number": frame_number,
                    "ckpt_id": ckpt_id,
                    "model_id": args.model,
                    "model_loader": model_cls_name,
                    "adapters_path": str(adapters_path),
                    "processor_source": str(processor_source),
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

            status = "OK " if compressed_valid else "BAD"
            print(
                f"[{item_pos + 1:>5}/{len(selected_indices)} idx={i}] {status} {video_id}:{frame_number} -> "
                f"{out_graph.name if compressed_valid else out_raw.name} "
                f"(img {img_w}x{img_h}, prompt_len={prompt_len}, tokens={num_tokens}, {wall:.2f}s)"
            )

            if args.gc_every > 0 and (item_pos + 1) % args.gc_every == 0:
                _empty_cache()
                gc.collect()

    print(f"[DONE] Wrote predictions to {pred_dir}")
    print(f"[DONE] Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
