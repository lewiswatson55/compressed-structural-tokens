#!/usr/bin/env python3
"""
Batch-generate Frame2KG compressed-token predictions from HF Datasets splits
using SmolVLM2 models + a PEFT adapter.

This is the compressed-token equivalent of ../batch_infer_smolvlm2_adapter.py:
- same SmolVLM2 model loading path
- same dataset inputs
- same deterministic generation settings
- same adapter loading via PEFT
- compressed graph extraction/output layout matching qwen35/compressed_tokens

Example:
  python batch_infer_smolvlm2_adapter.py \
    --model HuggingFaceTB/SmolVLM2-2.2B-Instruct \
    --adapters /path/to/smolvlm2-compressed-token-adapter \
    --processor /path/to/processor-dir-with-compressed-tokenizer \
    --out_dir preds_validation_dev/2-2b \
    --ckpt_id 1 \
    --max_new_tokens 4096 \
    --resize_to_720p \
    --repetition_penalty 1.1 \
    --dtype fp16 \
    --split validation_dev
"""

from __future__ import annotations

import argparse
import csv
import gc
import time
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
from datasets import disable_caching, load_dataset
from PIL import Image, ImageOps
from peft import PeftModel
from transformers import AutoProcessor

COMPRESSED_TOKENS_SYSTEM_PROMPT = (
    "You are a VLM that outputs ONLY one Frame2KG compressed graph string. "
    "Use the added structural tokens exactly as literal delimiters: "
    "<|graph|>, <|nodes|>, <|node|>, <|id|>, <|label|>, <|bbox|>, <|conf|>, <|attrs|>, "
    "<|edges|>, <|edge|>, <|src|>, <|pred|>, <|tgt|>, <|end_graph|>. "
    "Do not output JSON, code fences, role tags, prefixes, suffixes, or prose. "
    "The first token must be <|graph|>, and the last token must be <|end_graph|>."
)

COMPRESSED_TOKENS_USER_PROMPT = "Extract data as a compressed graph string."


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
    """
    If to_720p: fit image inside 1280x720 preserving aspect ratio (no upscale).
    Returns (image, (w, h)).
    """
    image = image.convert("RGB") if image.mode != "RGB" else image
    if not to_720p:
        return image, image.size
    resized = ImageOps.contain(image, (1280, 720), Image.Resampling.LANCZOS)
    return resized, resized.size


def _resolve_smolvlm_generation_class():
    import transformers

    class_names = (
        "AutoModelForImageTextToText",
        "SmolVLMForConditionalGeneration",
    )
    errors = []
    for class_name in class_names:
        try:
            return getattr(transformers, class_name), class_name
        except Exception as exc:
            errors.append(f"{class_name}: {type(exc).__name__}: {exc}")
    raise ImportError(
        "Could not import a SmolVLM2 generation class. Tried "
        + ", ".join(class_names)
        + ". Errors: "
        + " | ".join(errors)
    )


def _resize_token_embeddings_if_needed(model: Any, proc: Any) -> None:
    tokenizer = getattr(proc, "tokenizer", None)
    if tokenizer is None or not hasattr(model, "get_input_embeddings"):
        return
    embeddings = model.get_input_embeddings()
    if embeddings is None:
        return
    old_size = int(embeddings.weight.shape[0])
    new_size = int(len(tokenizer))
    if old_size != new_size:
        model.resize_token_embeddings(new_size)
        print(f"[INFO] Resized token embeddings from {old_size} to {new_size}")


def _load_processor_from_candidates(candidates: list[str]):
    last_error: Optional[Exception] = None
    for source in candidates:
        try:
            return AutoProcessor.from_pretrained(source, use_fast=True), source
        except Exception as exc:
            last_error = exc
            try:
                return AutoProcessor.from_pretrained(source), source
            except Exception as fallback_exc:
                last_error = fallback_exc
                print(
                    "[WARN] Failed to load processor from "
                    f"{source}: {type(fallback_exc).__name__}: {fallback_exc}"
                )
    if last_error is not None:
        raise last_error
    raise ValueError("No processor candidates were provided")


def _apply_chat_template_override(proc: Any, processor_source: str) -> None:
    source_path = Path(processor_source)
    if not source_path.exists():
        return
    chat_template_path = source_path / "chat_template.jinja"
    if chat_template_path.exists():
        chat_template = chat_template_path.read_text(encoding="utf-8")
        setattr(proc, "chat_template", chat_template)
        if getattr(proc, "tokenizer", None) is not None:
            setattr(proc.tokenizer, "chat_template", chat_template)


def load_artifacts(
    model_id: str,
    adapters: str,
    processor_dir: Optional[str],
    dtype: torch.dtype,
):
    processor_candidates = []
    for source in (processor_dir, adapters, model_id):
        if source and source not in processor_candidates:
            processor_candidates.append(source)

    proc, processor_source = _load_processor_from_candidates(processor_candidates)
    _apply_chat_template_override(proc, processor_source)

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

    model_cls, loader_name = _resolve_smolvlm_generation_class()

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

    model_cls_name = type(model).__name__ if model is not None else loader_name
    _resize_token_embeddings_if_needed(model, proc)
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
    prompt = proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[prompt], images=[image], return_tensors="pt", padding=True)
    inputs.pop("token_type_ids", None)
    return inputs


def _generation_eos_token_ids(proc: Any) -> Optional[list[int]]:
    eos_candidates = []
    for token in ("<|end_graph|>", "<end_of_utterance>"):
        try:
            token_id = proc.tokenizer.convert_tokens_to_ids(token)
            if token_id is not None and token_id != proc.tokenizer.unk_token_id:
                eos_candidates.append(token_id)
        except Exception:
            pass
    if getattr(proc.tokenizer, "eos_token_id", None) is not None:
        eos_candidates.append(proc.tokenizer.eos_token_id)
    eos_candidates = [e for e in eos_candidates if e is not None]
    return eos_candidates if eos_candidates else None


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

    t0 = time.perf_counter()
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        use_cache=use_cache,
        eos_token_id=_generation_eos_token_ids(proc),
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
        description="HF Datasets batch inference for Frame2KG compressed tokens with SmolVLM2 + PEFT."
    )
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--adapters", type=str, required=True)
    ap.add_argument("--processor", type=str, default=None)
    ap.add_argument("--dataset", type=str, default="lewiswatson/Frame2KG-YC2")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--ckpt_id", type=str, default=None)
    ap.add_argument(
        "--system_prompt",
        type=str,
        default=COMPRESSED_TOKENS_SYSTEM_PROMPT,
        help='Use "FILE:path.txt" to load from file',
    )
    ap.add_argument(
        "--user_prompt",
        type=str,
        default=COMPRESSED_TOKENS_USER_PROMPT,
        help='Use "FILE:path.txt" to load from file',
    )
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--max_items", type=int, default=None, help="Optional cap for quick runs")
    ap.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--no_repeat_ngram_size", type=int, default=0, help="0 disables; try 6-10 if loops persist")
    ap.add_argument("--resize_to_720p", action="store_true", help="Fit images inside 1280x720 at runtime")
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
    model, proc, model_cls_name, processor_source = load_artifacts(
        args.model,
        args.adapters,
        args.processor,
        dtype,
    )
    model.to(dev)

    system_prompt = _read_filearg_or_value(args.system_prompt, COMPRESSED_TOKENS_SYSTEM_PROMPT)
    user_prompt = _read_filearg_or_value(args.user_prompt, COMPRESSED_TOKENS_USER_PROMPT)

    ds = load_dataset(args.dataset)[args.split]
    n_total = len(ds)
    n = n_total if args.max_items is None else min(args.max_items, n_total)
    print(f"[INFO] Dataset={args.dataset} split={args.split} items: {n_total}  (processing: {n})")
    print(f"[INFO] Loader: {model_cls_name}")
    print(f"[INFO] Processor/tokenizer: {processor_source}")

    out_root = Path(args.out_dir).expanduser().resolve()
    adapters_path = Path(args.adapters).expanduser().resolve()
    ckpt_id = infer_ckpt_id(adapters_path, args.ckpt_id)
    pred_dir = out_root / ckpt_id
    pred_dir.mkdir(parents=True, exist_ok=True)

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

        for i in range(n):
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
                f"[{i + 1:>5}/{n}] {status} {video_id}:{frame_number} -> "
                f"{out_graph.name if compressed_valid else out_raw.name} "
                f"(img {img_w}x{img_h}, prompt_len={prompt_len}, tokens={num_tokens}, {wall:.2f}s)"
            )

            if args.gc_every > 0 and (i + 1) % args.gc_every == 0:
                _empty_cache()
                gc.collect()

    print(f"[DONE] Wrote predictions to {pred_dir}")
    print(f"[DONE] Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
