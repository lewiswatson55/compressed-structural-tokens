#!/usr/bin/env python3
"""Gemma4 Frame2KG compressed-token inference.

This intentionally keeps the same loading and generation path as
../batch_infer_gemma4_adapter.py and only changes prompt/output handling.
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

GEMMA4_MODEL_ALIASES = {
    "e2b": "google/gemma-4-E2B-it",
    "gemma4-e2b": "google/gemma-4-E2B-it",
    "gemma-4-e2b": "google/gemma-4-E2B-it",
    "gemma-4-e2b-it": "google/gemma-4-E2B-it",
    "google/gemma-4-e2b-it": "google/gemma-4-E2B-it",
    "e4b": "google/gemma-4-E4B-it",
    "gemma4-e4b": "google/gemma-4-E4B-it",
    "gemma-4-e4b": "google/gemma-4-E4B-it",
    "gemma-4-e4b-it": "google/gemma-4-E4B-it",
    "google/gemma-4-e4b-it": "google/gemma-4-E4B-it",
}

SUPPORTED_GEMMA4_SOFT_TOKENS = (70, 140, 280, 560, 1120)
DEFAULT_MAX_SOFT_TOKENS = 1120


def _normalise_json_text(s: str) -> str:
    s = s.replace("\ufeff", "")
    s = re.sub(r"```(?:json)?", "", s, flags=re.IGNORECASE)
    s = s.replace("<end_of_turn>", "")
    s = s.replace("</s>", "")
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


COMPRESSED_TOKENS_SYSTEM_PROMPT = (
    "You are a VLM that outputs ONLY one Frame2KG compressed graph string. "
    "Use the added structural tokens exactly as literal delimiters: "
    "<|graph|>, <|nodes|>, <|node|>, <|id|>, <|label|>, <|bbox|>, <|conf|>, <|attrs|>, "
    "<|edges|>, <|edge|>, <|src|>, <|pred|>, <|tgt|>, <|end_graph|>. "
    "Do not output JSON, code fences, role tags, prefixes, suffixes, or prose. "
    "The first token must be <|graph|>, and the last token must be <|end_graph|>."
)

COMPRESSED_TOKENS_USER_PROMPT = "Extract data as a compressed graph string."


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _empty_cache():
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception as exc:
        print(f"[WARN] Could not empty accelerator cache after failure: {type(exc).__name__}: {exc}")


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
    return GEMMA4_MODEL_ALIASES.get(model.lower(), model)


def _validate_max_soft_tokens(value: int) -> int:
    if value not in SUPPORTED_GEMMA4_SOFT_TOKENS:
        raise ValueError(
            f"Gemma4 max_soft_tokens must be one of {SUPPORTED_GEMMA4_SOFT_TOKENS}, got {value}"
        )
    return value


def _select_max_soft_tokens(max_soft_tokens: Optional[int], max_pixels: Optional[int]) -> int:
    if max_soft_tokens is not None:
        return _validate_max_soft_tokens(max_soft_tokens)
    if max_pixels is not None:
        approx_qwen_tokens = max(1, math.ceil(max_pixels / (28 * 28)))
        for supported in SUPPORTED_GEMMA4_SOFT_TOKENS:
            if approx_qwen_tokens <= supported:
                return supported
        raise ValueError(
            f"--max_pixels={max_pixels} maps to about {approx_qwen_tokens} visual tokens, "
            f"above Gemma4's supported maximum {SUPPORTED_GEMMA4_SOFT_TOKENS[-1]}"
        )
    return DEFAULT_MAX_SOFT_TOKENS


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


def _resolve_gemma4_generation_class():
    import transformers

    class_names = (
        "Gemma4ForConditionalGeneration",
        "AutoModelForImageTextToText",
    )
    errors = []
    for class_name in class_names:
        try:
            return getattr(transformers, class_name), class_name
        except Exception as exc:
            errors.append(f"{class_name}: {type(exc).__name__}: {exc}")
    raise ImportError(
        "Could not import a Gemma 4 generation class. Tried "
        + ", ".join(class_names)
        + ". Errors: "
        + " | ".join(errors)
    )


def _load_processor(processor_id: str, max_soft_tokens: int):
    variants = (
        {"max_soft_tokens": max_soft_tokens, "use_fast": True},
        {"max_soft_tokens": max_soft_tokens},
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
    if image_processor is not None and hasattr(image_processor, "max_soft_tokens"):
        image_processor.max_soft_tokens = max_soft_tokens
    setattr(proc, "_frame2kg_max_soft_tokens", max_soft_tokens)
    return proc


def _required_tokenizer_size(tokenizer: Any) -> int:
    required_size = int(len(tokenizer))
    try:
        added_vocab = getattr(tokenizer, "get_added_vocab", lambda: {})()
        added_ids = tokenizer.convert_tokens_to_ids(list(added_vocab))
        if isinstance(added_ids, list) and added_ids:
            required_size = max(required_size, max(int(i) for i in added_ids if i is not None) + 1)
    except Exception:
        pass
    return required_size


def _resize_for_added_tokens(model: Any, proc: Any) -> None:
    tokenizer = getattr(proc, "tokenizer", None)
    if tokenizer is None or not hasattr(model, "get_input_embeddings"):
        return
    embeddings = model.get_input_embeddings()
    if embeddings is None:
        return
    old_size = int(embeddings.weight.shape[0])
    required_size = _required_tokenizer_size(tokenizer)
    if required_size <= old_size:
        _resize_per_layer_input_embeddings_if_needed(model, required_size)
        _verify_vocab_coverage(model, required_size)
        return
    model.resize_token_embeddings(required_size)
    print(f"[INFO] Resized token embeddings from {old_size} to {required_size}")
    _resize_per_layer_input_embeddings_if_needed(model, required_size)
    _verify_vocab_coverage(model, required_size)


def _get_module_by_path(root: Any, path: str) -> Any:
    obj = root
    for part in path.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def _set_module_by_path(root: Any, path: str, value: Any) -> bool:
    parts = path.split(".")
    parent = _get_module_by_path(root, ".".join(parts[:-1])) if len(parts) > 1 else root
    if parent is None:
        return False
    setattr(parent, parts[-1], value)
    return True


def _get_per_layer_input_embeddings(model: Any) -> tuple[Any, Optional[str]]:
    if hasattr(model, "get_per_layer_input_embeddings"):
        per_layer_embeddings = model.get_per_layer_input_embeddings()
        if per_layer_embeddings is not None:
            return per_layer_embeddings, None
    for path in (
        "model.language_model.embed_tokens_per_layer",
        "base_model.model.model.language_model.embed_tokens_per_layer",
    ):
        per_layer_embeddings = _get_module_by_path(model, path)
        if per_layer_embeddings is not None:
            return per_layer_embeddings, path
    return None, None


def _set_per_layer_input_embeddings(model: Any, path: Optional[str], value: Any) -> None:
    if hasattr(model, "set_per_layer_input_embeddings"):
        model.set_per_layer_input_embeddings(value)
        return
    if path and _set_module_by_path(model, path, value):
        return
    raise RuntimeError("Found Gemma4 per-layer input embeddings but could not replace them")


def _resize_embedding_module(model: Any, embeddings: Any, required_size: int) -> Any:
    if hasattr(model, "_get_resized_embeddings"):
        return model._get_resized_embeddings(
            embeddings,
            required_size,
            pad_to_multiple_of=None,
            mean_resizing=True,
        )

    old_weight = embeddings.weight
    old_size, width = int(old_weight.shape[0]), int(old_weight.shape[1])
    new_embeddings = torch.nn.Embedding(
        required_size,
        width,
        padding_idx=getattr(embeddings, "padding_idx", None),
        device=old_weight.device,
        dtype=old_weight.dtype,
    )
    with torch.no_grad():
        new_embeddings.weight[:old_size].copy_(old_weight)
        mean = old_weight.mean(dim=0, keepdim=True)
        std = old_weight.std(dim=0, keepdim=True).clamp_min(1e-6)
        new_embeddings.weight[old_size:].normal_().mul_(std).add_(mean)
    return new_embeddings


def _resize_per_layer_input_embeddings_if_needed(model: Any, required_size: int) -> None:
    per_layer_embeddings, path = _get_per_layer_input_embeddings(model)
    if per_layer_embeddings is None or not hasattr(per_layer_embeddings, "weight"):
        raise RuntimeError(
            "Could not locate Gemma4 per-layer input embeddings. "
            "Compressed-token ids above the base vocab require this table to be resized."
        )
    old_size = int(per_layer_embeddings.weight.shape[0])
    if required_size <= old_size:
        print(f"[INFO] Per-layer input embeddings cover tokenizer ids: {old_size} rows")
        return

    new_embeddings = _resize_embedding_module(model, per_layer_embeddings, required_size)
    if hasattr(per_layer_embeddings, "_hf_hook"):
        try:
            from accelerate.hooks import add_hook_to_module

            add_hook_to_module(new_embeddings, per_layer_embeddings._hf_hook)
        except Exception:
            pass
    new_embeddings.requires_grad_(per_layer_embeddings.weight.requires_grad)
    _set_per_layer_input_embeddings(model, path, new_embeddings)

    text_config = model.config.get_text_config()
    text_config.vocab_size_per_layer_input = required_size
    if hasattr(model.model, "vocab_size_per_layer_input"):
        model.model.vocab_size_per_layer_input = required_size
    print(f"[INFO] Resized per-layer input embeddings from {old_size} to {required_size}")


def _find_output_head(model: Any) -> Any:
    for path in ("lm_head", "base_model.model.lm_head"):
        head = _get_module_by_path(model, path)
        if head is not None and hasattr(head, "weight"):
            return head
    if hasattr(model, "get_output_embeddings"):
        return model.get_output_embeddings()
    return None


def _verify_vocab_coverage(model: Any, required_size: int) -> None:
    embeddings = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    per_layer_embeddings, _ = _get_per_layer_input_embeddings(model)
    output_head = _find_output_head(model)

    input_rows = int(embeddings.weight.shape[0]) if embeddings is not None else -1
    per_layer_rows = int(per_layer_embeddings.weight.shape[0]) if per_layer_embeddings is not None else -1
    output_rows = int(output_head.weight.shape[0]) if output_head is not None else -1

    print(
        "[INFO] Vocab coverage: "
        f"tokenizer={required_size}, input_embeddings={input_rows}, "
        f"per_layer_input_embeddings={per_layer_rows}, output_head={output_rows}"
    )
    if input_rows < required_size or per_layer_rows < required_size or output_rows < required_size:
        raise RuntimeError(
            "Gemma4 vocabulary coverage is incomplete for compressed-token ids: "
            f"tokenizer={required_size}, input_embeddings={input_rows}, "
            f"per_layer_input_embeddings={per_layer_rows}, output_head={output_rows}"
        )


def load_artifacts(
    model_id: str,
    adapters: str,
    processor_dir: Optional[str],
    max_soft_tokens: int,
    dtype: torch.dtype,
):
    proc = _load_processor(processor_dir or model_id, max_soft_tokens=max_soft_tokens)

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

    model_cls, requested_loader = _resolve_gemma4_generation_class()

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

    _resize_for_added_tokens(model, proc)
    model = PeftModel.from_pretrained(model, adapters)

    pad_id = getattr(proc.tokenizer, "pad_token_id", None)
    if pad_id is not None:
        model.config.pad_token_id = pad_id
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.pad_token_id = pad_id
            model.generation_config.use_cache = True
    model.eval()

    return model, proc, model_cls_name


_CHAT_FALLBACK_WARNED = False


def _apply_chat_template(proc: Any, chat: list[dict[str, Any]], fallback_chat: list[dict[str, Any]]) -> str:
    global _CHAT_FALLBACK_WARNED
    try:
        return proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    except Exception as exc:
        if not _CHAT_FALLBACK_WARNED:
            print(
                "[WARN] Gemma4 chat template rejected separate system/user messages; "
                f"falling back to a single user message with the system prompt prepended ({type(exc).__name__}: {exc})"
            )
            _CHAT_FALLBACK_WARNED = True
        return proc.apply_chat_template(fallback_chat, tokenize=False, add_generation_prompt=True)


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
    fallback_chat = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": f"{system_prompt}\n\n{user_prompt}"},
            ],
        }
    ]
    prompt = _apply_chat_template(proc, chat, fallback_chat)
    processor_kwargs = {}
    max_soft_tokens = getattr(proc, "_frame2kg_max_soft_tokens", None)
    if max_soft_tokens is not None:
        processor_kwargs["max_soft_tokens"] = max_soft_tokens

    try:
        inputs = proc(text=[prompt], images=[image], return_tensors="pt", padding=True, **processor_kwargs)
    except TypeError:
        inputs = proc(text=[prompt], images=[image], return_tensors="pt", padding=True)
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


def _gemma4_eos_ids(model: Any, proc: Any):
    eos_candidates: list[int] = []
    tokenizer = proc.tokenizer
    _append_eos_candidate(eos_candidates, _token_id_if_known(tokenizer, "<|end_graph|>"))
    _append_eos_candidate(eos_candidates, _token_id_if_known(tokenizer, "<end_of_turn>"))
    _append_eos_candidate(eos_candidates, getattr(tokenizer, "eos_token_id", None))
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        _append_eos_candidate(eos_candidates, getattr(generation_config, "eos_token_id", None))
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

    eos_id = _gemma4_eos_ids(model, proc)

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
        description="HF Datasets batch inference for Frame2KG compressed tokens with Gemma 4 + PEFT."
    )
    ap.add_argument(
        "--model",
        type=str,
        default="e2b",
        help="HF model id/path or Gemma4 alias: e2b, e4b",
    )
    ap.add_argument("--adapters", type=str, required=True)
    ap.add_argument("--processor", type=str, default=None)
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
    ap.add_argument(
        "--max_pixels",
        type=int,
        default=None,
        help="Compatibility with Qwen scripts; converted to the nearest supported Gemma4 max_soft_tokens",
    )
    ap.add_argument(
        "--max_soft_tokens",
        type=int,
        default=None,
        choices=SUPPORTED_GEMMA4_SOFT_TOKENS,
        help="Gemma4 image budget; default mirrors Qwen's 1120-token image budget",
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
    max_soft_tokens = _select_max_soft_tokens(args.max_soft_tokens, args.max_pixels)
    model, proc, model_cls_name = load_artifacts(
        model_id,
        args.adapters,
        processor_id,
        max_soft_tokens,
        dtype,
    )
    model.to(dev)

    system_prompt = _read_filearg_or_value(args.system_prompt, COMPRESSED_TOKENS_SYSTEM_PROMPT)
    user_prompt = _read_filearg_or_value(args.user_prompt, COMPRESSED_TOKENS_USER_PROMPT)

    ds = load_dataset("lewiswatson/Frame2KG-YC2")[args.split]
    n_total = len(ds)
    n = n_total if args.max_items is None else min(args.max_items, n_total)
    print(f"[INFO] Split={args.split} items: {n_total}  (processing: {n})")
    print(f"[INFO] Loader: {model_cls_name}")
    print(f"[INFO] Gemma4 max_soft_tokens={max_soft_tokens}")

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
