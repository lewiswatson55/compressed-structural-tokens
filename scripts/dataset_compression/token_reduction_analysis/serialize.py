"""Graph serializers and filtering rules for the token-count analysis."""

import json
import re

DATASET_NAME = "lewiswatson/Frame2KG-YC2"
SPLITS = ["training", "validation", "testing", "validation_dev"]

# Structural tokens used by the canonical serializer (the 14 added to the trained
# tokenizers; see frame2kg_tokenizer_extension.json). Used both to emit CT and to
# hard-count specials as 1 under the reference (cl100k) tokenizer.
SPECIAL_TOKENS = [
    "<|graph|>", "<|nodes|>", "<|node|>", "<|id|>", "<|label|>", "<|bbox|>",
    "<|conf|>", "<|attrs|>", "<|edges|>", "<|edge|>", "<|src|>", "<|pred|>",
    "<|tgt|>", "<|end_graph|>",
]
# Guard set also covers the omitted end-node/edge tokens so clean_text rejects them.
_GUARD_TOKENS = SPECIAL_TOKENS + ["<|end_node|>", "<|end_edge|>"]
SPECIAL_TOKEN_RE = re.compile("(" + "|".join(re.escape(t) for t in SPECIAL_TOKENS) + ")")


def graph_to_token_string(graph):
    """Canonical compact CT: no spacing, no end-node/end-edge tokens."""
    parts = ["<|graph|>", "<|nodes|>"]
    for node in graph["nodes"]:
        bbox, conf = split_bbox_conf(node["location"])
        parts += [
            "<|node|>", "<|id|>", clean_text(node["id"]),
            "<|label|>", clean_text(node["label"]),
            "<|bbox|>", bbox, "<|conf|>", conf,
        ]
        for key, value in clean_attrs(node["attributes"]).items():
            parts += ["<|attrs|>", f"{key}={value}"]
    parts.append("<|edges|>")
    for edge in graph["edges"]:
        parts += [
            "<|edge|>", "<|src|>", clean_text(edge["source"]),
            "<|pred|>", clean_text(edge["predicate"]),
            "<|tgt|>", clean_text(edge["target"]),
        ]
    parts.append("<|end_graph|>")
    return "".join(parts)


def json_pretty(graph):
    """Pretty-printed JSON reference for Table 1."""
    return json.dumps(graph, sort_keys=True, indent=2, ensure_ascii=False)


def json_compact(graph):
    """Minified JSON training target for Table 1."""
    return json.dumps(graph, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def invalid_graph_issues(graph):
    """Strict drop rules: invalid location, missing/empty/dup node id, dangling edge."""
    issues = []
    node_ids = set()
    for node_idx, node in enumerate(graph["nodes"]):
        location = node.get("location")
        if len([p.strip() for p in str(location).split(",")]) != 5:
            issues.append({"reason": "invalid_location", "node_idx": node_idx})
        raw_id = node.get("id")
        if raw_id is None:
            issues.append({"reason": "missing_node_id", "node_idx": node_idx})
            continue
        node_id = clean_text(raw_id)
        if not node_id:
            issues.append({"reason": "empty_node_id", "node_idx": node_idx})
            continue
        if node_id in node_ids:
            issues.append({"reason": "duplicate_node_id", "node_idx": node_idx})
            continue
        node_ids.add(node_id)
    for edge_idx, edge in enumerate(graph["edges"]):
        if clean_text(edge.get("source")) not in node_ids:
            issues.append({"reason": "unknown_edge_source", "edge_idx": edge_idx})
        if clean_text(edge.get("target")) not in node_ids:
            issues.append({"reason": "unknown_edge_target", "edge_idx": edge_idx})
    return issues


def split_bbox_conf(location):
    parts = [clean_text(part) for part in str(location).split(",")]
    if len(parts) != 5:
        raise ValueError(f"Expected 5 location values, got: {location!r}")
    return " ".join(parts[:4]), parts[4]


def clean_text(value):
    value = str(value).replace("\n", " ").replace("\r", " ")
    value = " ".join(value.split())
    for token in _GUARD_TOKENS:
        if token in value:
            raise ValueError(f"Special token appeared inside value: {token}")
    return value


def clean_attrs(attrs):
    cleaned = {}
    for key, value in (attrs or {}).items():
        if value is None:
            continue
        key = clean_text(key)
        value = clean_text(value)
        if not value:
            continue
        if not key:
            raise ValueError("Attribute key was empty after cleaning")
        if "=" in key:
            raise ValueError(f"Attribute key contains an attrs delimiter: {key!r}")
        cleaned[key] = value
    return cleaned
