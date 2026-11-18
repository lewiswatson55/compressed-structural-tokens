import re


DATASET_NAME = "lewiswatson/Frame2KG-YC2"
SPLITS = ["training", "validation", "testing", "validation_dev"]

TOKENS = [
    "<|graph|>",
    "<|nodes|>",
    "<|node|>",
    "<|id|>",
    "<|label|>",
    "<|bbox|>",
    "<|conf|>",
    "<|attrs|>",
    "<|end_node|>",
    "<|edges|>",
    "<|edge|>",
    "<|src|>",
    "<|pred|>",
    "<|tgt|>",
    "<|end_edge|>",
    "<|end_graph|>",
]
TOKEN_RE = re.compile("(" + "|".join(re.escape(token) for token in TOKENS) + ")")


def graph_to_token_string(graph):
    parts = ["<|graph|>", "<|nodes|>"]

    for node in graph["nodes"]:
        bbox, conf = split_bbox_conf(node["location"])
        parts += [
            "<|node|>",
            "<|id|>",
            clean_text(node["id"]),
            "<|label|>",
            clean_text(node["label"]),
            "<|bbox|>",
            bbox,
            "<|conf|>",
            conf,
        ]

        attrs = clean_attrs(node["attributes"])
        for key, value in attrs.items():
            parts += ["<|attrs|>", f"{key}={value}"]

    parts.append("<|edges|>")
    for edge in graph["edges"]:
        parts += [
            "<|edge|>",
            "<|src|>",
            clean_text(edge["source"]),
            "<|pred|>",
            clean_text(edge["predicate"]),
            "<|tgt|>",
            clean_text(edge["target"]),
        ]

    parts.append("<|end_graph|>")
    return "".join(parts)


def parse_token_string(text):
    parts = [part.strip() for part in TOKEN_RE.split(text) if part.strip()]
    i = 0

    def expect(token):
        nonlocal i
        assert i < len(parts), f"expected {token}, got end of string"
        assert parts[i] == token, f"expected {token}, got {parts[i]}"
        i += 1

    def read():
        nonlocal i
        assert i < len(parts), "expected value, got end of string"
        value = parts[i]
        assert value not in TOKENS, f"expected value, got {value}"
        i += 1
        return value

    expect("<|graph|>")
    expect("<|nodes|>")

    nodes = []
    while i < len(parts) and parts[i] == "<|node|>":
        expect("<|node|>")
        expect("<|id|>")
        node_id = read()
        expect("<|label|>")
        label = read()
        expect("<|bbox|>")
        bbox = read()
        expect("<|conf|>")
        conf = read()

        attrs = {}
        while i < len(parts) and parts[i] == "<|attrs|>":
            expect("<|attrs|>")
            key, value = parse_attr(read())
            attrs[key] = value

        nodes.append(
            {
                "id": node_id,
                "label": label,
                "bbox": bbox,
                "conf": conf,
                "attributes": attrs,
            }
        )

    expect("<|edges|>")

    edges = []
    while i < len(parts) and parts[i] == "<|edge|>":
        expect("<|edge|>")
        expect("<|src|>")
        source = read()
        expect("<|pred|>")
        predicate = read()
        expect("<|tgt|>")
        target = read()
        edges.append({"source": source, "predicate": predicate, "target": target})

    expect("<|end_graph|>")
    assert i == len(parts), f"unexpected trailing content: {parts[i:]}"
    return {"nodes": nodes, "edges": edges}


def normalized_graph(graph):
    nodes = []
    for node in graph["nodes"]:
        bbox, conf = split_bbox_conf(node["location"])
        nodes.append(
            {
                "id": clean_text(node["id"]),
                "label": clean_text(node["label"]),
                "bbox": bbox,
                "conf": conf,
                "attributes": clean_attrs(node["attributes"]),
            }
        )

    edges = []
    for edge in graph["edges"]:
        edges.append(
            {
                "source": clean_text(edge["source"]),
                "predicate": clean_text(edge["predicate"]),
                "target": clean_text(edge["target"]),
            }
        )

    return {"nodes": nodes, "edges": edges}


def invalid_graph_issues(graph):
    issues = []
    node_ids = set()

    for node_idx, node in enumerate(graph["nodes"]):
        location = node.get("location")
        parts = [part.strip() for part in str(location).split(",")]
        if len(parts) != 5:
            issues.append(
                {
                    "reason": "invalid_location",
                    "node_idx": node_idx,
                    "id": node.get("id"),
                    "label": node.get("label"),
                    "location": location,
                }
            )

        raw_id = node.get("id")
        if raw_id is None:
            issues.append(
                {
                    "reason": "missing_node_id",
                    "node_idx": node_idx,
                    "id": raw_id,
                    "label": node.get("label"),
                }
            )
            continue

        node_id = clean_text(raw_id)
        if not node_id:
            issues.append(
                {
                    "reason": "empty_node_id",
                    "node_idx": node_idx,
                    "id": raw_id,
                    "label": node.get("label"),
                }
            )
            continue

        if node_id in node_ids:
            issues.append(
                {
                    "reason": "duplicate_node_id",
                    "node_idx": node_idx,
                    "id": raw_id,
                    "label": node.get("label"),
                }
            )
            continue

        node_ids.add(node_id)

    for edge_idx, edge in enumerate(graph["edges"]):
        source = clean_text(edge.get("source"))
        target = clean_text(edge.get("target"))
        if source not in node_ids:
            issues.append(
                {
                    "reason": "unknown_edge_source",
                    "edge_idx": edge_idx,
                    "source": edge.get("source"),
                    "predicate": edge.get("predicate"),
                    "target": edge.get("target"),
                }
            )
        if target not in node_ids:
            issues.append(
                {
                    "reason": "unknown_edge_target",
                    "edge_idx": edge_idx,
                    "source": edge.get("source"),
                    "predicate": edge.get("predicate"),
                    "target": edge.get("target"),
                }
            )

    return issues


def split_bbox_conf(location):
    parts = [clean_text(part) for part in str(location).split(",")]
    if len(parts) != 5:
        raise ValueError(f"Expected 5 comma-separated location values, got: {location!r}")
    return " ".join(parts[:4]), parts[4]


def clean_text(value):
    value = str(value).replace("\n", " ").replace("\r", " ")
    value = " ".join(value.split())

    for token in TOKENS:
        if token in value:
            raise ValueError(f"Special token appeared inside value: {token}")

    return value


def clean_attrs(attrs):
    cleaned = {}
    for key, value in attrs.items():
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


def parse_attr(text):
    key, value = text.split("=", 1)
    return key, value
