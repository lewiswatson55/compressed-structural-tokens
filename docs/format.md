# CT format

Source: main-paper Sections 3 and 4.3, supplementary Section S1.

## Vocabulary

The 14 markers are registered as **non-special, single-token vocabulary entries** for atomic CT models.

| Role | Tokens |
| --- | --- |
| Graph sections | `<\|graph\|>`, `<\|nodes\|>`, `<\|edges\|>` |
| Node fields | `<\|node\|>`, `<\|id\|>`, `<\|label\|>`, `<\|bbox\|>`, `<\|conf\|>`, `<\|attrs\|>` |
| Edge fields | `<\|edge\|>`, `<\|src\|>`, `<\|pred\|>`, `<\|tgt\|>` |
| Terminator | `<\|end_graph\|>` |

## Layout

```text
<|graph|><|nodes|>
  <|node|><|id|>id<|label|>label<|bbox|>x1 y1 x2 y2<|conf|>confidence
    <|attrs|>key=value ...
  ...
<|edges|>
  <|edge|><|src|>source_id<|pred|>predicate<|tgt|>target_id
  ...
<|end_graph|>
```

Indentation and line breaks above are explanatory. Actual targets remove whitespace adjacent to structural tokens while preserving spaces inside multi-word labels and attribute values. There are no per-node or per-edge closing markers. Each attribute has its own `<|attrs|>` marker. Identifiers remain textual.

Node `location` strings contain `x1,y1,x2,y2,confidence` in JSON. CT separates these into `<|bbox|>` and `<|conf|>` fields, then reconstructs the location on parsing. Edges map `source`, `predicate`, and `target` to `<|src|>`, `<|pred|>`, and `<|tgt|>`.

## Conversion requirements

Normalise to the same node-first ordering as the JSON target. Convert to CT and back; retain a row only when the normalised graph is preserved, including identifiers, labels, attributes, coordinates, confidence, predicates, and endpoints. Apply the same structural filtering to JSON and CT training rows: reject invalid location tuples, missing or duplicate node IDs, and references to nodes outside the graph.

The [serializer and parser](../scripts/dataset_compression/frame2kg_yc2-ct_dataset_conversion/release_compact_tokens/graph_tokens.py) collapse whitespace and reject literal structural markers in content. Attribute keys cannot contain `=`. Values may contain `=` and are omitted when null or empty. The parser returns separate `bbox` and `conf` fields. Consumers using the evaluator schema must recombine these into `location`.

## Token training and stopping

Atomic CT extends the tokenizer by 14 entries and resizes embeddings with the Transformers default mean-resizing initialiser. Base weights remain frozen. LoRA adapters and the added token rows are trainable through `trainable_token_indices`; tied embeddings use 14 rows, while untied heads require the corresponding input and output rows.

Use `<|end_graph|>` as an EOS token ID for atomic CT adapter+base inference and as a stop string in LM Studio. The textual-marker ablation uses the same stream with an unmodified tokenizer and the model's normal EOS behaviour.
