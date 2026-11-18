# Experiment scripts

| Group | Contents | Dependencies and inputs |
| --- | --- | --- |
| `dataset_compression/` | Original compact serializer/parser, release verifier, token-count and layout-ablation analysis | Core utility: standard library. Dataset/token analysis: original requirements, external dataset/parquet files and trained tokenizers |
| `adapter_inference/` | JSON/atomic CT inference backends, runtime summaries, frame-bootstrap analysis and plots | Inference imports Transformers, PEFT, PyTorch, datasets and backend-specific helpers; model/adapter paths are external. Analysis needs existing evaluation CSVs/logs; plots need NumPy/pandas/Matplotlib and adjustText where imported |
| `quantisation/` | Existing evaluator shell wrappers, validation-sweep table aggregator and plots | External `frame2kg-eval`; aggregation requirements cover pandas. Existing predictions/evaluation files are external |
| `full_test_quantisation/`, `projector_ablation/` | Original full-test and projector-Q8 result-summary scripts | Standard library; require the original run-directory inputs |
| `ct_textual/` | Textual-marker inference, runtime/significance analysis and plotting | Same external inference dependencies; existing evaluation CSVs/logs and NumPy/Matplotlib for analysis |
| `structured_decoding/` | Original full-test summary and bootstrap CI analysis | Summary: standard library; bootstrap: NumPy and existing evaluation CSVs |

The dataset and GGUF downloads are linked in the [repository overview](../README.md). Adapter inference requires the corresponding Transformers base model and PEFT adapter. The token-count analysis expects a trained tokenizer for each family under `dataset_compression/token_reduction_analysis/tokenizers/`. The analysis and plotting scripts read experiment outputs such as per-frame evaluation CSVs, predictions and timing logs from their original run-directory layouts. Supply those inputs to regenerate the analyses.
