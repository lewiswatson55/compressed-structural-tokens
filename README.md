# Compressed Structural Tokens

**Quantisation-Robust Frame-to-Graph Generation with Small VLMs**  
Lewis Watson, Carl Strathearn and Yanchao Yu · Edinburgh Napier University · ACCV 2026

[Published paper](https://openaccess.thecvf.com/content/ACCV2026/papers/Watson_Compressed_Structural_Tokens_Quantisation-Robust_Frame-to-Graph_Generation_with_Small_VLMs_ACCV_2026_paper.pdf) · [Supplementary material](docs/papers/watson2026compressed_supp.pdf) · [Reported results](results/README.md)

Compressed Structural Tokens (CT) let a vision-language model describe objects and their relations using 14 learned markers. Labels, coordinates and predicates remain ordinary text. On 2,849 held-out Frame2KG-YC2 frames, Qwen3.5-2B reached **0.463 Graph F1 with CT** and **0.430 with JSON**. Edge F1 increased from 0.230 to 0.274 (Table 2).

## Graph serialisation

The example uses the illustrative scene graph from the ACCV talk: six objects and five directed relationships, including kitchen tongs touching chicken in a frying pan. It is adapted from a prediction for YouCook2 frame `JzU12Qf5FPg.0436`, not the full model output. Bounding boxes are expressed on a 0–1 scale. The [JSON graph](examples/graph.json) and its [CT serialisation](examples/graph.ct) show how the same relation is represented in each format.

To generate the CT stream from the JSON file, run this from the repository root.

```sh
PYTHONPATH=scripts/dataset_compression/frame2kg_yc2-ct_dataset_conversion/release_compact_tokens \
  python3 -c 'import json, sys; from graph_tokens import graph_to_token_string; print(graph_to_token_string(json.load(sys.stdin)))' < examples/graph.json
```

The [format guide](docs/format.md) describes the markers and normalisation rules. The [experiment scripts](scripts/README.md) cover conversion, inference, timing and statistical analysis. The [experiment notes](docs/reproduction.md) describe the splits, metrics and runtime used in the paper.

## Data and models

- **Data** · [Frame2KG benchmark](https://github.com/lewiswatson55/Frame2KG) · [Frame2KG-YC2](https://huggingface.co/datasets/lewiswatson/Frame2KG-YC2) · [CT dataset](https://huggingface.co/datasets/lewiswatson/Frame2KG-YC2-compressed-tokens)
- **Qwen3.5-2B GGUF** · [Atomic CT](https://huggingface.co/lewiswatson/Frame2KG-Qwen3.5-2b-CT) · [JSON](https://huggingface.co/lewiswatson/Frame2KG-Qwen3.5-2b-JSON) · [Textual CT](https://huggingface.co/lewiswatson/Frame2KG-Qwen3.5-2b-CT_Textual)

For GGUF inference, use a decoder and multimodal projector from the same model repository. Reproducing the training and adapter benchmarks also requires the run-specific training configurations, tokenizer patches and trained adapters, which are outside this checkout.

## Citation

Lewis Watson, Carl Strathearn and Yanchao Yu. *Compressed Structural Tokens: Quantisation-Robust Frame-to-Graph Generation with Small VLMs*. ACCV 2026. [Citation metadata](CITATION.cff)

```bibtex
@misc{watson2026compressedstructuraltokens,
  title = {Compressed Structural Tokens: Quantisation-Robust Frame-to-Graph Generation with Small VLMs},
  author = {Watson, Lewis and Strathearn, Carl and Yu, Yanchao},
  year = {2026},
  url = {https://github.com/lewiswatson55/compressed-structural-tokens}
}
```

## Acknowledgements

This research was supported by the Engineering and Physical Sciences Research Council (EPSRC) under grant UKRI210 (LoCS project). The Google Cloud research credits program supported part of the computation.
