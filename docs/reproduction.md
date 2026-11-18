# Experiment notes

## Dataset

- Frame2KG-YC2, derived from YouCook2, with teacher-generated graph annotations.
- Predefined splits keep frames from each video together.
- Strict filtering: 18,673 retained unique graphs across the main splits; 45 rows removed.
- Validation-dev: 100 frames, used for selection and quantisation sweeps only.
- Held-out test: 2,849 frames from 25 videos.
- Token-count corpus: 18,773 rows including validation-dev (supplementary S1).

Public dataset releases are linked in the [repository overview](../README.md).

## Training setup

1. Graphs were validated and normalised with the same retained rows and node-first ordering for matched JSON and CT runs.
2. JSON targets used compact separators; CT targets passed graph-preserving round-trip checks.
3. Atomic CT added 14 non-special vocabulary entries and resized the embeddings. Training updated LoRA adapters and the newly added vocabulary rows while freezing the original base weights.
4. The textual-marker ablation retained the CT layout with an unmodified tokenizer and no added token parameters.
5. Matched pairs covered Qwen3.5 (0.8B, 2B, 4B), LFM2.5-VL (450M, 1.6B), SmolVLM2 (256M, 500M, 2.2B), and Gemma4 (E2B, E4B).

## Inference and evaluation

The reported comparisons use the same image-conditioned chat prompt and shared maximum-generation budget, with no grammar constraints or external schema repair in the main comparisons. CT stopping behaviour is documented in [the format notes](format.md).

Evaluation uses the deterministic Frame2KG evaluator: localisation-first node matching with an IoU gate, spatial and semantic scoring, and Hungarian assignment. Edges are matched through the resulting node alignment and normalised predicates. The exact evaluator revision used for the published runs is unverified.

Reported metrics are micro Node F1, micro Edge F1, their mean (Graph F1), matched-pair Box IoU, validity, conformity, and median wall-clock seconds/frame. Validity measures parseability with the minimal graph structure; conformity measures schema compliance, including field types and bounding-box values.

The main adapter+base benchmark uses an NVIDIA RTX A6000. Qwen3.5-27B JSON uses an A100 80GB and is not hardware-matched for latency. Bootstrap analysis uses 2,000 paired frame resamples, recomputing micro F1 per replicate with percentile intervals and a fixed seed; the seed value is not given. A separate paired bootstrap resamples the 25 held-out videos.

## GGUF deployment

The reported deployment merged the base and adapter with the trained CT vocabulary rows intact, converted the model to GGUF, and evaluated the decoder quantisations listed in [protocol metadata](paper-protocol.json). Tokenizer entries, their IDs, and the multimodal projector association are relevant to the original conversion and inference scripts. Weights, adapters, GGUF files, and projectors remain external artifacts.

Reported environment:

| Component | Paper setting |
| --- | --- |
| GPU | NVIDIA RTX 3090 Ti |
| LM Studio | 0.4.16 (Build 2) |
| LM Studio llama.cpp runtime | v2.23.1 |
| llama.cpp conversion version | b9518-7c158fbb4 |
| llama.cpp commit | `7c158fbb4aec1bdc9c81d6ca0e785139f4826fae` |

The experiments first swept validation-dev, then evaluated the selected Qwen3.5-2B CT/JSON pair on the full test set. GGUF timings are comparable within this runtime, separately from adapter+base measurements.

Additional ablations repeat JSON inference with Frame2KG grammar constraints (supplementary S5), and compare the standard projector to a Q8_0 projector over 11 decoder settings excluding Q2_K (S6–S7). Projector-effect confidence intervals are paired t-intervals across quantisation settings, distinct from frame-bootstrap intervals.
