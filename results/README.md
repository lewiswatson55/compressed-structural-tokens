# Reported results

Measurements from the camera-ready [paper](../docs/papers/watson2026compressed.pdf) and [supplement](../docs/papers/watson2026compressed_supp.pdf).

## Target token counts

Main-paper Table 1. Train JSON is the actual minified response target. Pretty JSON is a reference baseline. CT markers are counted as single tokenizer entries; the fixed cl100k reference hard-counts the markers as one token each. Counts cover 18,773 graph rows including validation-dev.

| Tokenizer | Train JSON | Pretty JSON | CT | Reduction vs train | Reduction vs pretty |
| --- | ---: | ---: | ---: | ---: | ---: |
| cl100k (reference) | 8.12M | 13.09M | 6.51M | 19.8% | 50.3% |
| Qwen3.5 | 8.51M | 15.40M | 6.90M | 18.9% | 55.2% |
| Gemma4 | 8.49M | 15.25M | 6.75M | 20.5% | 55.7% |
| SmolVLM2 | 9.49M | 13.90M | 7.18M | 24.3% | 48.4% |
| LFM2.5 | 9.61M | 13.63M | 6.89M | 28.3% | 49.5% |

## Matched backbone comparisons

Main-paper Table 2; non-quantised adapter+base inference, 2,849 test frames. Graph F1 is the mean of micro Node F1 and micro Edge F1 before rounding.

| Backbone | JSON Graph F1 | CT Graph F1 | JSON Edge F1 | CT Edge F1 |
| --- | ---: | ---: | ---: | ---: |
| SmolVLM2 256M | 0.220 | 0.256 | 0.062 | 0.084 |
| LFM2.5-VL 450M | 0.254 | 0.384 | 0.029 | 0.179 |
| SmolVLM2 500M | 0.293 | 0.297 | 0.121 | 0.121 |
| Qwen3.5 0.8B | 0.407 | 0.441 | 0.211 | 0.249 |
| LFM2.5-VL 1.6B | 0.409 | 0.442 | 0.217 | 0.255 |
| Gemma4 E2B | 0.399 | 0.405 | 0.200 | 0.214 |
| Qwen3.5 2B | 0.430 | 0.463 | 0.230 | 0.274 |
| SmolVLM2 2.2B | 0.361 | 0.372 | 0.174 | 0.190 |
| Gemma4 E4B | 0.423 | 0.432 | 0.225 | 0.245 |
| Qwen3.5 4B | 0.444 | 0.456 | 0.243 | 0.269 |

Qwen3.5-2B CT has a Graph F1 95% bootstrap interval of [0.454, 0.471]. Its paired difference from Qwen3.5-27B JSON is +0.0045, with 95% CI [-0.0011, +0.0105] (supplementary S2–S3). This supports no statistically significant difference under that analysis; it does not establish equivalence of the models.

## Textual-marker ablation

Supplementary Table S4; same RTX A6000 adapter+base runtime and full test split.

| Variant | Added tokens | Node F1 | Edge F1 | Graph F1 | Mean output tokens | Median s/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JSON | 0 | 0.629 | 0.230 | 0.430 | 412 | 17.6 |
| CT-Textual | 0 | 0.648 | 0.268 | 0.458 | 640 | 27.3 |
| Atomic CT | 14 | 0.651 | 0.274 | 0.463 | 344 | 16.4 |

The paired Graph F1 effect of serialisation structure (CT-Textual minus JSON) is +0.0281 [0.0223, 0.0339]. The additional atomic-token effect is +0.0047 [0.0001, 0.0094]. Atomic CT reduces mean output length by 46% relative to CT-Textual. This ablation attributes most of the accuracy gain to structure and most of the efficiency gain to atomicity.

## Full-test GGUF deployment

Main-paper Table 3; Qwen3.5-2B on 2,849 test frames, RTX 3090 Ti, LM Studio / llama.cpp. These timings are separate from the adapter+base runtime above. The [JSON transcription](qwen35-2b-gguf.json) includes node/edge scores, validity, conformity, and latency for both formats.

| Quantisation | CT Graph F1 | JSON Graph F1 | CT validity (%) | JSON validity (%) | CT median s/frame | JSON median s/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F16 | 0.417 | 0.405 | 99.9 | 99.6 | 2.05 | 2.13 |
| Q8_0 | 0.416 | 0.401 | 100.0 | 99.7 | 1.67 | 1.72 |
| Q6_K | **0.424** | 0.404 | 100.0 | 99.7 | 1.57 | 1.63 |
| Q5_K_M | 0.419 | 0.401 | 100.0 | 99.9 | 1.47 | 1.57 |
| Q5_K_S | 0.420 | 0.400 | 100.0 | 99.8 | 1.37 | 1.64 |
| Q4_K_M | 0.410 | 0.387 | 99.9 | 99.5 | 1.36 | 1.64 |
| Q4_K_S | 0.404 | 0.377 | 100.0 | 99.5 | 1.34 | 1.49 |
| IQ4_XS | 0.418 | 0.395 | 99.9 | 99.8 | 1.41 | 1.53 |
| Q3_K_L | 0.324 | 0.319 | 98.9 | 81.0 | 1.50 | 1.63 |
| Q3_K_M | 0.281 | 0.221 | 97.4 | 55.7 | 1.48 | 1.97 |
| Q3_K_S | 0.264 | 0.325 | 94.0 | 92.0 | 1.54 | 1.74 |
| Q2_K | 0.000 | 0.000 | 0.0 | 0.0 | 4.40 | 4.73 |

CT Q6_K achieves the highest CT Graph F1 in this sweep. CT Q4_K_S is the fastest CT setting that approximately matches JSON F16 quality (0.404 vs 0.405). Both formats become unreliable at 3-bit; the paper treats the JSON Q3_K_S increase as unstable decoding. Q2_K fails for both formats.

## Additional ablations

- **Grammar-constrained JSON:** supplementary S5 reports near-100% validity through most of the 3-bit regime, but lower Graph F1 wherever unconstrained JSON remains healthy. At Q3_K_M, constrained outputs are 100% valid but Edge F1 is only 0.013. Parseability alone does not establish faithful content.
- **Q8_0 multimodal projector:** supplementary S6–S7 report paired mean Graph F1 deltas of +0.0013 for CT and -0.0010 for JSON across 11 decoder settings, excluding Q2_K. Both 95% paired t-intervals include zero. Median latency does not improve.
- **Layout ablation:** supplementary S1 reports a canonical cl100k reduction of 19.8% against minified JSON and 50.3% against pretty JSON. Numeric identifiers and item-level end markers were not retained.

The full PDFs contain the additional reference models, validation-dev sweep figures, confidence intervals, and complete ablation tables.
