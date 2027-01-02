# GLM-5.4 on one Blackhole Galaxy

[zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4), prefill and decode in one process on one 8x4 Galaxy, for vLLM.

**Status: bring-up.** One layer of each type runs on one chip and on the 8x4 mesh and agrees with the CPU reference.
The model code runs six of the 78 layers from the embedding to the logits. The full model has not run yet. Prefill for a deployment on several Galaxies is a different path, in `models/demos/deepseek_v3_d_p`.

## Model

| | |
|---|---|
| Size | 754.0 B parameters: 734.4 B routed experts, 18.9 B other text, 0.7 B vision |
| Layers | 78 decoder layers + 1 MTP layer, hidden size 6144 |
| Loop | Layers 26-53 run two times with the same weights: 26 + 28 + 28 + 24 = 106 layer passes |
| Damp gate | After each cycle: `x = input + beta * (output - input)`. `beta` is one scalar per token |
| Attention | Multi-head latent attention, top-2048 sparse. 21 layers compute a top-k, the others share it |
| Cycle 1 attention | The cycle-0 cache at the cycle-0 top-k, plus the last 128 positions of its own cache, in one softmax |
| MoE | 256 experts, 8 per token, 1 shared expert. Layers 0-2 are dense |
| Context | 1,048,576 tokens |

## DRAM plan

`tt/memory_plan.py`, estimates from the config. 31.8 GiB per chip, and 3 GiB of it are kept for traces and working buffers
(an assumption). Caches are bfp8. "Copies" is the number of copies on the mesh.

| Experts | Other weights | Copies, other weights | Copies, cache | Weights per chip (GiB) | Left for caches (GiB) | Users at 128K | Users at 1M |
|---|---|---|---|---|---|---|---|
| bfp8 | bf16 | 8 | 4 | 31.5 | -2.7 | - | - |
| bfp8 | bfp8 | 8 | 4 | 27.4 | 1.4 | 1 | 0 |
| bfp8 | bf16 | 1 | 4 | 23.8 | 5.0 | 6 | 0 |
| bfp8 | bf16 | 1 | 1 | 23.8 | 5.0 | 25 | 3 |
| bfp4 | bf16 | 8 | 4 | 20.8 | 8.0 | 10 | 1 |
| bfp4 | bf16 | 1 | 1 | 13.1 | 15.7 | 80 | 10 |

The model fits with bfp8 experts, but only if the other weights are split over the 32 chips. The GLM-5.3-Flash layout (one
copy of them in each of the 8 rows) does not fit. bfp4 experts need an accuracy check against bf16 first.

## Plan

| Step | Content | State |
|---|---|---|
| 1 | Config, loop schedule, checkpoint layout, DRAM plan | Done |
| 2 | One layer of each type on one chip against the CPU reference, real weights: dense, sparse, both loop cycles, gates. Prefill and decode, up to 2048 tokens | Done |
| 2b | The indexer and chunked prefill: contexts above 2048 tokens | Done |
| 3a | The layers on the 8x4 mesh, one copy of each large weight | Done |
| 3b | All 78 layers on the 8x4 mesh against the full CPU reference | Next |
| 4a | Traced decode, caches split over the chips, decode with up to 1M tokens of cache | Done |
| 4b | Prefill with sparse attention and one op for all experts, with the same weights as decode | Done |
| 4c | Less transfer between the chips, and traces, in prefill | |
| 4d | Fewer, larger ops in decode | |
| 5 | MTP speculative decode | |
| 6 | vLLM adapter, evaluations | |
| 7 | Image input | |

`models/demos/deepseek_v3_d_p` runs the GLM-5.4 prefill as a stage of a deployment where decode has other chips. It keeps its
own copy of the experts, and a copy of the other weights in each of the 8 rows, so it does not fit beside decode here. This
folder uses its CPU reference, and the same ttnn ops for the sparse attention, the indexer and the experts.

## The layers

`tt/functional_decoder.py`, for one user. On the mesh, each chip has 2 of the 64 heads, 8 of the 256 experts and 1/32 of the
MLP weights. Prefill and decode use the same weights.

Each chip holds 1/32 of the cached tokens (`tt/cache_layout.py`). Each prefill chunk gives the same number of tokens to each
chip, for example 32 of 1024 or 256 of 8192. The cache of cycle 1 is a ring of two chunks, because cycle 1 reads only its
last 128 tokens.

| | Prefill, a chunk of tokens | Decode, one token |
|---|---|---|
| Attention | The cache goes to all chips. Each chip does its own tokens with all heads (`sparse_sdpa`) | All heads go to all chips. Each chip attends its own part of the cache, and a sum joins the softmax |
| Indexer | `indexer_score_dsa`, `topk_large_indices` | Each chip sends its best 2048 scores |
| Experts | `unified_routed_expert_moe` for the 8 experts of the chip, `post_combine_reduce` | The same op. It reads only the experts that the token needs |

Lowest PCC against the CPU reference on the 8x4 mesh, published weights, book text after the reference layers 0-2. Each context
has prefill chunks and then 4 decode steps. Above 2048 tokens, the chip and the reference select 98.9 % or more of the same
tokens on average.

| Layer | Tokens | Cycle | After the attention | Output, clear choice | Output, all | 1 chip: output, all |
|---|---|---|---|---|---|---|
| 0 (dense) | 160 | - | 0.99999 | - | 0.99998 | 0.99998 |
| 3 (sparse) | 160 | - | 0.99999 | 0.99999 | 0.99998 | 0.99998 |
| 26 (loop, indexer) | 160 | 0 | 0.99998 | 0.99997 | 0.99989 | 0.99991 |
| 26 (loop, indexer) | 160 | 1 | 0.99997 | 0.99994 | 0.99991 | 0.99992 |
| 26 (loop, indexer) | 3072 | 0 | 0.99998 | 0.99998 | 0.99989 | 0.99986 |
| 26 (loop, indexer) | 3072 | 1 | 0.99999 | 0.99998 | 0.99994 | 0.99994 |
| 27 (loop, shared top-k) | 3072 | 0 | 0.99998 | 0.99997 | 0.99997 | 0.99997 |
| 27 (loop, shared top-k) | 3072 | 1 | 0.99999 | 0.99999 | 0.99999 | 0.99999 |
| 26 (loop, indexer) | 5120, in chunks of 4096 | 0 | 0.99997 | 0.99997 | 0.99988 | - |
| 26 (loop, indexer) | 5120, in chunks of 4096 | 1 | 0.99999 | 0.99998 | 0.99995 | - |
| 27 (loop, shared top-k) | 5120, in chunks of 4096 | 0 | 0.99998 | 0.99997 | 0.99996 | - |
| 27 (loop, shared top-k) | 5120, in chunks of 4096 | 1 | 0.99999 | 0.99999 | 0.99999 | - |

"Clear choice": if the 8th and the 9th expert of a token have almost the same score, the chip can choose the other one. In a
chunk, the tokens with a score difference above 0.001 must pass the limit 0.9999, and all tokens together 0.9998. A decode
token must agree with the reference, or with the reference that has these two experts swapped. The damp gates agree to 0.0003
or better.

## The model

`tt/model.py` runs the 106 passes, the gates, the embedding and the head. `tests/test_model.py::test_part` runs the layers 0-3,
26 and 27 on the 8x4 mesh, 160 tokens of the book, against the CPU reference of the same layers:

| | PCC |
|---|---|
| Hidden states after each of the 8 passes | 0.9997 or better |
| Logits of the prefill | 0.99987 |
| Logits of 16 decode steps, from a trace (the same values without) | 0.99993 |

The expert op works with LoFi math. With exact math for the experts, the logits of the prefill had PCC 0.99993.

`reference/stack.py` computes the reference of the full model on the CPU, one layer in memory at a time.

## Speed

`tests/test_layer_perf.py`, layer 26, one user, each part as its own trace. Layer 26 has an indexer; only 21 of the 78 layers
have one. The numbers are for single passes. The full model has 106 of them.

Decode, one token, in microseconds. A pass has about 60 small ops.

| Part | 1K tokens of cache | 32K | 1M |
|---|---|---|---|
| Pass, cycle 0 | 1385 | 1926 | 4240 |
| Pass, cycle 1 | 1510 | 1585 | 3436 |
| Attention, cycle 0 | 515 | 1060 | 3364 |
| Indexer | - | 390 | 884 |
| Attend the cache | 131 | 209 | 2053 |
| Router and experts | 297 | 325 | 356 |
| Shared expert | 37 | 62 | 95 |

Prefill, in milliseconds:

| Part | Chunk of 1024, 1K tokens of cache | 1024, 32K | 8192, 32K | 1024, 1M | 8192, 1M |
|---|---|---|---|---|---|
| Pass, cycle 0 | 8.8 | 10.3 | 61.5 | 34.6 | 99.0 |
| Pass, cycle 1 | 8.8 | 9.6 | 58.8 | 28.3 | 77.5 |
| Attention, cycle 0 | 4.2 | 5.8 | 36.0 | 30.1 | 73.5 |
| Indexer | - | 0.7 | 3.1 | 6.4 | 22.1 |
| Attend the cache | 2.0 | 2.7 | 16.5 | 21.4 | 35.1 |
| Router and experts | 2.3 | 2.3 | 9.1 | 2.3 | 9.1 |
| Shared expert | 0.2 | 0.2 | 1.7 | 0.2 | 1.8 |
| Sum over the chips | 1.3 | 1.3 | 10.4 | 1.3 | 10.5 |

From these numbers, the full model has a prefill speed of about 990 tokens/s (chunks of 1024) or 1300 tokens/s (chunks of 8192)
at 32K tokens of cache, and about 330 or 950 tokens/s at 1M. This is a calculation, not a measurement.

## Tests

```bash
pytest --noconftest models/demos/glm54/tests/test_host.py                                      # no device, no weights
GLM54_HF_MODEL=<GLM-5.4-BF16 folder> pytest --noconftest models/demos/glm54/tests/test_host.py  # also the published files
GLM54_HF_MODEL=<GLM-5.4-BF16 folder> pytest models/demos/glm54/tests/test_functional_decoder.py  # one chip and the 8x4 mesh
GLM54_HF_MODEL=<GLM-5.4-BF16 folder> pytest models/demos/glm54/tests/test_model.py               # the 8x4 mesh
GLM54_HF_MODEL=<GLM-5.4-BF16 folder> pytest models/demos/glm54/tests/test_layer_perf.py -s       # the 8x4 mesh, times
```
