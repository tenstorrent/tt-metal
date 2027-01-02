# GLM-5.4 on one Blackhole Galaxy

[zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4), prefill and decode in one process on one 8x4 Galaxy, for vLLM.

**Status: bring-up.** All 78 layers run on one Galaxy, agree with the CPU reference, and serve up to 32 users with vLLM.
Decode is still slow. Prefill for a deployment on several Galaxies is a different path, in `models/demos/deepseek_v3_d_p`.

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
| 3b | All 78 layers on the 8x4 mesh against the full CPU reference | Done |
| 4a | Traced decode, caches split over the chips, decode with up to 1M tokens of cache | Done |
| 4b | Prefill with sparse attention and one op for all experts, with the same weights as decode | Done |
| 4c | Less transfer between the chips in prefill | Done |
| 4d | Decode ops that use more cores, masks and logits on the chips | Done |
| 4e | Fused decode ops, traces in prefill | |
| 5 | MTP speculative decode | |
| 6 | vLLM adapter: up to 32 users, sampling on the host | Done |
| 6b | Evaluations, sampling on the chips | |
| 7 | Image input | |

`models/demos/deepseek_v3_d_p` runs the GLM-5.4 prefill as a stage of a deployment where decode has other chips. It keeps its
own copy of the experts, and a copy of the other weights in each of the 8 rows, so it does not fit beside decode here. This
folder uses its CPU reference, and the same ttnn ops for the sparse attention, the indexer and the experts.

## The layers

`tt/functional_decoder.py`: prefill of one user, decode of up to 32 users together. On the mesh, each chip has 2 of the 64 heads, 8 of the 256 experts and 1/32 of the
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
chunk, the tokens with a score difference above 0.002 must pass the limit 0.9999, and all tokens together 0.9998. (The table
uses 0.001. Measured on layers 26 and 27: 131 of 2048 tokens chose another 8th expert, at differences up to 0.0015.) A decode
token must agree with the reference, or with the reference that has these two experts swapped. The damp gates agree to 0.0003
or better.

## The model

`tt/model.py` runs the 106 passes, the gates, the embedding and the head. `tests/test_model.py::test_part` runs the layers 0-3,
26 and 27 on the 8x4 mesh, 160 tokens of the book, against the CPU reference of the same layers:

| | PCC |
|---|---|
| Hidden states after each of the 8 passes | 0.9997 or better |
| Logits of the prefill | 0.99987 |
| Logits of a prompt and 16 decode steps through the vLLM adapter, from a trace (the same values without) | 0.99993 |

`test_full` runs all 78 layers against `reference/stack.py`, 160 tokens of the book. The expert op works with LoFi math, and
the last column has exact math for the experts:

| | The model | With exact math for the experts (an earlier version) |
|---|---|---|
| Logits of the prefill, PCC | 0.9923 | 0.9928 |
| The same best token | 158 of 160 | 158 of 160 |
| Logits of a prompt and 16 decode steps, PCC | 0.9895 | 0.9947 |
| The same best token | 17 of 17 | 16 of 16 |
| Traced decode, one user | 9.2 tokens/s | 5.5 tokens/s |

The PCC after each pass falls slowly, from 0.9999 after layer 25 to 0.994 after layer 77; no layer has a jump. The 64 tokens
that the model generates after the 160 tokens continue the book passage.

`reference/stack.py` computes the reference of the full model on the CPU, one layer in memory at a time.

## Speed

`tests/test_layer_perf.py`, layer 26, each part as its own trace. Layer 26 has an indexer; only 21 of the 78 layers
have one. The numbers are for single passes. The full model has 106 of them.

Decode, one token for each user, in microseconds. Each user has a cache of this length, and decode attends all of it. An expert
that a token chose costs 130 microseconds, for the read of its weights from DRAM, and the chip with the most of them sets the
time.

| Part | 1 user, 1K tokens of cache | 1 user, 32K | 8 users, 1K | 8 users, 32K | 32 users, 1K | 32 users, 32K |
|---|---|---|---|---|---|---|
| Pass, cycle 0 | 978 | 1372 | 1309 | 2006 | 2029 | 3692 |
| Pass, cycle 1 | 1055 | 1098 | 1425 | 1810 | 2266 | 3293 |
| Attention, cycle 0 | 438 | 836 | 545 | 1241 | 757 | 2422 |
| Indexer | - | 358 | - | 432 | - | 639 |
| Attend the cache | 172 | 212 | 268 | 531 | 446 | 1467 |
| Router and experts | 376 | 377 | 729 | 729 | 978 | 979 |
| Shared expert | 58 | 58 | 58 | 58 | 58 | 58 |
| Sum over the chips | 59 | 59 | 59 | 59 | 59 | 59 |

Prefill, in milliseconds:

| Part | Chunk of 1024, 1K tokens of cache | 1024, 32K | 8192, 32K | 1024, 1M | 8192, 1M |
|---|---|---|---|---|---|
| Pass, cycle 0 | 5.8 | 7.3 | 37.4 | 31.6 | 74.5 |
| Pass, cycle 1 | 5.9 | 6.7 | 35.4 | 25.4 | 53.8 |
| Attention, cycle 0 | 2.0 | 3.4 | 17.5 | 27.7 | 54.7 |
| Indexer | - | 0.6 | 2.3 | 6.3 | 21.3 |
| Attend the cache | 0.4 | 1.2 | 4.4 | 19.8 | 22.7 |
| Router and experts | 2.3 | 2.3 | 9.1 | 2.3 | 9.1 |
| Shared expert | 0.2 | 0.2 | 1.7 | 0.2 | 1.8 |
| Sum over the chips | 0.6 | 0.6 | 4.7 | 0.6 | 4.8 |

Calculated from these numbers for the full model (not measured):

| | 32K tokens of cache | 1M |
|---|---|---|
| Prefill, chunks of 1024 | 1410 tokens/s | 360 tokens/s |
| Prefill, chunks of 8192 | 2170 tokens/s | 1340 tokens/s |

| Decode, calculated: tokens/s for each user (all users) | 1K tokens of cache | 32K |
|---|---|---|
| 1 user | 9.4 (9) | 8.5 (9) |
| 8 users | 7.0 (56) | 5.5 (44) |
| 32 users | 4.5 (144) | 2.9 (93) |

## vLLM

`tt/generator_vllm.py` is the model class for [vllm-tt-plugin](https://github.com/tenstorrent/vllm-tt-plugin) with vLLM 0.34: up
to 32 users, text only, sampling on the host. `vllm_bundle` registers the class and the config, so the plugin does not change:

```bash
export EXTRA_MODELS_DIR=$TT_METAL_HOME/models/demos/glm54/vllm_bundle
export GLM54_CACHE=<folder for the converted weights, 0.8 TB>
MESH_DEVICE="(8, 4)" vllm serve <GLM-5.4-BF16 folder> --max-num-seqs 8 --max-model-len 32768 --no-enable-prefix-caching \
    --additional-config '{"tt": {"trace_region_size": 400000000, "l1_small_size": 32768}}'
```

With converted weights the server is ready after 4 minutes. With 8 users and caches of 32K tokens, each user gets about 4.4
tokens/s, and 28 of 28 short questions had the right answer, 8 at the same time. One user, chunks of 1024 tokens, a number hidden in book text
(measured before step 4d, so decode is faster now):

| Prompt | Time to the first token | Prefill | Decode | The number |
|---|---|---|---|---|
| 2,977 tokens | 2.5 s | 1204 tokens/s | 5.1 tokens/s | Found |
| 9,804 tokens | 7.9 s | 1235 tokens/s | 5.1 tokens/s | Found |
| 29,347 tokens | 22.5 s | 1307 tokens/s | 5.1 tokens/s | Found |

## Tests

```bash
pytest --noconftest models/demos/glm54/tests/test_host.py                                      # no device, no weights
GLM54_HF_MODEL=<GLM-5.4-BF16 folder> pytest --noconftest models/demos/glm54/tests/test_host.py  # also the published files
GLM54_HF_MODEL=<GLM-5.4-BF16 folder> pytest models/demos/glm54/tests/test_functional_decoder.py  # one chip and the 8x4 mesh
GLM54_HF_MODEL=<GLM-5.4-BF16 folder> pytest models/demos/glm54/tests/test_model.py               # the 8x4 mesh
GLM54_HF_MODEL=<GLM-5.4-BF16 folder> pytest models/demos/glm54/tests/test_layer_perf.py -s       # the 8x4 mesh, times
```
