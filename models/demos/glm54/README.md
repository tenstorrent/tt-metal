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
| 4 | Traced decode, and caches split over the chips for contexts up to 1M tokens | |
| 5 | MTP speculative decode | |
| 6 | vLLM adapter, evaluations | |
| 7 | Image input | |

Code to reuse: the gate, the two-bank attention and their CPU references from `models/demos/deepseek_v3_d_p` (`tt/glm54`,
`reference/glm_5_4`), and the expert, sparse-attention and vLLM adapter code from `models/demos/glm53_flash`.

## The layers

`tt/functional_decoder.py` uses plain ttnn ops and is the correctness path, not the fast one. On the mesh, each chip has 2 of
the 64 heads, 8 of the 256 experts and 1/32 of the MLP weights. A layer pass has three collectives: a gather of the latent
vectors, a sum after the attention, and a sum after the MLP and the experts. The caches are copied to every chip.

Lowest PCC against the CPU reference, published weights, book text after the reference layers 0-2. "Added" is what the layer
adds to its input. Context: prefill tokens + decode steps. Above 2048 tokens the chip and the reference pick 99.8 % the same
tokens on average.

| Layer | Context | 1 chip, output | 1 chip, added | 32 chips, output | 32 chips, added |
|---|---|---|---|---|---|
| 0 (dense) | 160 + 4 | 0.99998 | 0.99998 | 0.99998 | 0.99997 |
| 3 (sparse) | 160 + 4 | 0.99999 | 0.99984 | 0.99999 | 0.99984 |
| 26, cycle 0 | 160 + 4 | 0.99993 | 0.99993 | 0.99995 | 0.99995 |
| 26, cycle 1 | 160 + 4 | 0.99996 | 0.99997 | 0.99997 | 0.99998 |
| 26, cycle 0 | 3072 + 4 | 0.99991 | 0.99992 | 0.99991 | 0.99992 |
| 26, cycle 1 | 3072 + 4 | 0.99969 | 0.99844 | 0.99969 | 0.99843 |
| 27, cycle 0 (shared top-k) | 3072 + 4 | 0.99997 | 0.99998 | 0.99997 | 0.99998 |
| 27, cycle 1 | 3072 + 4 | 0.99999 | 0.99996 | 0.99999 | 0.99996 |

If the 8th and the 9th expert of a token have almost the same score, the chip can pick the other one. The tests then use a
lower limit for that decode token (the lowest row, layer 26 cycle 1, is one such token). The damp gates agree to 0.0003 or better.

## The model

`tt/model.py` runs the 106 passes, the gates, the embedding and the head. `tests/test_model.py::test_part` runs the layers 0-3,
26 and 27 on the 8x4 mesh, 160 tokens of the book, against the CPU reference of the same layers:

| | PCC |
|---|---|
| Hidden states after each of the 8 passes | 0.9997 or better |
| Logits of the prefill | 0.99993 |
| Logits of 16 decode steps | 0.99994 |

`reference/stack.py` computes the reference of the full model on the CPU, one layer in memory at a time.

## Tests

```bash
pytest --noconftest models/demos/glm54/tests/test_host.py                                      # no device, no weights
GLM54_HF_MODEL=<GLM-5.4-BF16 folder> pytest --noconftest models/demos/glm54/tests/test_host.py  # also the published files
GLM54_HF_MODEL=<GLM-5.4-BF16 folder> pytest models/demos/glm54/tests/test_functional_decoder.py  # one chip and the 8x4 mesh
GLM54_HF_MODEL=<GLM-5.4-BF16 folder> pytest models/demos/glm54/tests/test_model.py               # the 8x4 mesh
```
