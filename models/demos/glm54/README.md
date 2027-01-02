# GLM-5.4 on one Blackhole Galaxy

[zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4), prefill and decode in one process on one 8x4 Galaxy, for vLLM.

**Status: bring-up.** One layer of each type runs on one chip and agrees with the CPU reference. The full model does not run
yet. Prefill for a deployment on several Galaxies is a different path, in `models/demos/deepseek_v3_d_p`.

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
| 2b | The indexer: contexts above 2048 tokens | Next |
| 3 | 78 layers on the 8x4 mesh, short prompts, logits against the reference | |
| 4 | Chunked prefill and traced decode up to 1M tokens | |
| 5 | MTP speculative decode | |
| 6 | vLLM adapter, evaluations | |
| 7 | Image input | |

Code to reuse: the gate, the two-bank attention and their CPU references from `models/demos/deepseek_v3_d_p` (`tt/glm54`,
`reference/glm_5_4`), and the expert, sparse-attention and vLLM adapter code from `models/demos/glm53_flash`.

## One layer on one chip

`tt/functional_decoder.py` uses plain ttnn ops and is the correctness path, not the fast one. Input: real text after the
reference layers 0-2 (layer 0: the embeddings). A prefill of 160 tokens, then 4 decode steps. The table shows the lowest PCC
of these steps, for the layer output and for the part that the layer adds to its input.

| Layer | Prefill, output | Prefill, added | Decode, output | Decode, added |
|---|---|---|---|---|
| 0 (dense) | 0.99999 | 0.99998 | 0.99999 | 0.99998 |
| 3 (sparse) | 0.99999 | 0.99987 | 0.99999 | 0.99982 |
| 26, cycle 0 | 0.99997 | 0.99997 | 0.99999 | 0.99999 |
| 26, cycle 1 | 0.99994 | 0.99996 | 0.99996 | 0.99998 |

The damp gates: `beta` agrees to 0.0003 or better.

## Tests

```bash
pytest --noconftest models/demos/glm54/tests/test_host.py                                      # no device, no weights
GLM54_HF_MODEL=<GLM-5.4-BF16 folder> pytest --noconftest models/demos/glm54/tests/test_host.py  # also the published files
GLM54_HF_MODEL=<GLM-5.4-BF16 folder> pytest models/demos/glm54/tests/test_functional_decoder.py  # one Blackhole chip
```
