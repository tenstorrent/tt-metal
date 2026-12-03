# pplx-embed-v2-context-0.6b on TTNN

TTNN bring-up of [perplexity-ai/pplx-embed-v2-context-0.6b](https://huggingface.co/perplexity-ai/pplx-embed-v2-context-0.6b)
(HF revision `6d1fddab0a18478acc0a51edd1e81333fe441095`) on one Blackhole P150a.

The model is a Qwen3.5 encoder: a 12-layer text stack alternating Gated DeltaNet linear attention
(layers 0, 2, ..., 10) and gated full attention (layers 1, 3, ..., 11, bidirectional), a 12-layer
vision tower, chunk-span mean pooling and a 1024-d contextual projection with int8 tanh quantization.

## What works

The whole model runs on device with HF's public API: `encode` (contextual and non-contextual
documents), `encode_queries` and `encode_images`, from token embedding and the vision tower through
the image-feature merge, 3D MRoPE, the 12-layer text stack, chunk-span pooling, the contextual
projection and int8 quantization (and optional L2 normalization). HF's own `prepare_inputs` /
`prepare_images` prepare the inputs on host; only the final embeddings are read back.

```python
import ttnn
from models.demos.pplx_embed_v2_context.demo.embedding_model import TtPplxContextualEmbedder

device = ttnn.open_device(device_id=0)
model = TtPplxContextualEmbedder(device)
chunk_embeddings = model.encode(documents, normalize_embeddings=True)       # one (chunks, 1024) per doc
query_embeddings = model.encode_queries([["What drives scientific breakthroughs?"]], normalize_embeddings=True)
image_embeddings = model.encode_images([page], normalize_embeddings=True)   # one (bands, 1024) per image
```

Demo and tests:

```bash
python models/demos/pplx_embed_v2_context/demo/demo.py          # README example + image retrieval on TT
python models/demos/pplx_embed_v2_context/demo/demo.py --hf     # + HF fp32 CPU scores side by side
PPLX_LONG_CONTEXT=1 python models/demos/pplx_embed_v2_context/demo/demo.py   # + a 32768-token document
pytest models/demos/pplx_embed_v2_context/tests/pcc            # default suite (e2e + per-module PCC)
PPLX_LONG_CONTEXT=1 pytest models/demos/pplx_embed_v2_context/tests/pcc/test_model_long.py  # to 262144
```

Accuracy of the functional bring-up (fp32 residual, bf16 weights, HiFi4) vs HF fp32 (bar: cosine >= 0.99 per chunk /
query / band, both for the projected float vectors and the int8 output). The optimized text path's accuracy is in
[Performance](#performance). Details: [doc/full_model](doc/full_model/README.md).

| Case | min cos float | min cos int8 | int8 exact | ranking vs HF |
|---|---|---|---|---|
| README example: 2 contextual docs (3 + 2 chunks), query, non-contextual | 0.999990 | 0.999941 | 0.80-0.89 | identical (both modes) |
| padded batch of 2 documents | 0.999980 | 0.999918 | 0.82 | - |
| images: min_pixels / page / max_pixels (8 bands) / 2-image batch | >= 0.99996 | >= 0.99984 | 0.81-0.85 | - |
| cross-modal: 5 queries vs 30 bands of 5 images | >= 0.99994 | >= 0.99983 | 0.76-0.82 | page ranking and top band identical; band pairs swapped only within HF gap <= 0.005 (8 of 2175, max gap 0.00102; doc/full_model) |
| contextual documents 8192 / 32768 tokens | 0.999932 / 0.999234 | 0.999841 / 0.998674 | 0.75 / 0.61 | - |
| contextual documents 131072 / 262144 tokens (200 / 404 chunks) | 0.997928 / 0.992868 | 0.997893 / 0.992716 | 0.49 / 0.48 | - |

## Performance

Text-only document embedding on one Blackhole p150 (the whole device, 12x10 worker grid; an 11x10 grid is also
supported). Timed: the device forward from prepared device inputs, through trace replay, to
`ttnn.synchronize_device`. Not timed: tokenization, input upload, readback. Inputs are contextual documents of
several chunks each (HF `prepare_inputs`); every iteration uses freshly prepared inputs.

All numbers below are measured on a Blackhole p150, not estimated; only the "Target" column is an estimate.

Measured with the bring-up's own benchmark `tests/perf/perf.py` (commit af586409750a on the bring-up branch: B rows of
512 random token ids, task "query", one trace of the whole text path, average of 10 trace replays after 3 warmups,
traced output checked equal to the eager output). This model traces its own forward, so run the script with
`PPLX_TRACE=0` to let it capture the trace:

| ISL 512 | perf.py avg latency | tok/s (B x 512) | Bring-up, same script and device |
|---|---|---|---|
| B8 | 18.02 ms | 227,328 | 221.4 ms |
| B16 | 30.18 ms | 271,418 | 434.1 ms |
| B32 | 45.25 ms | 362,086 | 1036.5 ms |

```bash
PPLX_TRACE=0 pytest models/demos/pplx_embed_v2_context/tests/perf/perf.py::test_perf -s   # perf.py from the bring-up branch
```

Measured with `tests/perf/bench.py` (real-text contextual documents, every shape gated against HF fp32):

| ISL | Batch | ms | tok/s | Target tok/s | Fraction of target | min cosine | mean cosine |
|---|---|---|---|---|---|---|---|
| 512 | 8 | 18.47 | 211,787 | 389,000 | 0.544 | 0.99683 | 0.99771 |
| 512 | 16 | 30.85 | 253,729 | 380,000 | 0.668 | 0.99683 | 0.99770 |
| 512 | 32 | 46.00 | 340,294 | 378,000 | 0.900 | 0.99557 | 0.99702 |
| 1024 | 8 | 31.62 | 253,485 | 375,000 | 0.676 | 0.99620 | 0.99715 |
| 1024 | 16 | 47.79 | 335,389 | 365,000 | 0.919 | 0.99527 | 0.99677 |
| 1024 | 32 | 131.66 | 243,507 | 364,000 | 0.669 | 0.99732 | 0.99799 |
| 2048 | 8 | 52.52 | 308,462 | 349,000 | 0.884 | 0.99632 | 0.99735 |
| 2048 | 16 | 141.99 | 228,155 | 339,000 | 0.673 | 0.99723 | 0.99791 |
| 2048 | 32 | 301.49 | 214,914 | 337,000 | 0.638 | 0.99710 | 0.99791 |

tok/s counts valid (unpadded) tokens; the documents are about 4 % shorter than the nominal ISL. Cosine is vs HF fp32
CPU, the worse of the projected float vectors and the int8 output, per chunk (min) and over all chunks (mean); a
ragged batch of 8 documents (60-2000 tokens) gives min 0.99751, a batch of 32 documents of about 16 tokens gives
min 0.99160. The fastest shapes are those with 16,384 rows (batch x padded length): above that the residual stream no
longer fits in L1 and the fused add + RMSNorm prologues are off; below it the device is not filled.

The targets are 80 % of an estimated pure math / DRAM roofline per shape (BFP8 weights, LoFi). They are estimates,
not guarantees.

Test status of this path: `tests/perf/bench.py` gates every shape at the embedding level (cosine >= 0.99 per chunk,
mean >= 0.995). Several functional-stage tests in `tests/pcc` compare raw hidden states against HF fp32 with a PCC
bar of 0.995 written for the fp32-residual bring-up; with the bf16 residual and bfp8 weights they measure 0.96-0.993
(0.962 for the 128-token case) and 0.883 for one batch with a 77-token row, which is still under investigation.
`test_text_model_chunked_equals_unchunked` (0.987 / 0.990 vs 0.9999) and `test_text_model_long` at 16k / 32k tokens
(0.982 / 0.986) miss the same bar. The cross-modal and README ranking tests compare near-ties and flip between runs.

Run (from the tt-metal root, with the python environment active):

```bash
python models/demos/pplx_embed_v2_context/tests/perf/bench.py                      # all configs, gate + score
python models/demos/pplx_embed_v2_context/tests/perf/bench.py --configs 512x32 --no-ragged
python models/demos/pplx_embed_v2_context/tests/perf/profile_forward.py --batch 16 --isl 512   # per-op device profile
```

`bench.py` builds the HF fp32 reference on CPU on its first run (a few minutes) and caches it under
`PPLX_REF_CACHE_DIR` (default `~/.cache/pplx_embed_v2_context/reference`). `PPLX_TRACE=0` runs the forward eagerly
(needed for per-op profiling).

What makes it fast (design: [doc/perf](doc/perf/README.md)):

- Precision policy: bf16 residual stream, bfp8 weights and mixer / MLP inputs, LoFi projections (HiFi2 where the
  accuracy budget needs it), fp32 statistics and recurrence state.
- Metal trace: one captured program sequence per input shape, replayed with persistent input buffers.
- Gated DeltaNet on `ttnn.generic_op` kernels: fused causal conv + SiLU + q/k L2 norm, a fused chunked
  recurrence, and a fused gated RMSNorm; gates computed in one pass over the input.
- Fused qkv projection + q/k RMSNorm + RoPE in one program for the full-attention layers.
- Fused residual add + RMSNorm, carried across layer boundaries.
- Row-owning matmuls: each core owns whole tile rows of the activations and streams weight panels once, with
  SwiGLU, add + RMSNorm and the attention sigmoid gate fused as epilogues.
- Batched key-masked SDPA for the attention core at bench lengths, with padded lengths aligned to its chunking.
- L1 placement of the residual stream and the embedding output where they fit.

## Status

| Stage | Scope | State |
|---|---|---|
| P1a functional text | every text layer kind + 12-layer stack, PCC vs HF fp32 to 8192 tokens | done, see [doc/functional_text](doc/functional_text/README.md) |
| P1b long context | text stack to the advertised 262144 tokens | done, see [doc/functional_text](doc/functional_text/README.md) (P1b section) |
| P2 vision | vision tower + merger, PCC per block and tower vs HF fp32, min_pixels to max_pixels | done, see [doc/functional_vision](doc/functional_vision/README.md) |
| P3 full model | image merge, 3D MRoPE, pooling, projection, quantization, HF-API wrapper, demo | done, see [doc/full_model](doc/full_model/README.md) |

## Layout

```
reference/hf_reference.py   HF fp32 CPU reference with per-layer hooks (reused by later stages)
reference/hf_vision_reference.py  HF fp32 vision-tower reference (per-block captures, test images)
reference/hf_e2e_reference.py     HF encode / encode_queries / encode_images reference + e2e cases
tt/model.py                 full model: image merge, half-step 3D MRoPE, stack, head (doc/full_model)
tt/pooling.py               span pooling, contextual projection, int8 quantization, L2 normalize
tt/vision/                  vision tower: input prep, patch / pos embed, 2D rotary, LayerNorm,
                            attention, MLP, block, merger, VisionModel (doc/functional_vision)
tt/config.py                TextConfig (from the HF config) and PrecisionConfig
tt/weights.py               checkpoint access, LazyWeight builders (setup only)
tt/embedding.py             token embedding
tt/rms_norm.py              RMSNorm (zero-centered Qwen3.5 form and the plain GDN form)
tt/rope.py                  partial interleaved MRoPE (device cos/sin gather) + rotate-half apply
tt/attention.py             gated full attention, bidirectional, block-diagonal windowed SDPA
tt/gated_deltanet.py        Gated DeltaNet prefill: causal conv + chunked delta rule + gated norm
tt/mlp.py                   SiLU-gated MLP
tt/decoder_layer.py         decoder layer, both kinds
tt/text_model.py            text stack (embedding, 12 layers, final norm), host input prep / readback
tests/perf/bench.py         throughput + accuracy bench (HF fp32 reference built on first use)
tests/perf/profile_forward.py  per-op device profile of the text forward
tests/pcc/                  PCC tests vs HF fp32 (real weights), determinism, fallback audit;
                            test_model*.py: end to end vs HF encode*
doc/                        stage reports and the context contract; doc/perf: performance design
demo/demo.py                README example + image retrieval on device (--hf: HF scores alongside)
demo/embedding_model.py     TtPplxContextualEmbedder: HF API (encode, encode_queries, encode_images)
```

Modules follow the TT-Transformers v2 style: a config dataclass holding `LazyWeight`s, a
`from_state_dict` / `from_weight` constructor (all torch work happens there), and a `forward` over
ttnn tensors only.

## Running the tests

```bash
source <env>   # tt-metal python_env, TT_METAL_HOME, PYTHONPATH
export PPLX_REF_CACHE_DIR=/path/to/cache   # optional; HF references are memoized here
pytest models/demos/pplx_embed_v2_context/tests/pcc -q
```

The first run downloads nothing if the HF snapshot is cached; it computes HF fp32 references on CPU
(about 15 s at 8192 tokens) and stores them under `PPLX_REF_CACHE_DIR`
(default `~/.cache/pplx_embed_v2_context/reference`).
