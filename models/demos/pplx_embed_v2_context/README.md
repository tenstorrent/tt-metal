# pplx-embed-v2-context-0.6b on TTNN

TTNN implementation of [perplexity-ai/pplx-embed-v2-context-0.6b](https://huggingface.co/perplexity-ai/pplx-embed-v2-context-0.6b)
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

Accuracy of the functional implementation (fp32 residual, bf16 weights, HiFi4) vs HF fp32 (bar: cosine >= 0.99 per chunk /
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

### Text embeddings

Text-only document embedding on one Blackhole p150 (the whole device, 12x10 worker grid; an 11x10 grid is also
supported). Timed: the device forward from prepared device inputs, through trace replay, to
`ttnn.synchronize_device`. Not timed: tokenization, input upload, readback. Inputs are contextual documents of
several chunks each (HF `prepare_inputs`); every iteration uses freshly prepared inputs.

All numbers below are measured on a Blackhole p150 with a 12x10 worker grid, not estimated; only the "Target" column
is an estimate.

Measured with the bring-up's own benchmark `tests/perf/perf.py` (commit af586409750a on the bring-up branch
`gtobarTT/pplx_embed_v2_context_bringup`; it is not part of this folder, so copy it from that branch into `tests/perf` first:
B rows of 512 random token ids, task "query", one trace of the whole text path, average of 10 trace replays after 3 warmups,
traced output checked equal to the eager output). This model traces its own forward, so run the script with
`PPLX_TRACE=0` to let it capture the trace:

| ISL 512 | perf.py avg latency | tok/s (B x 512) | Target tok/s (latency) | Fraction of target | Bring-up, same script and device |
|---|---|---|---|---|---|
| B8 | 10.48 ms | 390,983 | 389,000 (10.52 ms) | **1.01** (above target) | 221.4 ms |
| B16 | 19.68 ms | 416,363 | 380,000 (21.58 ms) | **1.10** (above target) | 434.1 ms |
| B32 | 37.97 ms | 431,486 | 378,000 (43.30 ms) | **1.14** (above target) | 1036.5 ms |

perf.py feeds random token ids, exactly 512 tokens per row, and counts B x 512 tokens, so its tok/s is higher than the
real-text document bench below for the same shape.

```bash
PPLX_TRACE=0 pytest models/demos/pplx_embed_v2_context/tests/perf/perf.py::test_perf -s   # perf.py from the bring-up branch
```

Real-text documents, measured with `tests/perf/bench.py` (contextual documents, every shape gated against HF fp32).
tok/s here counts real, unpadded tokens (about 489 per 512-token row) and the timing includes chunk pooling; each timed
call also copies fresh inputs into the trace buffers and returns fresh outputs. Its tok/s is therefore lower than
perf.py's for the same shape:

| ISL | Batch | ms | tok/s | Target tok/s | Fraction of target | min cosine | mean cosine |
|---|---|---|---|---|---|---|---|
| 512 | 8 | 11.28 | 346,704 | 389,000 | 0.891 | 0.99668 | 0.99789 |
| 512 | 16 | 21.35 | 366,511 | 380,000 | 0.965 | 0.99640 | 0.99778 |
| 512 | 32 | 39.78 | 393,518 | 378,000 | 1.041 | 0.99562 | 0.99760 |
| 1024 | 8 | 22.24 | 360,350 | 375,000 | 0.961 | 0.99580 | 0.99712 |
| 1024 | 16 | 41.71 | 384,287 | 365,000 | 1.053 | 0.99614 | 0.99744 |
| 1024 | 32 | 83.01 | 386,220 | 364,000 | 1.061 | 0.99590 | 0.99741 |
| 2048 | 8 | 45.65 | 354,900 | 349,000 | 1.017 | 0.99629 | 0.99746 |
| 2048 | 16 | 90.88 | 356,491 | 339,000 | 1.052 | 0.99524 | 0.99720 |
| 2048 | 32 | 181.81 | 356,390 | 337,000 | 1.058 | 0.99524 | 0.99731 |

tok/s counts valid (unpadded) tokens; the documents are about 4 % shorter than the nominal ISL. Cosine is vs HF fp32
CPU, the worse of the projected float vectors and the int8 output, per chunk (min) and over all chunks (mean). On top
of the shapes above, a ragged batch of 8 documents (60-2000 tokens) gives min 0.99687, 32 documents of about 16 tokens
in 3-8 chunks give min 0.99987, 8 single-chunk documents of 1-64 tokens give min 0.99787, and 32 documents of 3-6
chunks of 1-5 tokens give min 0.99834 (0.953 with the fast path alone). The 1024x32, 2048x16 and 2048x32 batches
(more than 16,384 packed rows) run as sub-batches of 16,384 rows inside one trace, so they reach the throughput of
1024x16 and 2048x8.

Short spans take a more precise path, chosen per row (see the precision policy below). A row runs on it if one of its
chunks is shorter than 9 tokens, or shorter than 32 tokens in a row of fewer than 64 tokens. A batch with such rows and
ordinary rows is split in two: the ordinary rows run the fast path and the short rows run the precise path, both
inside one trace, and their outputs are joined on device. The precise path is several times slower per token, so the rows that
take it are the cost of the accuracy: the document shapes above have no such row, and their cosines are 0.9953 or
better. Batches with a chunk shorter than 64 tokens also run the last layer's MLP down projection with bf16 instead
of bfp8 weights. Between 9 and 16 tokens, chunks in long rows still run on the fast path, where a few chunks have been seen
below 0.99 in tests with random short chunks (worst 0.948).
The fast path is sized for 16,384 rows (batch x padded length): above that the residual stream no longer fits in L1
and the fused add + RMSNorm prologues are off, so larger batches of rows up to 2048 tokens are split into groups of at
most 16,384 rows; below it the device is not filled, which the 2D programs for small row counts partly make up for.

The targets are 80 % of an estimated pure math / DRAM roofline per shape (BFP8 weights, LoFi). They are estimates,
not guarantees.

Test status of this path: `tests/perf/bench.py` gates every shape at the embedding level (cosine >= 0.99 per chunk,
mean >= 0.995). Several functional tests in `tests/pcc` compare raw hidden states against HF fp32 with a PCC
bar of 0.995 written for the fp32-residual functional implementation; with the bf16 residual and bfp8 weights they measure 0.966-0.994
(0.967 for the 128-token case) and 0.852 for one batch with a 77-token row, which is still under investigation.
`test_text_model_chunked_equals_unchunked` (0.987 / 0.988 vs 0.9999), `test_text_model_fallback_audit` (0.980; its
no-torch-call and no-host-conversion checks pass) and `test_text_model_long` at 16k / 32k tokens (0.982 / 0.986) miss
the same bar. In the last full run of `tests/pcc` on an 11x10 grid, 145 tests passed, 8 were skipped and the 13
tests that miss this PCC bar plus `test_model_cross_modal` failed. The cross-modal and README ranking tests compare near-ties and flip
between runs (28 of 2175 band pairs swapped, the largest HF gap 0.0057 against the 0.005 tolerance).

Run (from the tt-metal root, with the python environment active):

```bash
python models/demos/pplx_embed_v2_context/tests/perf/bench.py                      # all configs, accuracy gate + throughput
python models/demos/pplx_embed_v2_context/tests/perf/bench.py --configs 512x32 --no-ragged
python models/demos/pplx_embed_v2_context/tests/perf/profile_forward.py --batch 16 --isl 512   # per-op device profile
```

`bench.py` builds the HF fp32 reference on CPU on its first run (a few minutes) and caches it under
`PPLX_REF_CACHE_DIR` (default `~/.cache/pplx_embed_v2_context/reference`). `PPLX_TRACE=0` runs the forward eagerly
(needed for per-op profiling).

What makes it fast (design: [doc/perf](doc/perf/README.md)):

- Precision policy: bf16 residual stream, bfp8 weights and mixer / MLP inputs, LoFi projections (HiFi2 where the
  accuracy budget needs it), fp32 statistics and recurrence state. Rows with a very short chunk run a precise twin
  of the model (fp32 residual, bf16 weights, HiFi4, exact attention), because short spans expose per-token error that
  long spans average out; batches with chunks shorter than 64 tokens use a bf16 copy of the layer-11 down projection.
- Metal trace: one captured program sequence per input shape, replayed with persistent input buffers.
- Gated DeltaNet on `ttnn.generic_op` kernels: fused causal conv + SiLU + q/k L2 norm, a fused chunked
  recurrence, and a fused gated RMSNorm; gates computed in one pass over the input. Folded rows reset the recurrence
  state exactly, q/k/v and the gated output are block float, and the recurrence forms its zero initial state itself.
- Fused qkv projection + q/k RMSNorm + RoPE in one program for the full-attention layers: a 2D program (grid column
  = head, grid row = row block, weights resident per column), or a 1D row-owning one on the key-padding bias route.
  The attention gate projection with the sigmoid gate is fused as well: 2D below 2 tile rows per core, with its
  intermediates in L1, else row-owning with the o projection and alternating weight-sender cores.
- Fused residual add + RMSNorm, carried across layer boundaries; at small row counts the residual lives in each
  core's own L1 slice between the norm programs.
- Row-owning matmuls: each core owns whole tile rows of the activations and streams weight panels once, with
  SwiGLU, add + RMSNorm and the attention sigmoid gate fused as epilogues. At up to about 4.5k rows a column-group
  variant (rows multicast along grid rows, weight panels down grid columns) runs the MLP gate/up and GDN qkv + z
  projections.
- Batches above 16,384 packed rows run as groups of at most 16,384 rows in one trace.
- Batched key-masked SDPA for the attention core at bench lengths, with padded lengths aligned to its chunking.
- L1 placement of the residual stream, the embedding output and the residual deltas of the out projections where they
  fit.

### Image embeddings

1024x1024 RGBA PNG images on one Blackhole chip. One image is 4096 patches and 1034 tokens and gives 8 band embeddings.
Timed: `run_features(features, "image")` = host tables, upload, device forward (metal trace) and readback of the int8
vectors; median over changing images after warm-up. Not timed: PNG decoding and the HF image processor.

| Worker grid | Images per call | ms per call | Images/s |
|---|---|---|---|
| 11x10 (p300c, one chip) | 1 | 9.4 | 107 |
| 11x10 (p300c, one chip) | 4 | 31.8 | 126 |
| 11x10 (p300c, one chip) | 8 | 65.1 | 123 |
| 11x10 (p300c, one chip) | 16 | 131.0 | 122 |
| 12x10 (p150) | 1 | 9.0 | 111 |
| 12x10 (p150) | 4 | 26.9 | 149 |
| 12x10 (p150) | 8 | 54.9 | 146 |
| 12x10 (p150) | 16 | 124.7 | 128 |

The host checks and converts the pixels on torch's threads. With several processes on one host, set `OMP_NUM_THREADS` so
that processes x threads is at most the number of cores; otherwise some calls take several times longer.

Accuracy against HF fp32 (cosine per band, int8 vectors), on 24 images that are not part of the tests (photos, generated
images, plots, screenshots, printed text, handwriting, nearly blank pages): mean over the images 0.997 to 0.998 on both
grids, lowest single band 0.9904 (12x10) and 0.9907 (11x10), both on a full page of handwriting; all images
without handwriting are at 0.996 or better. `tests/pcc/test_image_pipeline.py` checks calls with changing image sizes in any order.

Calls of 16 images have more rows than the fast text path takes (16,384), so equal images run in equal groups. Under
continuous load the chip lowers its clock, which is why large calls take longer per image.

Known issue: repeated calls are expected to be bit-identical, and in nearly all stress runs they were. In one run of 140,139
calls with the same image, on one p300c chip, 13 calls returned different vectors. The size of the differences was not
recorded. Another 668,000 such calls on the same and three other p300c chips did not show it again; the cause is not known.

The first call after a change of image size, batch size or between text and images replaces the captured trace, which
takes 0.2 to 0.5 s for one image and 0.4 to 1.2 s for four, depending on the host.

What makes it fast (`tt/vision/`): bfp8 weights and LoFi matmuls; the attention of a block (`attention_ring.py`), its MLP
(`mlp_ring.py`) and its norms (`ln_split.py`) are one `ttnn.generic_op` program each; the softmax of all blocks but the first
uses an exponential that costs one SFPU instruction per 32 values (`kernels/global_attention/exp_bits.h`). The scores of the
first block are too large for it, so that block uses `ttnn.transformer.scaled_dot_product_attention`.

## Status

| Part | Scope | State |
|---|---|---|
| Functional text | every text layer kind + 12-layer stack, PCC vs HF fp32 to 8192 tokens | done, see [doc/functional_text](doc/functional_text/README.md) |
| Long context | text stack to the advertised 262144 tokens | done, see [doc/functional_text](doc/functional_text/README.md) ("Long context" section) |
| Vision | vision tower + merger, PCC per block and tower vs HF fp32, min_pixels to max_pixels | done, see [doc/functional_vision](doc/functional_vision/README.md) |
| Full model | image merge, 3D MRoPE, pooling, projection, quantization, HF-API wrapper, demo | done, see [doc/full_model](doc/full_model/README.md) |

## Layout

```
reference/hf_reference.py   HF fp32 CPU reference with per-layer hooks (also used by the other references)
reference/hf_vision_reference.py  HF fp32 vision-tower reference (per-block captures, test images)
reference/hf_e2e_reference.py     HF encode / encode_queries / encode_images reference + e2e cases
tt/model.py                 full model: image merge, half-step 3D MRoPE, stack, head (doc/full_model)
tt/precise.py               short-span routing and the precise twin (a second import of the package)
tt/pooling.py               span pooling, contextual projection, int8 quantization, L2 normalize
tt/vision/                  vision tower: input prep, patch / pos embed, 2D rotary, LayerNorm,
                            attention, MLP, block, merger, VisionModel (doc/functional_vision)
tt/config.py                TextConfig (from the HF config) and PrecisionConfig
tt/weights.py               checkpoint access, LazyWeight builders (setup only)
tt/embedding.py             token embedding
tt/rms_norm.py              RMSNorm (zero-centered Qwen3.5 form and the plain GDN form)
tt/rope.py                  partial interleaved MRoPE (device cos/sin gather) + rotate-half apply
tt/attention.py             gated full attention, bidirectional, block-diagonal windowed SDPA, precise variant
tt/gated_deltanet.py        Gated DeltaNet prefill: causal conv + chunked delta rule + gated norm
tt/mlp.py                   SiLU-gated MLP
tt/decoder_layer.py         decoder layer, both kinds
tt/text_model.py            text stack (embedding, 12 layers, final norm), host input prep / readback
tests/perf/bench.py         throughput + accuracy bench (HF fp32 reference built on first use)
tests/perf/profile_forward.py  per-op device profile of the text forward
tests/pcc/                  PCC tests vs HF fp32 (real weights), determinism, fallback audit;
                            test_model*.py: end to end vs HF encode*
doc/                        functional reports and the context contract; doc/perf: performance design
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
(default `<checkout>/../tt-cache/pplx_embed_v2_context/reference`).
