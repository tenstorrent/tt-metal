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

Accuracy vs HF fp32 (measured 2026-12-02; bar: cosine >= 0.99 per chunk / query / band, both for the
projected float vectors and the int8 output). Details: [doc/full_model](doc/full_model/README.md).

| Case | min cos float | min cos int8 | int8 exact | ranking vs HF |
|---|---|---|---|---|
| README example: 2 contextual docs (3 + 2 chunks), query, non-contextual | 0.999990 | 0.999941 | 0.80-0.89 | identical (both modes) |
| padded batch of 2 documents | 0.999980 | 0.999918 | 0.82 | - |
| images: min_pixels / page / max_pixels (8 bands) / 2-image batch | >= 0.99996 | >= 0.99984 | 0.81-0.85 | - |
| cross-modal: 5 queries vs 30 bands of 5 images | >= 0.99994 | >= 0.99983 | 0.76-0.82 | page ranking and top band identical; band pairs swapped only within HF gap <= 0.005 (8 of 2175, max gap 0.00102; doc/full_model) |
| contextual documents 8192 / 32768 tokens | 0.999932 / 0.999234 | 0.999841 / 0.998674 | 0.75 / 0.61 | - |
| contextual documents 131072 / 262144 tokens (200 / 404 chunks) | 0.997928 / 0.992868 | 0.997893 / 0.992716 | 0.49 / 0.48 | - |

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
tests/pcc/                  PCC tests vs HF fp32 (real weights), determinism, fallback audit;
                            test_model*.py: end to end vs HF encode*
doc/                        stage reports and the context contract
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
