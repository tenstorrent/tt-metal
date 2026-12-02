# pplx-embed-v2-context-0.6b on TTNN

TTNN bring-up of [perplexity-ai/pplx-embed-v2-context-0.6b](https://huggingface.co/perplexity-ai/pplx-embed-v2-context-0.6b)
(HF revision `6d1fddab0a18478acc0a51edd1e81333fe441095`) on one Blackhole P150a.

The model is a Qwen3.5 encoder: a 12-layer text stack alternating Gated DeltaNet linear attention
(layers 0, 2, ..., 10) and gated full attention (layers 1, 3, ..., 11, bidirectional), a 12-layer
vision tower, chunk-span mean pooling and a 1024-d contextual projection with int8 tanh quantization.

## Status

| Stage | Scope | State |
|---|---|---|
| P1a functional text | every text layer kind + 12-layer stack, PCC vs HF fp32 to 8192 tokens | done, see [doc/functional_text](doc/functional_text/README.md) |
| P1b long context | text stack to the advertised 262144 tokens | done, see [doc/functional_text](doc/functional_text/README.md) (P1b section) |
| P2 vision | vision tower + merger, PCC per block and tower vs HF fp32, min_pixels to max_pixels | done, see [doc/functional_vision](doc/functional_vision/README.md) |
| P3 full model | pooling, projection, quantization, demo | not started |

## Layout

```
reference/hf_reference.py   HF fp32 CPU reference with per-layer hooks (reused by later stages)
reference/hf_vision_reference.py  HF fp32 vision-tower reference (per-block captures, test images)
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
tests/pcc/                  PCC tests vs HF fp32 (real weights), determinism, fallback audit
doc/                        stage reports and the context contract
demo/                       (later stage)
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
