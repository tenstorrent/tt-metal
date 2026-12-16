# MAGI-2

## Introduction

[MAGI-2](https://huggingface.co/sand-ai/MAGI-2-preview) (Sand AI) generates a 10 s video with audio from a text
prompt. The TT-DiT port runs the whole pipeline on a Blackhole Galaxy: text encoder, preview DiT, refiner DiT, video
decoder and audio decoder.

## Details

- Text encoder: Qwen3.5-27B (`hidden_states[-3]`), tensor-parallel over 8 devices along mesh axis 1, the 4 rows
  replicas. Prompts are padded to a length bucket (512, 1024, 2048, 4096 or 7040 tokens), so a new prompt compiles nothing.
- Preview DiT: 40 layers, hidden 3072 with a 4-stream mHC residual, 36 multi-head MoE layers (12 heads x 256
  experts). 896x512, 100 UniPC steps with CFG (conditional and unconditional in one forward).
- Refiner DiT: 30 layers, hidden 4096, block-sparse window attention. 1920x1088, 5 UniPC steps with CFG.
- TurboVAED video decoder (sliding window, frames split over the whole mesh) and the Oobleck audio decoder
  (Stable Audio Open).
- Sequence parallel over mesh axis 1 (ring attention), tensor parallel over axis 0.
- Every model stays loaded after the first call; later calls load and compile nothing.

Output: 249 frames at 1920x1088, 25 fps, with stereo audio.

## Performance

Blackhole Galaxy (4x8), 160 W, one 10 s clip, steady state (second call in the process):

| Stage | Lossless | Low precision |
|-------|----------|---------------|
| Text encode | TBD | TBD |
| Preview denoise (100 steps) | TBD | TBD |
| Refiner denoise (5 steps) | TBD | TBD |
| Video decode | TBD | TBD |
| Audio decode | TBD | TBD |
| **Total** | **TBD** | **TBD** |

The first call also loads the models: about 14 min for the preview DiT from the safetensors checkpoint, less from
its tensor cache.

## Prerequisites

- Cloned [tt-metal repository](https://github.com/tenstorrent/tt-metal)
- Installed [TT-Metalium™ / TT-NN™](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md)
- Blackhole Galaxy (32 chips, 4x8 mesh)
- The [`sand-ai/MAGI-2-preview`](https://huggingface.co/sand-ai/MAGI-2-preview) checkpoint (`preview/`,
  `refiner/`, `text_encoder/`, `turbo_vae/`, `stable-audio-open-1.0/`)
- The Qwen3.5-27B text encoder: MAGI-2's `text_encoder/` files in a directory named `Qwen3.5-27B` (the qwen36 model
  code picks its configuration from the directory name). Its weight cache is written under `TT_CACHE_PATH`, per
  mesh shape (a cache built on a 1x8 mesh is not reused; the first 4x8 run rebuilds it).

## How to Run

```bash
export MAGI2_CKPT=/path/to/MAGI-2-preview            # the checkpoint directory
export MAGI2_TEXT_ENCODER=/path/to/Qwen3.5-27B       # required: a directory named Qwen3.5-27B
export MAGI2_DIT_CACHE=/path/to/magi2_dit_cache      # preview DiT tensor cache (written on the first run)
export MAGI2_REFINER_CACHE=/path/to/magi2_rf_cache   # refiner tensor cache (written on the first run)
export MAGI2_OUTPUT=/path/to/output                  # optional: where the videos go
export MAGI2_FULL_SIZE=1                             # enables the full-size tests

pytest models/tt_dit/tests/models/magi2/test_performance_magi2.py::test_pipeline_full_size -k lossless
pytest models/tt_dit/tests/models/magi2/test_performance_magi2.py::test_pipeline_full_size -k low_precision
```

The test makes two clips with different prompts in one process and checks their CLIP scores; the second clip's
`FULL RUN ... clip 2` log line gives the steady-state times.

From Python, with a 4x8 mesh opened with `FABRIC_1D_RING` (8 KB fabric packets), `trace_region_size=0`
(the pipeline runs untraced by default; `trace=True` needs a trace region, e.g. 640_000_000) and `l1_small_size=24576`
(the device parameters of `test_pipeline_full_size`):

```python
from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline

pipe = Magi2Pipeline(
    mesh_device,
    "/path/to/MAGI-2-preview",
    text_encoder_dir="/path/to/Qwen3.5-27B",
    preview_cache_dir="/path/to/magi2_dit_cache",
    refiner_cache_dir="/path/to/magi2_rf_cache",
    low_precision=False,
)
result = pipe("A red fox runs through fresh snow at dawn.", seed=42)
result["video"]  # uint8 (249, 1088, 1920, 3) at result["fps"]
result["audio"]  # float32 (samples, 2) at result["audio_sample_rate"]
```

## Precision

- Lossless (default): bf16 weights, HiFi2 linears with fp32 accumulation.
- `low_precision=True`: bf8 weights in both DiTs, LoFi routed experts and refiner linears, LoFi attention with bf8
  K / V, and the decoders' lower-precision configuration. Faster, with a small loss in accuracy.
