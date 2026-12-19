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

## Speed presets (lossy)

`Magi2Pipeline(..., speed_preset="fast" | "fastest")` (default `None`: the reference sampler) trades some fidelity
to the reference sampler for speed, in either precision. Per call the preset's text-to-video or image-to-video
settings apply (`SPEED_PRESETS` in `pipeline_magi2.py`):

- Preview step caching (`Magi2Config.preview_cache`, DBCache as in `utils/dbcache.py`): every step runs layer 0;
  after 10 computed steps, a step whose layer-0 change moved less than 5 % (relative L1, measured separately on the
  conditional and unconditional video and audio rows) since the last computed step skips layers 1-39 and adds their
  last residual instead, at most 2 (fast) or 3 (fastest) steps in a row: 45 or 39 of the 100 steps compute. Two
  extra hidden-state buffers, 0.17 GiB per chip. TaylorSeer extrapolation made MAGI-2 worse and is off.
- Refiner: no unconditional forward (its guidance is 2.0; the refined video stays within 39 dB PSNR of the
  reference refiner's); fastest also runs 3 refiner steps instead of 5.

Blackhole Galaxy, 160 W, 10 s clip with audio at 1920x1088, second call (no loads, no new programs):

| Mode, precision | Reference | fast | fastest |
|---|---|---|---|
| Text to video, low precision | 153.6 s | 76.3 s (2.01x) | 64.8 s (2.37x) |
| Image to video, low precision | 172.8 s | 87.8 s (1.97x) | 74.6 s (2.32x) |
| Text to video, lossless | 174.9 s | 86.8 s (2.01x) | 73.7 s (2.37x) |
| Image to video, lossless | 195.7 s | 100.2 s (1.95x) | 84.1 s (2.33x) |

Against the reference sampler at the same precision and seed (preview video, mean over 9 text and 10 image
prompts): frames PCC 0.95 (text) / 0.93 (image), audio PCC 0.86 / 0.88. These measure divergence, not
quality: the model is chaotic, and low precision itself lands at PCC 0.80 (video latent) / 0.83 (audio latent)
from lossless on the same prompt. Judge by viewing: `test_lossy_magi2.py` writes base-vs-candidate side-by-side
mp4s.

Step caching also runs with a traced preview (each layer range is its own trace). `test_lossy_magi2.py::
test_speed_preset_guard` (about 7 min) checks the fastest preset against the reference sampler on one prompt: frames
PCC, audio PCC and lag, CLIP and no new programs on a repeat call.

Other options measured and not in the presets: fewer preview steps (70 / 50: a different trajectory, PCC 0.73 /
0.67), a guidance interval (the unconditional pass every 2nd step: the audio degrades, PCC 0.80), refiner 1-2 steps
(33-36 dB from the reference refiner, slightly softer detail), and other placements of the same number of computed
steps (lower thresholds with longer runs, shorter warmup with the last 4 steps computed): no consistent gain.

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
