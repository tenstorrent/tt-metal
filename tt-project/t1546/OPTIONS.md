# Task 1546: every option of the device VAE decode that can change its output

Code read: origin/ltx-rt 1c36a9150127 (models/tt_dit/models/vae/minimax_h3/{vae,decoder,temporal}_minimax_h3.py,
pipelines/minimax_h3/{pipeline_minimax_h3,policy}.py). The VAE folder is byte-identical in f0920c13c067, the tree task 1513
decoded with and the tree this task's job runs on. "Served" is Mystic (v1tm025) as task 1513's load switches give it.
Arm = the name of the row in job 1 (run1546.sh); "left out" = no key and no driver argument (spec: listed, not run).

| # | option | key or driver argument | served value | arm |
|---|--------|------------------------|--------------|-----|
| 1 | tile overlap in space at decode (blend width at the tile joins) | env `H3_VAE_TILE_OVERLAP` at load; `vae.set_decode_tile_overlap(n)` per decode; per-job list `VAE_TILE_OVERLAP_32` (policy.py:447, ErosMax jobs only) when the key is unset | 32 (serving sets the key at load for this model); the tree's default is 64 | `ov64` |
| 2 | packing of spare tile columns (follows the overlap key) | attribute `vae.pack_spare_columns` | on (overlap key set) | `nopack` |
| 3 | tile size 256 px | constructor argument only; the decoder's unit (1,24,7,16,16) is fixed by the weights | 256 | left out |
| 4 | where tiles are stitched: device (bfloat16 canvas) or host (float32 blend) | `vae.device_stitch`; host stitch only with float output | device | `hoststitch` (with float output) |
| 5 | stitch exchange on the device | `vae.stitch_exchange`: strips / gather / neighbor | strips (falls back to gather where strips cannot serve) | `gather`, `neighbor` |
| 6 | output type = the export step on the device | pipeline argument `vae_output_type`; `vae.decode(output_type=)` | yuv420: canvas clamped to [-1,1], cast to bfloat16, BT.601 limited range (Y = 109.5 luma + 125.5), chroma = 2x2 mean, uint8 by truncation (floor, no +0.5) | `float` (pixels read back as float, rounded once on the host, RGB to ffmpeg as the reference was) |
| 7 | join in time (cross-fade of 5 frames at 17-21, 34-38, 51-55, 68-72, 85-89) on uint8 with a fixed per-pixel threshold pattern (the chunk-join fix 988af3f8762d, 1f60777b73a1) | no key; a float decode fades in float | uint8 with thresholds | inside `float` |
| 8 | chunks in time (clip_length 17, token_drop 3, tokens_chunk_size 5, token_overlap 2, frame_overlap 5, frame_pre_padding 3: 6 chunks for 32 latent frames) | the VAE's config.json (model definition) | as the config | left out |
| 9 | decoder matmul and SDPA fidelity (blocks; not proj_in/proj_out) | env `H3_VAE_DECODER_MM_FIDELITY` (lofi/hifi2/hifi3/hifi4) at load; `vae.decoder_matmul_fidelity` + decoder rebuild | unset: Linear's own config, SDPA HiFi2 with fp32_dest_acc off | `hifi4` (rebuild in the job; else job 2) |
| 10 | decoder number format: bfloat16 weights and activations, SDPA fp32_dest_acc off, RoPE HiFi4 | none: `_make_decoder` forwards no dtype (the decoder class has a `dtype` argument the VAE never passes; a float32 build would write a new weight cache) | bfloat16 | left out |
| 11 | bfloat16 cast of decoded tiles before the device stitch and of the canvas before the yuv step | none | bfloat16 | left out (the `hoststitch` arm goes around the first) |
| 12 | uint8 by truncation in the yuv kernel (typecast bf16 to u8 floors) | none | floor | left out (the `float` arm rounds on the host) |
| 13 | assembly beside the decode | env `H3_VAE_ASSEMBLE_BESIDE_DECODE` (0 = off); `vae.assemble_beside_decode` | on ("same bytes" by the code's comment) | `nobeside` (expected equal bytes) |
| 14 | waves per device | `vae.waves_per_device` (pipeline: 2); read only on the host-stitch path | 2 | no arm of its own (inside `hoststitch`) |
| 15 | chroma ramp trim on the request path (`ChromaRampTrim`, U/V only) | env `MINIMAX_H3_CHROMA_RAMP_TRIM` (0 = off); listed jobs only: ErosMax v1 turbo 10 s two-pass | not on a Mystic 4 s one-pass job | not on this path |
| 16 | mp4 export of the frames (x264) | env `LTX_EXPORT_PRESET`, `LTX_EXPORT_CRF`, `LTX_EXPORT_LOSSLESS` (serving side) | serving's own | not varied: every clip of this task, the reference too, is encoded alike (libx264 veryfast crf 17 mbtree=0 yuv420p) |
| 17 | encoder number format `H3_VAE_ENCODER_BF16` | env | float32 | not the decode |

The reference (authors' decode): ComfyUI `comfy.sd.VAE(...).decode(video)`, float32, host CPU; frames `(x.clamp(0,1)*255).round()` RGB PNG,
then ffmpeg to yuv420p. Its own tiling and chunking: not read.

The chunk-join fix (order of message id 3131): 988af3f8762d (12-03), follow-up 1f60777b73a1 (12-05). Both are ancestors of
f0920c13c067, so task 1513's decode ran with it.
