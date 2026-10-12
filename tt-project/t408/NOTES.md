# t408: FastH3 Turbo v1.0 baseline at 10 s and 6 s (blx01)

Setup: test_pipeline_turbo_minimax_h3.py (bff7d82040c, adds the 6 s duration and MINIMAX_H3_TURBO_SAVE_DIR),
fl2va, 768p (1344x768), seed 0, v1.0 4-step adapter (alpha 128, scale 1.0), keyframe kf_t2va_f0.png, 4x8,
sp=8 tp=4. blx01 worktree /var/tmp/fasth3/t408/b. Timings are relative only: blx01 runs at the 900 MHz clamp.
Each table is the test's own perf block, timed after the in-process warmup (program cache misses 0 in all stages).

## 10 s (243 frames), broker job 857, timed run (save on), 1 replay
JIT-fill jobs 839 and 849 both hit the 400 s warm deadline in "Warming audio decode lengths" (cold JIT,
0/1631 then 1631/2930 cache hits); they filled the cache, and the timed job 857 then passed (warmup done at 344 s,
process wall 405 s).
```
================================================================================
MINIMAX-H3 PERFORMANCE RESULTS
================================================================================
Task: fl2va-turbo
Image Size: 1344x768
Num Frames: 243 @ 24 fps (10.12 s)
Inference Steps: 5 (4 denoise steps)
sequence_length:75449, bucket:76800, waste:1.8%
DiT Configuration: sp=8 axis 1, tp=4 axis 0
Mesh Shape: (4, 8)
Topology: Ring, 2 links
adapter minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors
video shift 6.0, audio shift 3.0
--------------------------------------------------------------------------------
Text Encoding             |   0.5865s
VAE Encode                |   0.1800s
Denoising (total)         |  12.5923s
Denoising (per step)      |   3.1481s
VAE Decoding              |   1.8850s
Audio Decoding            |   0.0956s
Total Pipeline            |  15.3867s
================================================================================
```
Denoise breakdown: preamble 0.1s | first step 3.1s | steady 9.3s over 3 steps (3110 ms/step).
VAE decode profile: 1.87 s over 13 waves / 392 units.

Saved for later tasks (blx01, /var/tmp/fasth3/t408/out_t10/):
- fl2va_turbo_1344x768_10s_seed0_latents.pt (VAE input latents, shape (1, 24, 72, 48, 84), 28 MB)
- fl2va_turbo_1344x768_10s_seed0_video_yuv420.pt (decoded video, 529 MB)
- fl2va_turbo_1344x768_10s_4fwd.mp4

## 6 s (158 frames), broker job 859 (JIT-fill job, 1 replay)
The JIT-fill job already ran warm (6128/6338 JIT hits, warmup done at 197 s, process wall 240 s), so its table is
a valid warm measurement.
```
================================================================================
MINIMAX-H3 PERFORMANCE RESULTS
================================================================================
Task: fl2va-turbo
Image Size: 1344x768
Num Frames: 158 @ 24 fps (6.58 s)
Inference Steps: 5 (4 denoise steps)
sequence_length:49965, bucket:52736, waste:5.3%
DiT Configuration: sp=8 axis 1, tp=4 axis 0
Mesh Shape: (4, 8)
Topology: Ring, 2 links
adapter minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors
video shift 6.0, audio shift 3.0
--------------------------------------------------------------------------------
Text Encoding             |   0.7308s
VAE Encode                |   0.2390s
Denoising (total)         |   7.7614s
Denoising (per step)      |   1.9404s
VAE Decoding              |   1.1802s
Audio Decoding            |   0.0796s
Total Pipeline            |  10.0354s
================================================================================
```
Denoise breakdown: preamble 0.2s | first step 1.9s | steady 5.6s over 3 steps (1871 ms/step).
VAE decode profile: 1.16 s over 8 waves / 252 units.

## 6 s timed job (2 replays): broker job 864
Each replay's perf block, verbatim:
```
================================================================================
MINIMAX-H3 PERFORMANCE RESULTS
================================================================================
Task: fl2va-turbo
Image Size: 1344x768
Num Frames: 158 @ 24 fps (6.58 s)
Inference Steps: 5 (4 denoise steps)
sequence_length:49965, bucket:52736, waste:5.3%
DiT Configuration: sp=8 axis 1, tp=4 axis 0
Mesh Shape: (4, 8)
Topology: Ring, 2 links
adapter minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors
video shift 6.0, audio shift 3.0
--------------------------------------------------------------------------------
Text Encoding             |   0.6059s
VAE Encode                |   0.1887s
Denoising (total)         |   7.6981s
Denoising (per step)      |   1.9245s
VAE Decoding              |   1.1773s
Audio Decoding            |   0.0896s
Total Pipeline            |   9.7887s
================================================================================

================================================================================
MINIMAX-H3 PERFORMANCE RESULTS
================================================================================
Task: fl2va-turbo
Image Size: 1344x768
Num Frames: 158 @ 24 fps (6.58 s)
Inference Steps: 5 (4 denoise steps)
sequence_length:49965, bucket:52736, waste:5.3%
DiT Configuration: sp=8 axis 1, tp=4 axis 0
Mesh Shape: (4, 8)
Topology: Ring, 2 links
adapter minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors
video shift 6.0, audio shift 3.0
--------------------------------------------------------------------------------
Text Encoding             |   0.6079s
VAE Encode                |   0.1023s
Denoising (total)         |   7.7529s
Denoising (per step)      |   1.9382s
VAE Decoding              |   1.1656s
Audio Decoding            |   0.0800s
Total Pipeline            |   9.7459s
================================================================================
```
Other log lines:
```
VAE decode profile: 0.84 s over 1 waves / 28 units (32 devices, 28.0 units/wave)
[t286] construction warmup done at 186 s
denoise breakdown: preamble 0.2s (rope 0.0s) | first step 1.9s | steady 5.6s over 3 steps (1871 ms/step)
VAE decode profile: 1.16 s over 8 waves / 252 units (32 devices, 31.5 units/wave)
program cache misses: {'encoder': 0, 'vae_encode': 0, 'denoising': 0, 'vae': 0, 'audio': 0}
denoise breakdown: preamble 0.2s (rope 0.0s) | first step 1.9s | steady 5.6s over 3 steps (1870 ms/step)
VAE decode profile: 1.16 s over 8 waves / 252 units (32 devices, 31.5 units/wave)
program cache misses: {'encoder': 0, 'vae_encode': 0, 'denoising': 0, 'vae': 0, 'audio': 0}
[t408] process wall 240 s
```

## Videos and stills (g15blx02, tt-project/state/t408/mp4/)
- t10_seed0.mp4 (10.16 s), stills t10_seed0_tiles.png (frames 0, 72, 144, 241)
- jit6_seed0.mp4 (6.61 s), stills jit6_seed0_tiles.png (frames 0, 72, 144, 156)
Visual check: both are a coherent single fox trotting across sunlit snow, no smearing or colour drift.
Frame 0 of both shows a faint ghost of a second fox behind the first (same in both, so from the keyframe/first
latent, not the length). The 10 s clip shows a small second fox far in the background around frame 144 (6 s);
the 6 s clip has none. Worth watching on seeds 1-4 when the 5-seed baseline runs.

## Drops
None. No chip drops or broker recoveries hit our jobs (839, 849, 857, 859, 864). Jobs 839/849 failed on the
test's own warm deadline, not on the device.

## Job script note
device-lint started refusing setsid between jit6 and t6 (2026-10-12 06:54Z). run408.sh now runs pytest directly in
the broker's process group under timeout --foreground -k 10 (commit 032e749d53b).
