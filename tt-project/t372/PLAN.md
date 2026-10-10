# t372: next LTX-2.5 conv VAE decode optimizations (CPU-only plan, 2026-10-10)

Inputs: #332 FINDINGS, #349 profile (t334/PROFILE.md, blx01 job 452, ba3636df5ee), #362/#363 blocking sweep
(dad2d7a90cc), #365 fused YUV default (d2c3d298f96), #366 standard e2e (jobs 504/510, t366/results).
All numbers are at the blx01 900 MHz clamp: relative only (user #230).

## Where the warm decode time goes (estimate at t48 head 90ed8257bac)

E2e "VAE decode" row: 0.51 s at d2c3d298f96 (job 510). Device op sum: 480 ms in #349, minus ~46 ms
(final unpatchify, gone with fused YUV), minus ~35-40 ms (#363 T_out_block 2) = **~400 ms device**.
So the e2e row at head should be ~0.47 s, of which **~70 ms is not device ops** (upload, YUV plane
readback of ~454 MB yuv420, per-shard host scatter, sync). Not yet measured directly.

| part | ms (approx) | note |
|---|---:|---|
| conv3d | 330-340 | res512b x8 ~129, res128 x8 ~69, res256 x12 ~66, up_all_x1 ~24, up_time ~16, res1024 x4 ~12, up_space ~11, res512a ~10, up_all/2 ~8, conv_out ~5 |
| LayerNorm (fused norm+SiLU, 37 ops) | ~40 | 0.9-2 ms each, ~30% of DRAM BW |
| halo (neighbor_pad) | ~15 | |
| AllBroadcast (exact-shard reshard after upsamples) | ~9 | 2 ops |
| RgbToYuv | ~3 | |
| non-device tail | ~70 | readback + host scatter; split unknown |

conv3d runs at 12-37% of HiFi2 peak and ~10-18% of DRAM BW: it is bound by the vol2col reader
(data movement), not math. The floor from #332 is ~0.17-0.2 s.

Side finding: the `conv3d blocking [fallback]`/`[NONE]` warnings in the e2e log are the single-frame
I2V encoder (T=3, `num_frames=1`) and the audio VAE (1x1 mesh), not the 145-frame decode; the decoder
keys match the table exactly. Not in the timed t2v path.

## Ranked next tasks (ms saved per effort)

1. **Readback tail** (expected 20-50 ms, low-medium effort, bytes identical). Measure the split, then port
   #56922's `wide_rows` rgb_to_yuv writer + deferred readback, and make sure the C++/AVX2 planar concat
   is built and used.
2. **Blocking sweep of the layers #363 did not touch** (10-25 ms, low effort, bit-identical with
   C_in_block fixed): res128 (Cout_block 64 of 128), up_all_x1 (20% peak), up_all/2, res1024 (12%),
   up_time, up_space, conv_out, conv_in.
3. **LayerNorm** (15-25 ms, medium-high effort): sharded / wider-grid norm+SiLU, or fold it into the
   conv3d reader.
4. **Exact-shard reshard -> halo-only exchange** (6-8 ms, medium effort, bit-identical).
5. **conv3d vol2col reuse** (50-150 ms, high effort, C++): reuse the kh/kw window in L1 and roll the T
   window instead of re-reading each input stick 27 times. The only lever left above ~50 ms.

Verdict: 2 and 4 are marginal (each <=5% of the decode). 1 is cheap and likely worthwhile. 3 is
mid-size. Only 5 can move the decode toward the 0.2 s floor. Bigger e2e win outside this goal:
audio decode (0.48 s) now equals the VAE row; upstream #56922 (ad2792e70b0 on main) cut H3 audio
from 1.31 to 0.18 s with a vocoder rewrite that t48 does not have.

## Rules common to every task
- Base: origin/ttp/t48-ltx25-integrated @ 90ed8257bac (or newer head), own worktree; land with
  `ttp push` on t48. Nothing to ltx-rt (#226). No PRs.
- Device: blx01 broker only (blx03 out, g15blx02 paused), one project job at a time, full 4x8 mesh
  (sweeps may `create_submesh(2,4)` with `LTX_CONV3D_BLOCKING_MESH=4,8`). Data under
  /var/tmp/fasth3/<task> on blx01; nothing on blx01 /home. device-lint before each job.
- Fresh build: one JIT-fill job first (-t <= 600), then timed arms. -t = measured +50%, <= 600 s;
  unmeasured: 600. One A/B pair per job.
- Speed: relative only at the clamp, both arms same box same job. Headline e2e number: standard
  `test_pipeline_ltx_distilled` (LTX_VERSION=2.5 LTX25_DIFFVAE=0, 8+3, -t 570), timing table quoted verbatim.
- Quality gate vs the unoptimized conv VAE decode of the same latents: bit-identical changes need equal
  output md5 (or PCC 1.0 / max abs diff 0); others need PCC >= 0.9999 and PSNR >= 45 dB on 5 seeds,
  then VBench + a still frame per seed when in doubt. Show the user a video path and still at a milestone.

## Norm+SiLU fold into conv3d after the #374 row ring was rejected (#378, 2026-10-10, CPU-only)
#375 allowed the fold only inside the vol2col reuse work (item 5). #374 rejected that reuse, so without
the ring each input stick is still gathered ~3.6x per output voxel (t374 DESIGN.md @2044b745d5f), and
x2 again for layers whose shard is rebuilt per c_out block (res512b, res128).

Inputs: #375 job 527, V0 weighted 41.66 ms (res128 x9, res256 x12, res512b x8; 900 MHz, relative).
#375 has no per-layer split, so it is split by elements per call (res128 76.8M, res256 38.4M,
res512b 39.2M): res128 ~19.7 ms, res256 ~13.1, res512b ~8.9.

Model (rough): the norm is RMSNorm over all C, but conv3d gathers C_in_blk slices (64/128 of up to 512),
so a stats pass stays as its own op (~half of today's time). The fold removes only the apply+write half
(-0.5T) and adds the scale+SiLU (~0.25T of work) on every gathered copy, k times, on compute (the reader
RISC has no SFPU): net = -0.5T + 0.25T*k.

| layer | T (ms) | k | net (ms, + = slower) |
| res512b | 8.9 | 3.6 x2 = 7.2 | +11.6 |
| res256 | 13.1 | 3.6 | +5.2 |
| res128 | 19.7 | 7.2 (3.6 if one c_out pass) | +25.6 (+7.9) |
| total | 41.7 | | about +25 to +42 ms slower |

Even at k = 1 the best case is -0.25T = ~-10 ms, under the 15% bar, and it needs a new conv3d input
path plus a separate stats op. Verdict: rejected, no task. Reopen only if a future conv3d reads each
input stick once (k ~ 1) and gets the RMS stats from its producer.
