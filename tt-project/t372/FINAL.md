# LTX-2.5 conv VAE decode track: closed (#384, 2026-10-10 21:40 PDT)

Branch: origin/ttp/t48-ltx25-integrated (head 1c5a2127400). Real LTX-2.5 conv VAE, 1088x1920, 145 frames, 4x8.
All timings ran on blx01 at the 900 MHz clamp: **relative only, not headline numbers** (#230).

Result: warm VAE decode row 0.55 s -> 0.46 s, Total 7.28 -> 7.20 s, every step bit-identical (same mp4 md5).
The levers left in PLAN.md each save under 5% of a ~0.46 s row (under 1% of e2e). No new conv VAE optimization
tasks unless the user asks.

## 1. What landed on ttp/t48-ltx25-integrated
| Commit | Task | Change | Quality | Gain (clamp, relative) |
|---|---|---|---|---|
| 8bf9dfab414, 24043bae1ba, 20b40f459a9 | #362/#365 | conv_out writes the 4x4 unpatchify layout; rgb_to_yuv reads it (Reshape+Permute gone), on by default | md5-identical, 5 seeds | decode 0.621 -> 0.516 s (job 466, fastest rep) |
| d2c3d298f96 | #365/#366 | fused YUV output path by default | md5-identical | VAE row 0.55 -> 0.51 s (jobs 504/510) |
| e823d13b945, fe19a6634ee, 5cf825b01ea, 7f7497e0de2 | #373 | yuv frame assembly deferred to the export worker, LTX_AUDIO_OVERLAP on by default | md5-identical | VAE row 0.50 -> 0.46 s, Total 7.23 -> 7.20 s (jobs 538/581) |
| 1c5a2127400 | #380 | conv3d TT_FATAL refuses unaligned T*H*W>64 blockings that overrun the vol2col CB ring (hang guard) | no output change | none (safety) |
| 4d68c9f6903, aa2846bd191 | #376 | sweep tooling: exact-shard entries, vol2col_ring_safe pre-check, 90 s combo watchdog; _BLOCKINGS unchanged | n/a | none |

## 2. Standard e2e timing tables (verbatim, warm gen#1, unmodified standard test)
blx01, 900 MHz clamp: relative only.

#366 (commit d2c3d298f96; y0 = LTX_FUSE_YUV_OUTPUT=0, y1 = default fused):
```
=== y0_job504 (commit d2c3d298f96, blx01, 900 MHz clamp)
┌──────────────────────────────────────────────────────────────────────────┐
│                       LTX DISTILLED — PERFORMANCE                        │
│ Resolution   1088x1920 · 145 frames                                      │
│ Mesh         (4, 8) · sp=8 tp=4 · Ring                                   │
│ Output       /var/tmp/fasth3/t366/out_y0/ltx_av_fast_1920x1088_1.mp4     │
│ Prompt       A confident rapper in a black leather jacket and gold cha...│
├─────────────────────────────────────────────────────────────────┬────────┤
│ Stage                                                           │   Time │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Encoder                                                         │ 0.26 s │
│ Stage 1 denoise                                                 │ 2.79 s │
│ Latent upsample                                                 │ 0.18 s │
│ Stage 2 denoise                                                 │ 3.03 s │
│ VAE decode                                                      │ 0.55 s │
│ Audio decode                                                    │ 0.47 s │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Total                                                           │ 7.28 s │
└─────────────────────────────────────────────────────────────────┴────────┘
=== y1_job510 (commit d2c3d298f96, blx01, 900 MHz clamp)
┌──────────────────────────────────────────────────────────────────────────┐
│                       LTX DISTILLED — PERFORMANCE                        │
│ Resolution   1088x1920 · 145 frames                                      │
│ Mesh         (4, 8) · sp=8 tp=4 · Ring                                   │
│ Output       /var/tmp/fasth3/t366/out_y1/ltx_av_fast_1920x1088_1.mp4     │
│ Prompt       A confident rapper in a black leather jacket and gold cha...│
├─────────────────────────────────────────────────────────────────┬────────┤
│ Stage                                                           │   Time │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Encoder                                                         │ 0.26 s │
│ Stage 1 denoise                                                 │ 2.79 s │
│ Latent upsample                                                 │ 0.18 s │
│ Stage 2 denoise                                                 │ 3.04 s │
│ VAE decode                                                      │ 0.51 s │
│ Audio decode                                                    │ 0.48 s │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Total                                                           │ 7.26 s │
└─────────────────────────────────────────────────────────────────┴────────┘
```

#373 before (job 538, arm w, e823d13b945, timing only):
```
┌──────────────────────────────────────────────────────────────────────────┐
│                       LTX DISTILLED — PERFORMANCE                        │
│ Resolution   1088x1920 · 145 frames                                      │
│ Mesh         (4, 8) · sp=8 tp=4 · Ring                                   │
│ Output       /var/tmp/fasth3/t373/out_w/ltx_av_fast_1920x1088_1.mp4      │
│ Prompt       A confident rapper in a black leather jacket and gold cha...│
├─────────────────────────────────────────────────────────────────┬────────┤
│ Stage                                                           │   Time │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Encoder                                                         │ 0.26 s │
│ Stage 1 denoise                                                 │ 2.79 s │
│ Latent upsample                                                 │ 0.18 s │
│ Stage 2 denoise                                                 │ 3.03 s │
│ VAE decode                                                      │ 0.50 s │
│ Audio decode                                                    │ 0.47 s │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Total                                                           │ 7.23 s │
└─────────────────────────────────────────────────────────────────┴────────┘
```

#373 after (job 581, arm dw, bf45db27371 = landed as 7f7497e0de2):
```
┌──────────────────────────────────────────────────────────────────────────┐
│                       LTX DISTILLED — PERFORMANCE                        │
│ Resolution   1088x1920 · 145 frames                                      │
│ Mesh         (4, 8) · sp=8 tp=4 · Ring                                   │
│ Output       /var/tmp/fasth3/t373/out_dw/ltx_av_fast_1920x1088_1.mp4     │
│ Prompt       A confident rapper in a black leather jacket and gold cha...│
├─────────────────────────────────────────────────────────────────┬────────┤
│ Stage                                                           │   Time │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Encoder                                                         │ 0.26 s │
│ Stage 1 denoise                                                 │ 2.79 s │
│ Latent upsample                                                 │ 0.18 s │
│ Stage 2 denoise                                                 │ 3.03 s │
│ VAE decode                                                      │ 0.46 s │
│ Audio decode                                                    │ 0.48 s │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Total                                                           │ 7.20 s │
└─────────────────────────────────────────────────────────────────┴────────┘
```

## 3. Bit-identity evidence
- #366: all four mp4s (y0/y1, gen 0/1) md5 1340be4d394e1a37575d6cc275a4a113; t=3 s stills byte-identical.
- #373: arms m, w, dm, dw, all gens: same md5 1340be4d394e1a37575d6cc275a4a113.
- #362/#365: fused vs unfused unpatchify decode md5-identical on seeds 0-4 (PCC 1.0, PSNR inf), job 466.
- #380: guard only refuses blockings that hung; good blockings PCC 99.9995% vs torch (job 609).

## 4. Rejected
- #335 math fidelity: default is already HiFi2 (bf16 weights); HiFi2 no-op, LoFi -5.4 ms (0.9%, near noise)
  with marginal quality (luma PSNR 43.8-44.9 dB). Jobs 374/377.
- #374/#377 conv3d vol2col input reuse (row ring): bit-identical version 0.911x (slower, job 537); buggy version
  at best 1.042x (job 545), short of the 15% bar. Reference branch 2044b745d5f only.
- #378 norm+SiLU fold into conv3d: modelled 25-42 ms slower (stats op stays, scale+SiLU repeats per gather).
  Reopen only if conv3d reads each input stick once.
- #376 blocking sweep: conv_out (6,2,16)->(5,2,16) -6.1% and res128 (6,4,8)->(5,4,8) -4.7% per conv, bit-identical,
  but full-decoder A/B new/old 1.0069 (job 605): lost in noise, _BLOCKINGS unchanged. The sweep hung blx01 8 times
  (jobs 529-588) on (5,2,8) n=80, which led to the #380 guard.

## Video
- mp4: tt-project/t366/results/y1_job510.mp4 (fused default, md5 1340be4d394e1a37575d6cc275a4a113, same bytes as the
  #373 outputs).
- Still (t=3 s): tt-project/t366/results/y1_job510_t3s.png
