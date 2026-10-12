# t435 gen #2 (warm trace replay) PERFORMANCE tables, verbatim. main 3ba039aee20, blx01, 900 MHz AICLK clamp.

## bf16_job894
┌──────────────────────────────────────────────────────────────────────────┐
│                       LTX DISTILLED — PERFORMANCE                        │
│ Resolution   1088x1920 · 145 frames                                      │
│ Mesh         (4, 8) · sp=8 tp=4 · Ring                                   │
│ Output       ltx_av_fast_1920x1088_2.mp4                                 │
│ Prompt       A red paper boat drifts across a still pond at dusk, ripp...│
├─────────────────────────────────────────────────────────────────┬────────┤
│ Stage                                                           │   Time │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Encoder                                                         │ 0.52 s │
│ Stage 1 denoise                                                 │ 2.92 s │
│ Latent upsample                                                 │ 0.14 s │
│ Stage 2 denoise                                                 │ 3.34 s │
│ VAE decode                                                      │ 0.97 s │
│ Audio decode                                                    │ 0.47 s │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Total                                                           │ 8.37 s │
└─────────────────────────────────────────────────────────────────┴────────┘

## bf8w_job900
┌──────────────────────────────────────────────────────────────────────────┐
│                       LTX DISTILLED — PERFORMANCE                        │
│ Resolution   1088x1920 · 145 frames                                      │
│ Mesh         (4, 8) · sp=8 tp=4 · Ring                                   │
│ Output       ltx_av_fast_1920x1088_2.mp4                                 │
│ Prompt       A red paper boat drifts across a still pond at dusk, ripp...│
├─────────────────────────────────────────────────────────────────┬────────┤
│ Stage                                                           │   Time │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Encoder                                                         │ 0.24 s │
│ Stage 1 denoise                                                 │ 2.87 s │
│ Latent upsample                                                 │ 0.14 s │
│ Stage 2 denoise                                                 │ 3.37 s │
│ VAE decode                                                      │ 1.01 s │
│ Audio decode                                                    │ 0.48 s │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Total                                                           │ 8.12 s │
└─────────────────────────────────────────────────────────────────┴────────┘

## bf8nf_job901
┌──────────────────────────────────────────────────────────────────────────┐
│                       LTX DISTILLED — PERFORMANCE                        │
│ Resolution   1088x1920 · 145 frames                                      │
│ Mesh         (4, 8) · sp=8 tp=4 · Ring                                   │
│ Output       ltx_av_fast_1920x1088_2.mp4                                 │
│ Prompt       A red paper boat drifts across a still pond at dusk, ripp...│
├─────────────────────────────────────────────────────────────────┬────────┤
│ Stage                                                           │   Time │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Encoder                                                         │ 0.30 s │
│ Stage 1 denoise                                                 │ 2.67 s │
│ Latent upsample                                                 │ 0.14 s │
│ Stage 2 denoise                                                 │ 3.05 s │
│ VAE decode                                                      │ 0.96 s │
│ Audio decode                                                    │ 0.48 s │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Total                                                           │ 7.60 s │
└─────────────────────────────────────────────────────────────────┴────────┘

## bf16nf_job904
┌──────────────────────────────────────────────────────────────────────────┐
│                       LTX DISTILLED — PERFORMANCE                        │
│ Resolution   1088x1920 · 145 frames                                      │
│ Mesh         (4, 8) · sp=8 tp=4 · Ring                                   │
│ Output       ltx_av_fast_1920x1088_2.mp4                                 │
│ Prompt       A red paper boat drifts across a still pond at dusk, ripp...│
├─────────────────────────────────────────────────────────────────┬────────┤
│ Stage                                                           │   Time │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Encoder                                                         │ 0.24 s │
│ Stage 1 denoise                                                 │ 2.97 s │
│ Latent upsample                                                 │ 0.14 s │
│ Stage 2 denoise                                                 │ 3.43 s │
│ VAE decode                                                      │ 0.95 s │
│ Audio decode                                                    │ 0.46 s │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Total                                                           │ 8.19 s │
└─────────────────────────────────────────────────────────────────┴────────┘
