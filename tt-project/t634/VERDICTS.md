# t634 device verdicts (blx04 broker, tree bb583aa305f on origin/ltx-rt 4feeec47b62), 2026-11-12 PST

On vs off: separate processes, same seed (10) and prompt; test_pipeline_distilled[blackhole-bh_4x8sp1tp0_ring-True].
The off arm sets all six flags =0 together, so the verdict is joint. The off arm compiled conv3d, permute/reshape
and yuv kernels the on arm never ran, so the two arms ran different device programs.

| cell | change | gate (head) | default | verdict | jobs |
|---|---|---|---|---|---|
| unpatch-fuse | 20b40f459a9 | vae_ltx.py:869 LTX_VAE_FUSE_UNPATCH | on | mp4 bit-identical on/off (2.3 and 2.5) | 362/370, 374/378 |
| yuv-fused-out | d2c3d298f96 | vae_ltx.py:867 LTX_FUSE_YUV_OUTPUT | on | bit-identical | same |
| yuv-export-worker | 7f7497e0de2 | pipeline_ltx_distilled.py:2706 LTX_AUDIO_OVERLAP | on | bit-identical | same |
| tout-block2 | dad2d7a90cc | utils/conv3d.py:840 LTX_VAE_T2_BLOCKINGS | on | bit-identical | same |
| (fold d2s, fused residual) | ltx-rt-next-496 | vae_ltx.py:662, :520 | on | bit-identical | same |
| yuv-export | 84538e83ee6 | pipeline_ltx_distilled.py:2690 LTX_YUV_EXPORT | on (already on ltx-rt, c13ec5ab231) | e2e pass 2.3/2.5 | 362, 374 |
| vae25-split-load | 63e54d98036 | vae_ltx.py:1987 (already on ltx-rt as a0d3b11a672) | n/a | e25 loads bare-key split VAE, e2e pass | 374, 378 |
| vol2col-guard | 1c5a2127400 | conv3d_device_operation.cpp:244 TT_FATAL | always | unit tests 9 passed | 323 |
| wide-rows | 73feec17564 | not landed: ltx-rt's rgb_to_yuv lacks wide_rows (yuv_d2h.py conflict) | n/a | recheck after sulphur's main merge | - |

e2e (standard, defaults on), PASS, no errors:
- LTX-2.3 job 362: /home/smarton/fasth3/data/t634/out_e23on/ltx_av_fast_1920x1088_0.mp4, still ..._0_t3s.png
- LTX-2.5 job 374: /home/smarton/fasth3/data/t634/out_e25on/ltx_av_fast_1920x1088_0.mp4, still ..._0_t3s.png
