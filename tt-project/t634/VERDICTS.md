# t634/#641 device verdicts (blx04 broker), tree eeb47d52b6f on origin/ltx-rt 3528cdce107 (sulphur's main merge), 2026-11-13 PST

On vs off: separate processes, same seed and prompt; test_pipeline_distilled[blackhole-bh_4x8sp1tp0_ring-True].
The off arm sets all six flags =0 together, so the verdict is joint. Pass rule: mp4 bit-identical on vs off,
or PCC>=0.999 and PSNR>=40 dB. All flags passed bit-identical, so all six stay on by default (=0 turns each off).
Round r4 unit and r5 e2e; the unit verdict (r4, 4069f69e61f) carries to eeb47d52b6f, a test-only change.

| cell | change (on ltx-rt) | gate (head) | default | verdict | jobs |
|---|---|---|---|---|---|
| unpatch-fuse | 0a1da6eef15 + 02080126cb7 | vae_ltx.py:869 LTX_VAE_FUSE_UNPATCH | on | mp4 bit-identical on/off (2.3 and 2.5) | 511/517, 533/534 |
| yuv-fused-out | 02080126cb7 | vae_ltx.py:867 LTX_FUSE_YUV_OUTPUT | on | bit-identical | same |
| yuv-export-worker | 02080126cb7 | pipeline_ltx_distilled.py:2721 LTX_AUDIO_OVERLAP | on | bit-identical | same |
| tout-block2 | 02080126cb7 | utils/conv3d.py:953 LTX_VAE_T2_BLOCKINGS | on | bit-identical | same |
| fold d2s | 8cf3feb77bd, 9d4e859e276 | vae_ltx.py:662 LTX_VAE_FOLD_D2S | on | bit-identical; d2s device test passed | same; unit 464 |
| fused residual | 0043a2f31c9, bd0a3470671 | vae_ltx.py:520 LTX_VAE_FUSE_RESIDUAL | on | bit-identical; residual device test passed | same; unit 464 |
| yuv-export | already on ltx-rt (c13ec5ab231) | pipeline_ltx_distilled.py:2705 LTX_YUV_EXPORT | on | e2e pass 2.3/2.5 | 511, 533 |
| vae25-split-load | already on ltx-rt (a0d3b11a672) | vae_ltx.py | n/a | e25 loads bare-key split VAE, e2e pass | 533, 534 |
| vol2col-guard | 62e532055df | conv3d_device_operation.cpp TT_FATAL | always | unit tests passed | 464 |
| wide-rows | not ported: ltx-rt's merged rgb_to_yuv has its own wide_rows | - | n/a | nothing to add | - |
| e2e-ltx23 | standard e2e, defaults on | - | - | 1 passed, rc 0 | 511 |
| e2e-ltx25 | standard e2e, defaults on | - | - | 1 passed, rc 0 | 533 |

md5 on = off: LTX-2.3 802723f21015a65107140e467fa8c27a, LTX-2.5 1c7e95537ee780b4cbe955b9a2f711ba (compare634.txt).
Test fixes in the landing: e0d85095213, 4069f69e61f (host-test stubs, importlib imports), eeb47d52b6f
(merge bug: check_output_with_vbench missing seed at test_pipeline_ltx_distilled.py:495; jobs 485/491/494 failed on it in r4).
Earlier failures, not caused by these changes: r4 e2e 467 preempted; r5 e25on 520 expired when blx04 rebooted at 05:40 PST
(broker power-cycle fallback); e25on rerun 533 and e25off 534 passed.

Outputs:
- LTX-2.3 job 511: /home/smarton/fasth3/data/t634/out_e23on/ltx_av_fast_1920x1088_0.mp4, still ..._0_t3s.png
- LTX-2.5 job 533: /home/smarton/fasth3/data/t634/out_e25on/ltx_av_fast_1920x1088_0.mp4, still ..._0_t3s.png
