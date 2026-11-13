# t645 verdicts (fix 7e3e32abbc7 on origin/ltx-rt 151ed6936f7), blx04 broker, mesh ids from test_pipeline_ltx_distilled.py

| cell | job | result |
|---|---|---|
| conv3d-residual-fallback | 619 | pass: 6/6 test_conv3d_residual.py cases incl. cs04_res (T10 H4 W8, Cin 64, Cout 128 halo) fallback, bit-exact |
| ltx25-2x4-on | 622 | finishes (crash gone). gen 0 good, md5 dff8e327128626aa03efc41b369913e1. gen 1 (pure trace replay, same seed) is noise, md5 c5ba75782782ddc928c4d9e0645bf223 |
| ltx25-2x4-fuseres-off | 625 | gen 0 bit-identical to on (dff8e327...). gen 1 also noise (22e64fb60edb4e21c190cd07a2db3c8a); on vs off gen 1 PCC 0.744, PSNR 8.35 dB: both broken, not comparable |
| ltx23-2x4-on | 628 | finishes. gen 0 good (d7808a870e8286e6cec4a559ec1f177a); gen 1 replay noise (a9ae38538b19fbc1ae009562f05f51fd) |
| ltx25-4x8-on | 631 | pass: both gens md5 1c7e95537ee780b4cbe955b9a2f711ba = #641 r5 |

2x4 = bh_4x8sub2x4sp1tp0 (a 2x4 submesh of the blx04 galaxy), traced=True. The replay-pass noise appears with the fused
residual on and off and in LTX 2.3, so it is not caused by the conv3d fix. Not yet known: whether 3528cdce107 has it, and
whether it is submesh-only (cs04 is a real 2x4 LoudBox). Stills: /home/smarton/fasth3/data/t645/out_<cell>/ltx_av_fast_1920x1088_{0,1}_t3s.png.
