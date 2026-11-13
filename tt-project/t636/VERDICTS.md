# t636 verdicts: H3 Turbo extras on ltx-rt (code head 963d3377f9a, on origin/ltx-rt 3528cdce107)

| extra | verdict | gate / where | device |
|---|---|---|---|
| c9acec52 (trace release keeps audio on denoise re-capture, 9acec520340) | ported as 963d3377f9a, default on | MINIMAX_H3_RECAPTURE_KEEPS_AUDIO (=0 restores full release), pipeline_minimax_h3.py:280, :3164 | blx04 broker: on job 514, off job 537, both exit 0; H3 Turbo fl2va 5 s mp4 bit-identical on vs off (md5 1a2d1a3fbea8389cce37bb9e5ac9f9b1) |
| adaln-table (0af14e5c197..d4494e2c1a1) | not portable | upstream #58676 one-hot matmul gathers replace the embedding gathers the table was built on; #59645 resident-buffer hazard; needs redesign plus device measurement (#335 pause) | none |
| warm-scope (22fcacb6b19, 407a4e0c798, ba23bc2e275) | not ported | merged BH 4x8 preset uses dynamic_length (pipeline_minimax_h3.py:428); opt-in benchmark aid, no default to turn on | none |
| hyperflow-warm (931b486dce7) | not needed | merged run_warm_generation has no 3-step warm pass (common_av.py:505) | none |
| e2e-h3-turbo | pass | test_turbo_end_to_end (4x8, 5s) with final defaults | job 514: 1 passed; video /home/smarton/fasth3/data/t636/out_on/home/h3_turbo_artifacts/fl2va_turbo_1344x768_5s_4fwd.mp4, still ..._t3s.png (fox in snow at sunset, looks right) |

The on/off e2e is bit-identical because a single e2e run does not take the cold re-capture path the fix changes;
the fix's behaviour is covered by the device-free test test_trace_release_minimax_h3.py (ttp checks 4/4, run 2464).
No timings recorded (user #335).
