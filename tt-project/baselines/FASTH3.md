# FastH3 baseline (from #330/#394, 2026-10-10)

- Task fl2va, Turbo 4-step lightx2v adapter (minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16), 768p
  (1344x768), 5 s (and 10 s), 4x8, video shift 6 / audio shift 3.
- Prompt: CALIBRATED_FOX_PROMPT (the test's default). Seed 0.
- Keyframe: /var/tmp/fasth3/baseline/kf_fox_f0.png on blx03 and blx01
  (local: tt-project/baselines/keyframes/kf_fox_f0.png, md5 6c1be34bbf9d3e4cc1932b2cbca88357) =
  frame 0 of the seed-0 t2va fox clip (#330 blx01 job 642).
- Script: tt-project/t286/run286.sh (T286_KEYFRAME overrides the keyframe).
- Do not use /var/tmp/fasth3/t209/kf_first.png (lake house) with the fox prompt: mismatched inputs
  gave the #314 white swirls.
- Reference output: tt-project/t330/mp4/fl2va_turbo_1344x768_5s_4fwd.mp4 (job 643, 900 MHz clamp),
  stills tt-project/t330/stills/still_fl2va_*.jpg.
