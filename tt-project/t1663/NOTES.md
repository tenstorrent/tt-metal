# t1663: per-forward device compare of arm lxr-fl against the CPU reference of the authors' code

State log (times EST, 2026-12-09). Run 6336 started 11:18.

## Facts (read 11:20-11:30)
- Reference (task 1542, CPU fp32, seed 44, 243 frames, 1344x768): /home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/
  forward00..03.pt (x, xa, timestep, v, va), text-state.pt (prompt_embeds, text_token_tags), final-latent-video.pt.
  Saved time = 1 - sigma; clean = x + sigma v. x is 74592 x 96: 2016 picture rows first, then 72 x 1008.
- Device twin (task 1524, blx04 job 194, tree bb3645e89ac9): /home/smarton/fasth3/data/t1524/lxr-fl/arm.json
  video_sha 756ec1996d7212f7, audio_sha f5a87675ae07fbcc, condition_sha 87c0e8f4c39335bb, rows_sha 72624fb479a3bf12,
  frames.yuv crc32 922194386.
- Tip origin/ltx-rt c1c2bd5c8ad3, build key a29b7b89691c (31 commits after bb3645e89ac9; pipeline_minimax_h3.py and
  utils/cache.py changed).
- Lane: yyz2-d30u08, /mnt/raid/smarton/fasth3-d30u08, lock `yyz2-d30u08`, READY. Has build-a29b7b89691c,
  DONE-check-a29b7b89691c, tree-a29b7b89691c (not the tip tree), base parts, no transformer_ref, no ref2v adapter,
  no transformer_ref cache leaf. Cache sub-leaves there: text_encoder TP4_0_SP8_1_mesh4x8_bf16_FSDP, vision_tower
  ..._cf6a64fa08ceb, vae_encoder ..._c34c39a1570f6, vae_decoder ..._c8fc6af4adeba, audio_decoder TP1_0_mesh4x8_fp32.
- Sources on blx04: /home/smarton/models/minimax-h3/transformer_ref (62 G),
  /home/smarton/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors (1.3 G),
  /home/smarton/fasth3/data/t1524/dit_cache/minimax-h3/transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0 (63 G, copy -L),
  ex4 pictures and prompt: /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/.
- Hook points (driver only): wrap pipeline.encode_prompt (encoder output); wrap pipeline._before_step (x before each
  forward from pipeline._tt_video.value, target rows only); patch transformer.forward on the instance (v before the
  in-place multiply); on_event(DenoiseStep) (x after each step); decode hook (final rows). Our Euler:
  x += step_coefficient * v on device in bf16, so our v likely has the opposite sign of the reference's.
- Bases: tt-project/t1524/drive_t1524.py (driver), t1588/job1588.sh (lane body, stop path), t1588/stage1588.sh
  (tree staging), t1542/cmp1542.py (compare).

## Done
- nothing staged, no job run yet (11:31).

## Next step
1. Stage on the lane (detached): tip tree (t1588/stage1588.sh tree c1c2bd5c8ad3 a29b7b89691c), transformer_ref,
   adapter, cache leaf, ex4 inputs; ledger entry `ttp machines change add yyz2-d30u08`.
2. Write drive1663.py, job1663.sh, cmp1663.py; job under `ttp lock yyz2-d30u08` via ttp detach.
3. Compare, `ttp note "FIRST: ..."`, stage check, hand on.
