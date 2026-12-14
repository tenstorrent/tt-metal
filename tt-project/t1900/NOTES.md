# Task 1900: ErosMax voice on the no-person scene, scene or model

no_push: test clips, scores and table rows only.

## State 08:35 PST 12-14 (run 7416)

Done: read-in. Nothing staged, sent or noted yet.

Served ErosMax reference recipe (from serving's ltx_server/h3.py, read only, and vr9's PERF lines):
- file v1t.safetensors (40,222,982,712 bytes, sha256 204b9a5de028...), task ref2va, refs = first picture, last picture, voice
- load keys: H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=<v1t> H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32
  MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi
  MINIMAX_H3_SDPA_MM_FIDELITY=lofi MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
- per request: MINIMAX_H3_PROMPT_KEYFRAMES=1, one pass (MINIMAX_H3_LOWRES_STEPS=0), the tree's Euler step,
  8 dense forwards (num_inference_steps=9), prompt as written
- not in the tree's job (serving's host steps): frame-0 lock, -15 dB audio lift, export sharpen, ToneHold
- serving's plain twin in vr9 ran task t2va; ours is the same ref2va job without the voice

vr9 rows to set beside (no-person scene ex1): ErosMax male3 seed 42 = -0.084; LightX2V female0 seed 42 = 0.511 / 0.519.

Plan: one broker job on yyz2-d30u08 (two if it does not fit 570 s), tree over build-a29b7b89691c.
- ErosMax process, seed 42: ex1 + male3, ex1 plain, man's pictures + male3, man's pictures plain
- LightX2V process (h3-fast-r2v, 4 forwards), seed 42: ex1 + female0, woman's pictures + female0

Frames: tt-project/t1893/drive1893.py (driver), tt-project/t1893/box/r1893.sh and tt-project/t1896/arm1896.sh (box script),
tt-project/t1898/prep1898.py + tt-project/t1886/rows1886.py (scoring).

Next step: find male3.wav / female0.wav, write drive1900.py, box/r1900.sh and plans, stage, lint, send.
