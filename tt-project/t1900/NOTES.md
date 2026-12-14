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

## State 08:45 PST 12-14 (after compaction 4)
Settled since 08:35:
- Tree on the box: `tree-721c4cfd08d2` over `build-a29b7b89691c` (3 commits before served 33060df8d39f; they touch only
  the Flash pipeline, 7 scheduler lines of Flash's low-res endpoint and tests: served code for ErosMax one pass and LightX2V).
- Voices: vr9's original files are gone (serving's runs/33347/vr/in holds only prompt.txt). Rebuilt from task 1898's 16 kHz
  copies `/home/smarton/fasth3/data/t1898/rows/snd/ref-{male3,female0}.npy` as 16 kHz mono wav (the originals were 32 kHz
  stereo): caveat in the rows and in context_gaps. Other speaker for scoring: the other vr9 voice.
- Scenes: (a) no person = serving's ex1 first.jpg/last.jpg + its fixture prompt (by `ltx_cases.prompt_for`, python -I);
  (b) man = box `$T/t1756/in-man/{first,last}.jpg,prompt.txt`; woman = box `$T/t1756/in-woman/...` (all three exist).
- Pipelines (as tt-project/t1886/orig/drive1749.py and drive1856.py, which made the earlier voice rows):
  ErosMax `pm.MiniMaxH3Pipeline.create_pipeline(weights_dir("transformer_ref","text_encoder","vae","audio_vae"),
  task="ref2va", vae_output_type="yuv420", warmup=False)` with the v1t load keys; LightX2V `pt.MiniMaxH3TurboPipeline`
  same parts, `lora_path=$T/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors`,
  `lora_strength=1.0, dit_fsdp=False`, keys `MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0`, 4 forwards.
- Job shape: one job tag `e1` (570): ErosMax process (4 clips: ex1+male3, ex1 plain, man+male3, man plain; seed 42,
  8 forwards), then a LightX2V process if time is left (ex1+female0, woman+female0; seed 42); else a job `l1` for it.
  The driver keeps each mp4 under out/<model>/clips and skips a clip whose mp4 exists.
- Order o937 (task 1895's) changes nothing here (acked).
Not done yet: data folder + ledger, voices, kit, drive1900.py, box/r1900.sh, plans, stage script, plan note, the send.
Next: write the driver from tt-project/t1893/drive1893.py (run loop lines 150-311, without marks, quiet calls and
timing rows), r1900.sh from t1893/box/r1893.sh, stage as tt-project/t1896/stage1896.sh, then
`ttp detach --step none t1900-e1 --idle-ok "waits on the yyz2-d30u08 broker" -- <send.sh> run yyz2-d30u08 1900 e1 570 ...`.

## State 08:47 PST 12-14 (after compaction 5)

Settled since the last block (nothing written or sent yet beyond this file):
- LightX2V reference route confirmed in tt-project/t1886/orig/drive1749.py: `pt.MiniMaxH3TurboPipeline.create_pipeline(...,
  weights_dir=weights_dir("transformer_ref","text_encoder","vae","audio_vae"), task="ref2va", vae_output_type="yuv420",
  warmup=False, lora_path=$T/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors,
  lora_strength=1.0, dit_fsdp=False)`, keys `MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0`, `num_inference_steps=5`.
- ErosMax parts confirmed in tt-project/t1886/orig/drive1856.py:640-643 (`pm.MiniMaxH3Pipeline.create_pipeline`, same
  parts, no adapter), `num_inference_steps=9`. Audio trace: copy drive1856's two lines
  (`pipeline._warming_audio_trace, pipeline.trace_audio = pipeline.trace_audio, False`) for both models.
- Cache leaves for both routes exist on the box ($T/cache/dit/minimax-h3/): keep `cache._publish_cache = _no_leaf`.
- Box tree tree-721c4cfd08d2 has every name the driver uses (events.DenoiseStep, last_seq_len, bucket_ladder,
  export_video_audio_yuv, decode_reference_audio, MiniMaxH3Reference, policy PROMPT_KEYFRAMES).
- job.sh codes: 0 done, 7 stopped on time (send again with a new tag), 75 nothing opened; 7 and 75 end 0 for the broker.
- Man and woman inputs are read in place on the box: $T/t1756/in-man and $T/t1756/in-woman (first.jpg, last.jpg, prompt.txt).

Design (decided):
- drive1900.py: env T1900_ROOT, T1900_MODEL, T1900_ADAPTER, T1900_PLAN, T1900_DEADLINE, T1900_FORWARDS, T1900_SHA,
  T1900_JOB; each clip exported right after its render to ROOT/clips/<tag>.mp4, an existing mp4 is skipped (resume);
  markers done / stopped / failed; rows to results.jsonl.
- box/r1900.sh <models in order>: one process per model, out dir $K/out/<model>, a model whose `done` exists is skipped;
  under 200 s left before a load: exit 7.
- Clip order ErosMax: ex1+male3, man+male3, ex1 plain, man plain. LightX2V: ex1+female0, woman+female0.

Next step: write drive1900.py, box/r1900.sh, plan-eros.json, plan-lx.json, stage1900.sh, rows1900.py; data folder and
ledger entries; `TIME eros voice scene:` note; stage; send tag e1 (budget 570) with `r1900.sh erosmax lightx2v`.
