# Task 1899: Console's LightX2V path (tt-metal main, adapter v1.2) beside ours, per stage

Answer due in the chat by 12:00 PST 12-14 (user message id 5928). Obligation o936. no_push.

## State 08:33 PST 12-14 (run 7414, 3rd compaction)
- FIRST note sent 08:28 PST. Nothing staged or sent to a device yet.
- Console's deployment (tt-inference-server main f5abc7c1070d, copy in tt-project/state/runs/4795/tis/):
  runner tt-minimax-h3-fl2va-lightx2v, 4x8 Galaxy, adapter v1.2, MINIMAX_H3_VAE_OUTPUT=yuv420,
  MINIMAX_H3_TOPOLOGY=linear, no trace/bucket env, no step count (4 forwards), task t2va, dit_fsdp False on BH,
  warmup at creation, export libx264 crf 23 ultrafast (12-05 copy).
- Record of main per stage (task 1205 job 370, blx04, main ef845e9eb28a, adapter v1.3, load 35, not clean):
  clip 2 (start picture, seed 44) call 27.44 s = encoder 13.19, vae_encode 0.08, denoising 9.19 (4 eager forwards),
  vae decode 4.48, audio 0.44; export 0.54. Cold clip 1: 339.9 s.
- Ours as served: device 11.2-11.6 s, server 13.2-14.2 s (f202, 12 Dec); Console 15-17 s created-to-completed.

## Plan (box yyz2-d30u08, broker kit templates/broker-box, BROKER_BOX_QUIET=1, -t at most 600)
- Arm S: tree of ltx-rt tip c1386094baad over build-a29b7b89691c, kit from tt-project/t1893 (drive1893.py, box/r1893.sh)
  with a start-picture kind; served LightX2V env; seeds 44, 42; fresh + 2nd + 3rd clip.
- Arm M: main ef845e9eb28a build from tt-project/worktrees/t1205-main staged as build-main-ef845e9eb28a + tree;
  adapter v1.2 (sha256 c3d4a2cf...) from /home/smarton/models/lightx2v-h3-turbo; driver from t1205/drive_main1205.py;
  env MINIMAX_H3_VAE_OUTPUT=yuv420 MINIMAX_H3_TOPOLOGY=linear MINIMAX_H3_VIDEO_SHIFT=6 MINIMAX_H3_AUDIO_SHIFT=3.
  Job M1 compiles kernels (cold clip was 340 s), job M2 gives fresh + warm rows.
- Records subagents: optimization list (git log merge-base..ltx-rt) and quality rows.
- Table: /home/smarton/fasth3/private/best-timings/CONSOLE-PATH.md. Notes: ROWS console path / TIME console path.

## Next step
Stage copies (detached), write drivers in tt-project/t1899/, send arm S, then arm M.
