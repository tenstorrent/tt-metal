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

## State 08:45 PST (after the 5th compaction)
- Order o937 (message 5947) acked 08:36 PST: my timing rows on yyz2-d30u08 carry the 1-minute host load and are marked
  clean: no when it is up; I start no CPU render there; my device jobs stay behind task 1891's and the order's jobs.
- Decisions: both arms run adapter v1.3 (no v1.2 transformer leaf exists anywhere; the adapter is folded into the
  weights before the run, same shapes and same 4 forwards, so it cannot move seconds). No JIT cache copy for main
  (blx04's t1205/jit-main is gone): main compiles its kernels on the box into cache/jit-main, so job M1 may be mostly
  compile and M2 gives the rows.
- Staged on yyz2-d30u08 (ledger entry 10487, expires 12-15): tree-c1386094baad (done), main-ef845e9eb28a + cache/dit-main
  (detached copy `t1899-stage-main`, rc file tt-project/state/runs/7414/t1899-stage-main.rc), t1899/ kit (`stage1899.sh kit`).
- Files: drive1899s.py (arm S, kind `i` = start picture only, test_t1899), drive1899m.py (arm M, Console's create/call
  pattern on main, test_t1899m), box/r1899.sh `<job> <s|m> <plan>`, plan-s1.json, plan-m1.json, rows1899.py.
- Send: `ttp detach --step none t1899-<tag> --idle-ok "waits on the yyz2-d30u08 broker" -- env BROKER_BOX_QUIET=1
  tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08 1899 <tag> 570 "<what>" -- bash
  /mnt/raid/smarton/fasth3-d30u08/t1899/r1899.sh <job> <s|m> <plan>` after device-lint.sh.
- Next: kit staging, lint, send s1; when the main copy is in, m1 then m2; two record subagents (optimization list;
  quality rows and serving seconds); CONSOLE-PATH.md; notes ROWS/TIME; result.json.
