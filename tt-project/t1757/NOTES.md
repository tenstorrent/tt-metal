# Task 1757 notes (LightX2V adapter v1.2 against v1.3, same noise; the yuv420 read)

State 04:32 PST 12-13 (run 6934):
- Rule: t1757/RULE.txt, commit ab2e166aa7fe (never rewritten; dated lines only).
- Card read done: the card (huggingface.co/lightx2v/Minimax-h3-Turbo) gives no steps, sigmas, shift, strength or
  brightness note for v1.2 or v1.3 and no changelog; v1.2 4-step uploaded Sep 4, v1.3 Oct 20. No card difference
  gives an arm: both arms run the same settings (strength 1.0, shift 6.0, 4 forwards, sigmas 1, 0.947, 0.857, 0.667, 0).
- yuv420 code read done: MINIMAX_H3_VAE_OUTPUT and TT_VIDEO_EXPORT_PRESET are tt-inference-server keys, not tt-metal's.
  The tt-metal pipeline's default is already vae_output_type="yuv420" on main and ltx-rt (device rgb_to_yuv, BT.601
  limited range); our rows (drive1712.py:952) already run it and keep the raw yuv420p frames. Nothing to port.
  Still to send as `ROWS yuv420-code:`.
- Adapter in our tree: path from the environment (T1205_LIGHTX2V in drive1712.py; MINIMAX_H3_LORA_PATH), so the v1.2
  arm needs no tree change. As-served row (task 1712, tree 2714361fe8e8): v1.3 (job1712.sh line 267).
  Main row (ef845e9eb28a): STILL TO READ from task 1740's job scripts or logs.
- Box: yyz2-c21u08, lane /mnt/raid/smarton/fasth3-c21u08. v1.3 folded weights there (63 G); v1.2 has none anywhere, so
  job 1 is a cold fold of v1.2 (task 1712's cold v1.3 load took 451 s of a 570 s job). Disk: 34 G free at 04:20 PST;
  room is made by removing lossless frame files of finished tasks' old runs under <lane>/out (their results are on
  blx04 under /home/smarton/fasth3/data/t<N>).
- Plan: job 1 = v1.2 cold fold + one untimed clip; job 2 = both arms in one job (v1.3 then v1.2 as two processes),
  start picture and first+last, seeds 44, 42, 43. Warm load 59 s, about 11 s a clip.
- Tree: ltx-rt tip 3dba04a274bc staged as <lane>/t1757/tree-3dba04a274bc with the lane's build a29b7b89691c (the only
  build-input file that differs is cq_dispatch_subordinate.cpp, task 1741's rule). Fallback if drive1712.py does not
  run on the tip: tree-2714361fe8e8 of task 1712, said in the hand-off.
- Notes sent: update acks only. Not yet: FIRST, RATE, ROWS.
- Obligation o720: `ttp obligation progress o720 ...` not yet called.
Next step: write stage1757.sh and job1757.sh, free room, stage, send job 1.
