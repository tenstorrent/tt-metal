# Task 1299: land the 8-bit chunk-join fade fix on ltx-rt (option A of ask 2984)

- Premise: the user's own A, msg 3135 (01:07 PST 12-05): "Ask 2984 (chunk-join fix): A, push it once the saved
  decodes and the device clip read 0.07 or less, as you already measured."
- Branch `ttp/t1299-land-on-ltx-rt-after-the-user-s-own-a-to`, base origin/ltx-rt d38be857ad21:
  988af3f8762d (cherry-pick of task 1284's 323246dd7e5e) and 1f60777b73a1 (the review clean-ups).
  Landing head 1f60777b73a1718de9c4b0f5ce8f29cd6f610751.
- Tests: test_temporal_stream_minimax_h3.py 32 passed; `ttp checks --target origin/ltx-rt` passed on the head
  (one h3-host test fails on the base too).
- Saved decodes (rows-saved.txt): leaves +0.061, grid +0.057 against 0.07; joined bytes equal task 1278's.
- Device clip: blx04 job 707 (submitted 02:24 PST 12-05, completed exit 0), LightX2V 4 forwards on base H3,
  ex4 start picture, 243 frames, 1344x768, seed 44. Its latent rows equal job 366's byte for byte
  (rows-latents.txt), so the float join is task 1254's L/cpu.yuv. Rows: rows-device.txt; look sheets:
  /home/smarton/fasth3/data/t1299/look; verdict: verdict.txt.
- Scripts: run1299.sh (job), chain1299.sh (chain_job driver), blx04-submit.sh, post1299.sh (reads the clip),
  join1299.py (RULE-JOIN.txt read, copy of task 1284's), look1299.py (sheets), prep1299.sh.
- Harness: fasth3-box-health no longer reads the user's pause of another project's jobs as an outage of
  blx04 (harness main dfb2b664, with two tests).
- Staged on blx04 for the job: /home/smarton/fasth3/data/t1299/{tree-1f60777b73a1,jit,dit_cache}
  (machine change 7339).
- Landed 02:37 PST 12-05: origin/ltx-rt tip 1f60777b73a1718de9c4b0f5ce8f29cd6f610751 by `ttp push` (push checks: no new
  failing test; four tests of test_transformer_switch_minimax_h3.py fail on the base d38be857ad21 too, their stub
  `_vae` has no `video_encoder`). Task 1278 recorded as superseded. Sulphur note 64f9233ebf7c714f. Receipt on o379.
- Device rows (rows-device.txt): leaves +0.038, grid +0.044 against 0.07; sign text +0.016 (given). No person watched;
  an AI read 11 of the 30 still sheets (verdict.txt).
- Nothing is left to do for this task. The staged tree, jit and dit_cache under /home/smarton/fasth3/data/t1299 are
  removed (machine change 7339 closed); the clip, rows, look sheets and page stay.
