# Review task 2017 notes

- Head under review: ltx-rt 1fc7ecd1a7bc3720bedd93d061c22eaa8557e09b (only commit after serve line c24324150f4f; re-read 15:06 PST 12-16).
- Task 1991's own device check of fl10p4 (blx04 job 150) was on tree-393ca9623532, before the sound commits, so I send one job on the head.
- Device proof: chain c1, `ttp detach t2017-c1` (run 8134), launched 15:06 PST. Job r1 = cell fl10p4, seed 42, switch unset / =1 / =0, one load, budget 270 s, TIMEOUT 300.
  Files: tt-project/t2017/ (copies in /home/smarton/fasth3/data/t2017/job), tree /home/smarton/fasth3/data/t2017/tree-1fc7ecd1a7bc, build 91b739f8f40b.
  Rows: /home/smarton/fasth3/data/t2017/out/r1/rows.jsonl; chain log /home/smarton/fasth3/data/t2017/chain.log and chain-steps.log; state/runs/8134/t2017-c1.log, .rc.
  Pass: unset row's log has "stepped on the device" and sha == =1's sha; =0's log has no such words; no failed row; 0 misses.
- Ledger: blx04 change #11212 (data folder, ends 12-23).
- Next: CPU steps (mutation of the test, ttp checks, serving key match, task 1971 evidence), then read rows, then result.json.

## State at 15:16 PST (after the 3rd compaction)
- Chain t2017-c1 still waits on the blx04 broker (one FastH3 job at a time; another FastH3 job holds the place). No job id yet.
- Serving key match (subagent, serving checkout 55468190a60): PASS. Serving's picker-4 first+last 10 s job sends
  num_inference_steps 5, LOWRES_STEPS 4, REFINE_STEPS 3, SAMPLER lcm, 2/3 learned, 243 frames, both pictures ->
  equals the entry. No other served job matches (stream 3+1 Euler, fast 3+1 Euler, 8 = older entry, refs/audio run
  ref2va with weights None, other lengths/sizes fail). Untraced on 4x8. Serving sets no LCM_DEVICE_STEP key.
- Evidence (subagent, task 1971 records): rows exist with the quoted numbers. CPU motion on 0.99368 / off 0.99372 /
  bar 0.99350; background on 0.97586 / off 0.97556 / bar 0.97467; loudness -0.10 / +0.52 / +0.01 (job 195, tree
  8f14ca6224ce, an ancestor of the head); seconds 11.520/10.981 (off first) and 11.510/10.992 (on first).
  Gaps to report: (a) flicker seed 43 +0.011 against 0.004 = 2.75 x its bar; task 1971's record has a rule
  (11:20 PST) that 1.5 x or more is not a letter miss, and the 11:35 flag for fl10p4 has no recorded answer;
  (b) the background ratio 0.981/0.977/1.024 is on against off of the same recipe, no dense full-resolution row
  for fl10p4; (c) the numeric bars are worked out from the off clips at each read (rule written 06:52, before).
  -> verify (a) myself before the verdict (ttp task FastH3 show 1971, lines ~98-141; runs/7999/progress.md line 141).
- Next: mutation test (scratch /tmp/t2017-mut.GRvK1U), ttp checks, ttp slop, device rows, tip re-read, result.json.
