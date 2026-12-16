# Review task 2017 notes

- Head under review: ltx-rt 1fc7ecd1a7bc3720bedd93d061c22eaa8557e09b (only commit after serve line c24324150f4f; re-read 15:06 PST 12-16).
- Task 1991's own device check of fl10p4 (blx04 job 150) was on tree-393ca9623532, before the sound commits, so I send one job on the head.
- Device proof: chain c1, `ttp detach t2017-c1` (run 8134), launched 15:06 PST. Job r1 = cell fl10p4, seed 42, switch unset / =1 / =0, one load, budget 270 s, TIMEOUT 300.
  Files: tt-project/t2017/ (copies in /home/smarton/fasth3/data/t2017/job), tree /home/smarton/fasth3/data/t2017/tree-1fc7ecd1a7bc, build 91b739f8f40b.
  Rows: /home/smarton/fasth3/data/t2017/out/r1/rows.jsonl; chain log /home/smarton/fasth3/data/t2017/chain.log and chain-steps.log; state/runs/8134/t2017-c1.log, .rc.
  Pass: unset row's log has "stepped on the device" and sha == =1's sha; =0's log has no such words; no failed row; 0 misses.
- Ledger: blx04 change #11212 (data folder, ends 12-23).
- Next: CPU steps (mutation of the test, ttp checks, serving key match, task 1971 evidence), then read rows, then result.json.
