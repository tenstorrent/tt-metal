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

## State at 15:22 PST (after compaction 4)

Commit 1fc7ecd1a7bc (fl10p4), CPU review done:
- diff: only the table entry, comment, test lines. `ttp slop --diff c24324150f4f..1fc7ecd1a7bc`: clean.
- cuts (not blocking): comment's measurement prose ("0.52 s shorter in both job orders, VBench, the
  background ratio and the look as with the host step"; records say 0.539 s off first, 0.518 s on first);
  docstring line break ("`=0` turns it off / there too"); no negative case for 10 s start-only or text 4+3.
- key match: PASS (serving checkout 55468190a60; picker-4 first+last 10 s equals the entry, no other served job).
- mutation (scratch /tmp/t2017-mut.GRvK1U): unmodified 1 passed; entry removed 1 failed (line 930);
  entry widened 10 -> None 1 failed (5 s negative case). PASS.
- checks: recorded pass of run 8118 on 1fc7ecd1a7bc (checks.json passed true, rc 0). No rerun.
- evidence: rows exist with the spec's numbers (see section above). Findings to report, none blocking:
  (a) seed-43 still-quarter flicker +0.011 against bar 0.004 = 2.75x (call 4 / message id 6722: 1.5x or more
      is not a letter miss; task 1971's 11:35 PST flag got no explicit answer for fl10p4); hair share f120
      seed 44 -0.011 against 0.010.
  (b) background ratio is on against off of the same recipe, no dense full-resolution row for fl10p4.
  (c) thin margins: CPU motion passes by 0.00018; CPU background seed 44 on 0.9735 below off 0.9747.
  (d) task 1991's own device check (job 150) ran on tree-393ca9623532, before the sound commits.
- leaning verdict: pass with findings; follow-up: nine-seed read of fl10p4's still-quarter flicker.

Tip re-read 15:21 PST: a24e689d67af landed (st6: ErosMax 8 + 3 start-frame, web default, 6 s). To do:
same review for it (diff, keys, mutation, checks record, evidence), and the device job on the new head
a24e689d67af with both cells (fl10p4, st6) in one job. The chain c1 (tree 1fc7ecd1a7bc, r1 only) had not
been admitted by 15:21 PST (another FastH3 job, t2016's 217, waits on blx04): stop it by pid and restart
on the new head.

## State at 15:38 PST (7 compactions; budget about 7 USD left)
- Scope now: 1fc7ecd1a7bc (fl10p4), a24e689d67af (st6), 4f60c90b109a (test only; CPU read, no device job).
- Coordinator update 15:32 PST: device proof goes to the ErosMax lane on yyz2-c21u08 through its broker
  (tt-project/t1999/READY-erosmax; send.sh after device-lint.sh; 570 s; guard 201 GiB; print MiB free; copy rows
  back and remove clips). blx04 chains c1 and c2 stopped unsent (refused at every try). No broker job of mine exists.
- Done: 1fc7ecd1a7bc diff/key match/mutation/checks pass with findings (see 15:22). a24e689d67af diff and key match
  pass; evidence read: seconds 0.776/0.799 s hold; CPU motion on 0.99306 / off 0.99305 / bar 0.99287; hair f120
  seed 43 miss at 2.06 times its bar (flagged 11:35 PST, no answer); background is on against off, no dense row;
  dynamic_degree CPU rescore of st6-on seed 42 missing.
- Left: (a) a24e689d67af mutation (remove entry; widen 6 -> None may not be caught: report as a gap);
  (b) 4f60c90b109a diff read, its test runs, fails with an entry removed; checks records for both (run 8141 names
  a24e689d67af); (c) device proof on the lane, one job per cell (new lengths compile), three key arms each;
  (d) tip re-read, result.json. Leaning: pass with findings if the device proof passes.

## State at 15:47 PST (8th compaction; hand-off `waiting` on the lane job)
- Tip re-read 15:38 PST: three commits after the serve line, tip 4f60c90b109a0825bbdf2ab5224979ab7bc3fd1d. Checks: recorded pass on that head (state/runs/8141/checks.json).
- CPU review done for all three. New since the last section:
  - a24e689d67af mutation: st6 entry removed -> policy test fails (pass). Entry widened 6 -> None -> test still passes: a test gap (no negative case with ("first",), (8, 8, 3) at 5 s or 10 s). Not blocking; follow-up.
  - 4f60c90b109a: policy.py changes are comments only; the new test: 4 passed; with `(4, 4, 3, "lcm")` removed from REFINE_SOUND_ON 1 failed, 3 passed. Pass.
  - Scratch: /tmp/t2017-mut.GRvK1U (remove before the final hand-off).
- Device proof (coordinator update 15:32 PST: on the ErosMax lane of yyz2-c21u08, not blx04):
  - Staged `/mnt/raid/smarton/fasth3-c21u08/tree-4f60c90b109a` (hard links against tree-b8e76868a126; free 209518 -> 209508 MiB), `t2017/job/{lane2017.sh,drive2017.py,fasth3_ab.py}`, `t2017/job.env`. Collect check on the box: 1 test collected.
  - Chain `t2017-lane` detached 15:45 PST (`tt-project/t2017/lanechain2017.sh`, run from /home/smarton/fasth3/data/t2017/job): tags q1, q2, q3 through send.sh; first broker job 328 (q1). Job r2 of drive2017.py: cells fl10p4 and st6, seed 42, key unset / =1 / =0, no clips written on the box (T2017_EXPORT=0; rows carry sha and audio_sha).
  - Read: `/home/smarton/fasth3/data/t2017/lane.state` (chain steps), `chain-q*.log`, `broker/q*.rec` (first line `RC <code> SECONDS <s>`), rows in `out/lane-r2/rows.jsonl`, `judge-lane.txt` (last line `VERDICT pass|fail`; pass = off and on clips of both cells say "stepped on the device", zero clips say "sampler: lcm" without it, no failed row).
- Next step (wake): `tail -n 6 /home/smarton/fasth3/data/t2017/lane.state; cat /home/smarton/fasth3/data/t2017/judge-lane.txt`. Chain rc 0 + VERDICT pass: re-read the tip (`git fetch -q origin ltx-rt; git log --format='%h %s' c24324150f4f..origin/ltx-rt`), take in new commits by a CPU read, fill `tt-project/t2017/verdict-draft.md` into result.json `message`, status done. Chain rc 7 or 75: launch the same chain again (done-<cell> files resume). rc 6: quote the job's last 20 log lines and first error line; verdict fail unless the cause is the box.
- Clean-up at the end: remove /tmp/t2017-mut.GRvK1U; on the box `rm -rf /mnt/raid/smarton/fasth3-c21u08/t2017/out` (rows only) and close the ledger entry; `tp-commit --check`.
- 15:50 PST: /tmp/t2017-mut.GRvK1U removed (CPU mutations finished). Final answer draft: tt-project/t2017/verdict-draft.md.

## Final at 15:58 PST (run 8160): done, all three commits pass
- Device proof: yyz2-c21u08 broker job 328 (tag q1), 313 s, rc 0, tree-4f60c90b109a, build 91b739f8f40b, seed 42.
  fl10p4 and st6: unset and =1 "stepped on the device", picture and audio sha equal; =0 host step, no error.
  13 clips, 0 failed rows (`/home/smarton/fasth3/data/t2017/judge-lane.txt`: VERDICT pass). Clip wall: fl10p4
  10.74 / 10.84 / 11.35 s (unset / =1 / =0), st6 7.79 / 7.81 / 8.61 s. /mnt/raid free 204 GiB before, 208210 MiB after clean-up.
- Tip re-read 15:55 PST: still 1fc7ecd1a7bc, a24e689d67af, 4f60c90b109a after the serve line.
- The seed-43 misses over 1.5 times their bars (fl10p4 still-quarter flicker 2.75x, st6 hair share f120 2.06x) were
  named before the owner's agent's go (message id 6722, task 1991's record): findings, not blockers; follow-up for seeds 45-50.
- Clean-up: box folder t2017 removed; tree-4f60c90b109a kept for task 1998 (ledger #11219, ends 12-17 23:54 PST);
  ledger #11216 closed; box-hours net 313 s (a duplicate line corrected with -313); blx04 chains c1/c2 stopped
  unsent, no blx04 job ran; blx04 ledger #11212 (data folder) open until 12-23.
- Final answer: tt-project/t2017/verdict.md (result.json `message`).
