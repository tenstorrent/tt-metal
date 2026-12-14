# t1913 state at 13:53 PST 12-14 (the worktree is on the land branch, so NOTES.md is not in it: `git show ttp/t1913-land-the-voice-encoder-s-one-matmul-prog:NOTES.md`)

Done
- device-five-case: pass. Broker jobs 330 (280 s) and 332 (361 s) on yyz2-d30u08, tag land1, F=1, serving's device set, head
  866e64f2e43c's Python on a build of tip 91b739f8f40b. 5 of 5 cases, all 45 compare lines identical to job 317
  (`land1.compare.txt` = `job317.compare.txt`), fixed shape = own length after the change in all five, weight cache unchanged
  (175 files, digest 5f56e40cac61), devices closed cleanly. Job 332 ended 7 only because 176 s were left and the clip wants 240.
- Rows: `land1.loc.jsonl` (root commit 7913ba9ee91a). Box-hours row of job 330 is written; check 332's and 335's.

Running at hand-off
- `ttp checks --detach --target origin/ltx-rt` on 866e64f2e43c (started 13:48 PST; it waited for a spill host or for blx04's
  load to fall under 56). Result: `ttp checks --result tt-project/state/runs/7509`.
- `push.sh` (the wait's on_pass_cmd): once the checks passed it starts `ttp push --detach` on the land branch, writes the marker
  to `tt-project/state/runs/7509/t1913-push.log` and switches the worktree back to the task branch.
- Clip part: the same tag sent a third time as broker job 335 (13:49 PST; detached `t1913-job3`, rc in
  `tt-project/state/runs/7509/t1913-job3.rc`). Part 1 is done, so it runs only the LightX2V clip. It does not gate the landing.

Next
1. `cat tt-project/state/runs/7509/t1913-push.log`; no marker there: on the land branch run `ttp push --detach` by hand, switch back.
   Then `ttp push --result <marker>` (0 landed, 1 running, 3 finished without pushing).
2. Read job 335: `t1913-job3.rc`, `broker/land1.rec`, `collect-land1.sh` (clip rows -> `land1.clip-rows.jsonl`). A failed clip:
   quote its last 20 log lines and first error line. tp-commit `broker/land1.*` and the rows again.
3. After the landing: `ttp task FastH3 superseded 1909 <sha>`; `ttp note "landed: <sha> voice encoder projection, one matmul
   program; ..."` (say: five cases on the exact head's Python on a build of the tip; clip yes or no); serving note
   `ttp note --reply 7879e336769ab439 "$(...note-serving.txt with @SHA@, @JOBS@)"`; ltx-rt-mac follow-up
   `ttp note --to ltx-rt-mac --reply 93374bac1f7430fe "$(...note-ltx-rt-mac-landed.txt with @SHA@, @JOBS@, @CLIP@)"`.
4. NOTES.md on the task branch brought up to date and committed; result.json `done` with `message`, `self_check`, `no_push`.
