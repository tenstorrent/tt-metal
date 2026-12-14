# t1913 state at 13:55 PST 12-14 (the worktree is on the land branch, so NOTES.md is not in it: `git show ttp/t1913-land-the-voice-encoder-s-one-matmul-prog:NOTES.md`)

Done
- device-five-case: pass. Broker jobs 330 (280 s) and 332 (361 s) on yyz2-d30u08, tag land1, F=1, serving's device set, head
  866e64f2e43c's Python on a build of tip 91b739f8f40b. 5 of 5 cases, all 45 compare lines identical to job 317
  (`land1.compare.txt` = `job317.compare.txt`), fixed shape = own length after the change in all five, weight cache unchanged
  (175 files, digest 5f56e40cac61), devices closed cleanly. Job 332 ended 7 only because 176 s were left and the clip wants 240.
- Rows: `land1.loc.jsonl` (root commit 7913ba9ee91a). Box-hours row of job 330 is written; check 332's and 335's.

Running at hand-off
- `ttp checks` passed on 866e64f2e43c at 13:54 PST (4 checks; `tt-project/state/runs/7509/checks.log`).
- `ttp push --detach` to ltx-rt, started 13:54:41 PST by `push.sh`: marker
  `tt-project/state/pushes/t1913-20261214-215441-2959999.json` (`ttp push --result <marker>`: 0 ended, 1 running; `--pushed`: 0 landed).
  The first try (marker ...215419-2871648) was refused: the script had switched the worktree back to the task branch and the
  push reads the worktree's head. The worktree now stays on the land branch until the push ended; then switch back.
- Clip part: the same tag sent a third time as broker job 335 (13:49 PST; detached `t1913-job3`, rc in
  `tt-project/state/runs/7509/t1913-job3.rc`). Part 1 is done, so it runs only the LightX2V clip. It does not gate the landing.

Next
1. `ttp push --result <marker> --pushed`; not landed: read the tail of the marker's `.log`. Then switch the worktree to the task branch.
2. Read job 335: `t1913-job3.rc`, `broker/land1.rec`, `collect-land1.sh` (clip rows -> `land1.clip-rows.jsonl`). A failed clip:
   quote its last 20 log lines and first error line. tp-commit `broker/land1.*` and the rows again.
3. After the landing: `ttp task FastH3 superseded 1909 <sha>`; `ttp note "landed: <sha> voice encoder projection, one matmul
   program; ..."` (say: five cases on the exact head's Python on a build of the tip; clip yes or no); serving note
   `ttp note --reply 7879e336769ab439 "$(...note-serving.txt with @SHA@, @JOBS@)"`; ltx-rt-mac follow-up
   `ttp note --to ltx-rt-mac --reply 93374bac1f7430fe "$(...note-ltx-rt-mac-landed.txt with @SHA@, @JOBS@, @CLIP@)"`.
4. NOTES.md on the task branch brought up to date and committed; result.json `done` with `message`, `self_check`, `no_push`.

## Final state, 14:55 PST 12-14
- Landed: 866e64f2e43c on ltx-rt since 13:56 PST (five cases at F=1 on serving's device set, broker jobs 330 and 332 on yyz2-d30u08).
- The clip (broker job 335) never ran: it expired undispatched at the box's 14:12 PST power cycle; detached job t1913-job3 ended rc 75.
- Not sent again (coordinator, 14:50 PST): task 1916's proof cells run the same LightX2V voice + first + last clip on serving's
  device set on a head that contains 866e64f2e43c. The serve line moves with task 1916's landing.
- Open: own-length rows at F=8 until the split path runs (coordinator follow-up 22080); other lengths and boxes not covered.
