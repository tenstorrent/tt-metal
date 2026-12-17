# Task 2020: move the serve line to 4f60c90b109a

State of 16:13 PST 12-16: the line is moved and the note is sent. Left: nothing but the delivery check of the note.

## What was done
- Checks (after `git fetch origin ltx-rt`, 16:10 PST): origin/ltx-rt = 4f60c90b109a0825bbdf2ab5224979ab7bc3fd1d;
  `git merge-base --is-ancestor c24324150f4f 4f60c90b109a` rc 0; `... 4f60c90b109a origin/ltx-rt` rc 0;
  3 commits between (1fc7ecd1a7bc, a24e689d67af, 4f60c90b109a; linear).
- `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt`: line 1 names 4f60c90b109a since 16:12 PST 12-16
  (`build_texts.py serve 16:12`; backup `LTX-RT-SERVE.txt.bak-1216-t2020`). New block: the serve line, the
  off-keys line, the three commits. The old lines 2.. are byte-identical (cmp against the backup); the old
  serve line is folded into `before:` as the file does at every move. `tt-project/harness/bin/fasth3-serve-stale`
  prints nothing, rc 0.
- Note to sulphur: `ttp note --reply ea9ad42af009498d`, id 814730439a797c93 (note-sulphur.txt, note-sulphur.out),
  on the urgent allowance. `ttp note --status 814730439a797c93`: filed-local at 16:13 PST.

## Facts behind the texts
- Review task 2017 (done 15:58 PST 12-16): all three commits pass; proof yyz2-c21u08 broker job 328.
- Entries (policy.py at 4f60c90b109a, LCM_DEVICE_STEP_ON, EROS_MAX_V1_TURBO):
  `((1344, 768), 10, ("first", "last"), 4, 4, 3, "lcm")` (1fc7ecd1a7bc),
  `((1344, 768), 6, ("first",), 8, 8, 3, "lcm")` (a24e689d67af).
- They build on d2770f22abba, 30858a50f7c5, 3681ba9b426b (the device LCM step), 4af6a1471e5b (first entry) and
  c378b3b31b80, 3f5bd8629a95, 8f14ca6224ce (second-pass sound): each `--is-ancestor` of 1fc7ecd1a7bc, rc 0.
- Served trees 54bc1bd94258, c43101b15110, c3aa12b56948: none contains 1fc7ecd1a7bc, a24e689d67af or
  4f60c90b109a (rc 1, nine checks).
- /home/sulphur/ltx-server (read only): HEAD 55468190a601, main fff0a9ab68c4; `git grep -l LCM_DEVICE_STEP`
  finds 0 files at both.
- Order 6880 (16:05 PST, update of 16:10 PST): the on-against-off row is the background row, the dense
  full-resolution row job is dropped, the seed 45-50 reads go on. Both texts say so.

## Next step
None. If the note still reads filed-local: `ttp note --status 814730439a797c93`.
