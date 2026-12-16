# Task 2008: serve line c3aa12b56948 -> d9b4f57fe8db (done 13:24 PST 12-16, run 8081)

- Step 1 (13:20 PST): `d9b4f57fe8db` is an ancestor of origin/ltx-rt (tip 8f14ca6224ce), `c3aa12b56948` is an
  ancestor of `d9b4f57fe8db`, line 1 of the file named c3aa12b56948. Forward move of 4 commits.
- Step 2 (13:24 PST): `python3 tt-project/t2008/build_texts.py serve 13:24` wrote
  `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt` (55 lines, 11370 bytes): new line 1, a new
  `off keys in serve over c3aa12b56948:` line and the 4-commit block; lines 8-55 are the old lines 2-49, unchanged
  (diff against the backup). Backup: `LTX-RT-SERVE.txt.bak-1216-t2008` (the file as task 1987 left it).
  `tt-project/harness/bin/fasth3-serve-stale`: no output, rc 0.
- Step 3 (13:25 PST): note to sulphur 32f82cbead7bf192 (text: note-sulphur.txt, 2869 characters; stored as 2863 with
  the blank lines folded; the tool's line is in note-sulphur.out). Status at 13:26 PST: filed-local, not read yet.
- Hand-over points in the note:
  1. lowest commits: device step at 5 s start picture 43af2ee2c2d5, 5 s text b8e76868a126 (on the value check
     3681ba9b426b, an ancestor of c3aa12b56948: rc 0); second-pass sound of ErosMax fast d9b4f57fe8db (table
     c378b3b31b80 is its parent).
  2. served trees (sulphur's own records, read only): blx04 users 54bc1bd94258, f302 c43101b15110 (sulphur task
     11492), c3aa12b56948 staged on f202 (sulphur task 11471). `git merge-base --is-ancestor` of each of the four
     commits against each of the three: rc 1, twelve times.
  3. pins: `git -C /home/sulphur/ltx-server grep 'LCM_DEVICE_STEP\|REFINE_SOUND'` at 7cd01018151a: nothing.
- Numbers are review task 2002's (tt-project/state/runs/8061/result.json): 6.41 / 7.43 s (blx04 job 140, task 1991's
  notes), 6.17 / 7.06 s, backgrounds from task 1971, side against mid from task 1990, blx04 job 161 on the head.
- Not moved: 3f5bd8629a95 and 8f14ca6224ce (landed 13:00 PST, review starting; task 1990 sends their note).
- Nothing left to do. No device job, no measurement, no push, no Slack post; nothing changed on a serving box.
- 13:25 PST: `ttp note --status 32f82cbead7bf192`: delivered, sulphur's daemon read it. Hand-off written to run 8081's result.json.
