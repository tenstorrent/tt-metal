# Task 2014: serve line d9b4f57fe8db -> 8f14ca6224ce, note to sulphur (run 8101, 12-16)

State at 13:58 PST 12-16: done. No device job, no code, nothing changed on a serving box or in sulphur's files.

## What was done
- 13:52-13:53 PST checks (read-only): `git fetch origin ltx-rt`; d9b4f57fe8db is an ancestor of 8f14ca6224ce, and
  8f14ca6224ce of origin/ltx-rt (tip c24324150f4f); line 1 of the serve file named
  d9b4f57fe8db913bc36615be13426f4db0b3f2fb; `git log d9b4f57fe8db..8f14ca6224ce` = 2 commits (3f5bd8629a95,
  8f14ca6224ce).
- 13:56 PST: `build_texts.py serve 13:56` wrote /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt (backup
  `LTX-RT-SERVE.txt.bak-1216-t2014`, temp file + rename). New line 1 names
  8f14ca6224ce7b4c1be6bf97ff5b797f3d9f090a; new `off keys in serve over d9b4f57fe8db:` line; new
  `commits in serve over d9b4f57fe8db:` block with the 2 commits; the old lines 2 to 55 follow unchanged (diff
  against the backup: empty). `tt-project/harness/bin/fasth3-serve-stale`: no line, rc 0.
- 13:57 PST: note to sulphur, a reply to its note ec1706668b7cc9db: id 78186b4b3fd47631 (text: note-sulphur.txt,
  the command's output: note-sulphur.out). `ttp note --status 78186b4b3fd47631` at 13:57 PST: filed-local, in
  sulphur's inbox on this machine, its daemon has not read it yet (rc 1).
  At 13:57 PST: delivered, sulphur's daemon read it (rc 0).

## The three hand-over points, as sent
1. Lowest commit with both entries and every fix they depend on: 8f14ca6224ce. c378b3b31b80 (the table),
   d9b4f57fe8db (first entry) and 3f5bd8629a95 are its ancestors (`git merge-base --is-ancestor` rc 0 each).
2. Served trees: blx04 users' tree 54bc1bd94258 does not contain it; neither does f302's c43101b15110 nor
   c3aa12b56948 staged on f202 (rc 1 for 3f5bd8629a95 and for 8f14ca6224ce on each).
3. Pins: /home/sulphur/ltx-server at 7cd01018151ab99c880f6cf34a55f687aca659f4 names neither
   MINIMAX_H3_REFINE_SOUND nor MINIMAX_H3_LCM_DEVICE_STEP (git grep on HEAD: no hit). Nothing to set. Off keys:
   MINIMAX_H3_REFINE_SOUND=off, MINIMAX_H3_LCM_DEVICE_STEP=0.

## Sources
- Review task 2009: tt-project/state/runs/8082 (result.json, review-notes.md), ended 13:38 PST.
- The form: tt-project/t2008 (build_texts.py, NOTES.md).

## Not in this move
- c24324150f4f (Mystic 0.25 fuse 8 + 3 LCM returns its refine pass's sound; ltx-rt tip since 13:34 PST): its
  review runs, the serve line moves again after it.
