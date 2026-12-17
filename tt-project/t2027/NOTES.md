# Task 2027: the serve line's move from 4f60c90b109a to 82482c13efa1

State of 17:23 PST 12-16: the line is moved (17:22 PST) and the note to sulphur is filed (ba7c8b4a59364e65).
No code change, no device job, nothing changed on a serving box, no raw git push.

## What was done

- Review task 2022 (done about 17:16 PST 12-16) wrote 'serve line may move to <sha>: yes' for 02218692c3c6,
  525bece48c3f and 82482c13efa1 (the tip; all five commits over 4f60c90b109a pass, 0 blocking findings).
- Coordinator update of 17:15 PST: move to 82482c13efa1 instead of 525bece48c3f if
  `git diff --stat 525bece48c3f 82482c13efa1` shows only the test file and it is on origin/ltx-rt.
  Both hold: 1 file, models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py (7 insertions, 4 deletions);
  origin/ltx-rt was 82482c13efa1 after the fetches of 17:18 and 17:22 PST.
- Checks (`git merge-base --is-ancestor`, after `git fetch origin ltx-rt`):
  - 82482c13efa1 in origin/ltx-rt: rc 0; 4f60c90b109a in 82482c13efa1: rc 0 (the script checks both again).
  - b583dde65f83, 02218692c3c6, 191d04a6c5d2, 525bece48c3f, 82482c13efa1 against the served trees c43101b15110,
    4f60c90b109a, 54bc1bd94258, c3aa12b56948: rc 1 each (20 checks).
  - 0ef5cfaa8ead (the own-length voice encode the Flash fix undoes): in c43101b15110 rc 0, in 4f60c90b109a rc 0,
    in c3aa12b56948 rc 0, in 54bc1bd94258 rc 1.
  - d2770f22abba, 30858a50f7c5, 3681ba9b426b, c378b3b31b80, 3f5bd8629a95, 8f14ca6224ce in 4f60c90b109a: rc 0 each.
  - /home/sulphur/ltx-server (read only) at HEAD 55468190a601 and main fff0a9ab68c4: `git grep` finds
    LCM_DEVICE_STEP and FLASH_VOICE_OWN_LENGTH in 0 files.
- Line moved with `python3 tt-project/t2027/build_texts.py serve 17:22` (backup
  /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt.bak-1216-t2027, temp file + rename). Read back: line 1 names
  82482c13efa1077d2ca4faa4a5fcea06d613740b, then the off keys line, `commits in serve over 4f60c90b109a:` and the
  5 commits; the old file's lines 2.. follow byte-identical (cmp against the backup); 74 lines, 16136 bytes
  (before: 67 lines, 14528 bytes). `tt-project/harness/bin/fasth3-serve-stale`: no output, rc 0.
- Note to sulphur: `ttp note --reply aa05a3ce376f8621`, id ba7c8b4a59364e65 (note-sulphur.txt, note-sulphur.out),
  3393 characters, on the urgent allowance. `ttp note --status ba7c8b4a59364e65`: filed-local at 17:22 PST.

## Next step

None but the delivery check: `ttp note --status ba7c8b4a59364e65` exits 0 once sulphur's daemon read it.
