# Task 2015: serve line from 8f14ca6224ce to c24324150f4f

State of 14:14 PST 12-16: done. Sulphur's daemon read the note at 14:13 PST (`ttp note --status`: delivered, rc 0).

- Review gate: task 1990's own review of c24324150f4f044c71ec81d5e1b0fd7fe500cc45 passed (run 8094,
  result.json written 14:05 PST 12-16): 0 blocking findings, 6 findings, 7 tests pass on the tip, 4 and 6 fail
  under two mutations, ttp checks rc 0, ponytail pass.
- Checks before the move (all read only): origin/ltx-rt = c24324150f4f after a fetch; 8f14ca6224ce is an
  ancestor of c24324150f4f (rc 0); `git log 8f14ca6224ce..c24324150f4f` = 1 commit; served trees 54bc1bd94258
  (blx04 users), c43101b15110 (f302; f301 and blx04 tonight) and c3aa12b56948 (staged on f202) do not contain
  it (rc 1 each); /home/sulphur/ltx-server HEAD 7cd01018151a names neither MINIMAX_H3_REFINE_SOUND nor
  MINIMAX_H3_LCM_DEVICE_STEP (git grep rc 1).
- Move: `build_texts.py serve 14:11` wrote /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt at 14:11 PST
  (backup LTX-RT-SERVE.txt.bak-1216-t2015 beside it; lines 5.. equal the backup's lines 2..);
  `tt-project/harness/bin/fasth3-serve-stale` prints nothing, rc 0.
- Note: `build_texts.py note 14:11` -> note-sulphur.txt (3288 bytes), sent with
  `ttp note --reply 7e8835ffb68ee6ac`: id f1181e4c97458339 (note-sulphur.out), on the urgent allowance.
  `ttp note --status f1181e4c97458339`: filed-local at 14:12 PST, delivered at 14:13 PST.
- Open on c24324150f4f (named in the serve line and the note): the Mystic row has no device run through the
  table on its exact head (blx04 job 190 on 8f14ca6224ce went around the lookup); task 2016 (queued at
  14:12 PST) runs it. Serving renders Mystic in one pass by the reviewer's read, so no served clip changes.
- What serving must set: nothing. Off key: MINIMAX_H3_REFINE_SOUND=off.
- No device job, no code, nothing on a serving box, nothing to Slack.
