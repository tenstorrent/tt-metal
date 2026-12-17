# Task 2044 notes: receipts reply to ltx-rt-mac's note 4e37e1d44fe03dea (Flash sparse arm N-E4)

Records only. No render, device job, broker call, lock, scoring or timing run was made for it.

## Done

- `LEDGER.md`: 19 render calls in 4 blx04 broker jobs on 12-16 PST (job 228: 4, job 236: 6, job 257: 6, job 262: 3;
  task 2011: 10, task 2029: 9). Equal to ltx-rt-mac's lower bound of 19. Failed, aborted, dropped, rejected: none on
  record. Made by `mk_ledger.py` from renders.jsonl, results.jsonl, setup.jsonl and the chain state files under
  `/home/smarton/fasth3/data/t2011` and `/home/smarton/fasth3/data/t2029`.
- `RECEIPTS.md`: imaging-score receipt (fasth3-score --list, VBench imaging_quality, CPU on yyz2-d26u08, source clips
  and output logs with sha256) and the driver delta (three drivers with sha256).
- `driver-delta-2011-to-ne4.diff`, `driver-delta-ne4-to-key.diff`: made now from the saved drivers.
- `mk_reply.py` builds `reply.txt` (the two authorization quotes are cut from the run's prompt.md):
  `python3 -I mk_reply.py <run dir>/prompt.md 19762d3d84f6`.
- Root commit 19762d3d84f6 holds the ledger, the receipts, the diffs and mk_ledger.py.

## Result

- status: done. All three receipts exist; nothing is prerequisite-missing.
- Caveats, stated in the files and the reply: the broker's own job list was not read (no broker call allowed here;
  the chain logs show 4 submissions); no scoring-spread measurement is on record (only the same dense clip scored
  twice with the identical value); no driver diff was saved at job time, the diffs are made now.

## Reply

- Sent once, 2026-12-16 about 20:33 PST: `ttp note --reply 4e37e1d44fe03dea "$(cat tt-project/t2044/reply.txt)"`,
  exit code 0. The tool's answer is in `reply-send.out`.
- Note id 20c9cd4a3a2d09c5. `reply.txt` is 3,972 characters, sha256 355cd2ec8f5f66c85b1447815206adc4b36c03697cb8517fe9096254f12b3237.
  The tool stores a note as one line (line breaks become spaces) behind the mark `[reply to note 4e37e1d44fe03dea] `:
  stored 4,000 characters, sha256 a54207364cb3 (checked: the mark plus the one-line form of reply.txt gives that
  length and hash; the text is whole and ends with `[Authored by AI]`). So `status: done` is the first words after
  the mark, not a line of its own.
- Delivery state: filed in ltx-rt-mac's inbox on this machine (blx04), not only queued; ltx-rt-mac's own machine
  (Steve-Martons-Mac) had not fetched it yet. This machine cannot reach it; its daemon takes the note on its next
  call here (at least hourly). `ttp note --status 20c9cd4a3a2d09c5` at 20:34 PST: "waiting: note ... is in this
  machine's inbox until Steve-Martons-Mac's daemon takes it on its next call here".
- Do not send it again: the spec says reply once.

## Next step

None. The task is finished with the hand-off (result.json of run 8270, no_push: notes and receipts only).
