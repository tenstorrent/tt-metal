# t1086 notes (shimmer: dddd against ddds on Mystic stream clips, 1344x768 and 1024x768)

State at 04:30 PST 2026-12-01 (run 3961): finished, done hand-off written by hand. Nothing of this task runs.
- VBench of all 15 clips came in at 04:20 PST (`post1086.done` 0). `finish1086.sh` then stopped with exit 3, by its
  own guard: dddd-1344 is 1.17% under ddds-1344 on background consistency (0.9184 against 0.9293; per clip -0.43%,
  -1.32%, -1.74%), past the 1% line of RULE.txt's dated line of 03:33 PST. dddd-1024 is inside (-0.23%).
- Judged from records, no new scoring and no device job: in the task's direction (ddds against dense, the reference)
  ddds is not worse at either size; VBench does not back dddd at 1344x768. That dimension reads task 1066's
  8-forward all-dense and ddds clips the same (0.9371 against 0.9356, data/t1066/vb, lossless exports) while
  shimmer_p90 reads those hedgehog seed 42 frames 0.043 against 0.066 (ultrafast crf 20) and 0.023 against 0.042
  (veryfast crf 17): it does not see this shimmer. What the 1.17% is, was not found. TABLE.txt section 15 (from
  `table-notes.txt`) and three lines in the block at its top (`score1086.py`) say so.
- The miss is reported, not dropped; it changes no shimmer verdict; all dense stays a proposal with
  `open condition: the user's look at the pairs`.
- `handoff1086.py` now carries the hand-written VBench text (message and summary); `{VBENCH}` is left only in
  metrics. result.json of run 3961 = `handoff-template.json` with it filled. The VBench result note and the receipt
  of obligation o364 were sent by hand at 04:27 PST (`finish1086.noted`). `finish1086.sh` is not to be run again.

State at 03:08 PST 2026-12-01 (run 3937; kept as the record of how the clips and measures were made):
- RULE.txt written 02:28 PST, dated lines added 03:03 PST, before any clip of this task existed:
  /home/smarton/fasth3/private/streaming/shimmer-dense/RULE.txt. Never rewrite; only dated lines at the end.
- blx04 job 866 (run1086.sh ad0eadcc6592 all, 600 s, preemptable) started 03:05 PST. The chain
  (`chain1086.sh`, detached as `chain1086`, rc file state/runs/3937/chain1086.rc) submits at most 3 jobs, makes the
  lossless copies after each (data/t1086/exports) and writes `chain1086.done` (0: all 15 clips; 7: job cap; else
  failed) and `chain1086.results` (one line a job). Ledger entries #6815 (data folder) and #6816 (result folder).
- The measures (`post1086.sh`, detached as `post1086`, rc file state/runs/3937/post1086.rc) wait for the copies,
  measure a cell at a time while no job of ours is on the device, send each cell's `ttp note "result: ..."`,
  rewrite TABLE.txt, then run VBench (fasth3-score --local --list data/t1086/vbench.list) beside the export share,
  sound, background, pairs and stills. Markers here: `post1086.noted.<cell>`, `post1086.measured` (rc; the table has
  every measure but VBench), `post1086.vbench.rc`, `post1086.done` (0 = VBench in the table too; 21 timeout, 31 clips
  failed, 32 measures failed, 33 VBench failed), log `post1086.log`.
- Both are safe to start again with the same command (they skip what is on disk; the chain adopts its job).

Readings so far (hedgehog seed 42, full frame, existing files):
- The chat agent's readings reproduce: 0.044 previous page, 0.043 our 8 forwards dense, 0.058 our 8 forwards Sol,
  0.066 our 4 forwards ddds (its 0.064).
- Export alone, the same ddds frames of task 1066: lossless 0.093, ultrafast crf 20 0.066, veryfast crf 17 0.042.
- Anchor (8 forwards all dense, veryfast crf 17): 0.023 full, 0.023 window; seed 43 0.023 / 0.027; alley 0.153 / 0.175.

State at 03:55 PST 2026-12-01 (run 3951): everything but VBench is finished.
- One device job only: blx04 job 866 (308.9 s on the box), all 15 clips. No device job runs or is queued.
- `post1086.measured` = 0 (03:42 PST): share, sound, background, pairs, stills. 24 pairs + picks.json in
  /home/smarton/fasth3/private/streaming/shimmer-dense/pairs/, 15 clips + 3 anchor8-dense clips in clips/.
- First pass (`firstpass1086.py`, data/t1086/meas/firstpass.json), the AI look, the split, the proposal, the gap line
  and the reconcile with task 1087's export figures are in `table-notes.txt` (sections 8-14 of TABLE.txt).
  TABLE.txt was last written 03:48 PST with the "In short" block at the top; section 7 (VBench) is partial.
- Result notes sent: one a cell (5), the interim note 03:27 PST, the note of what is new 03:52 PST (its text says 03:57 PST and 7 of 15 clips: it was 03:52 PST and 6 scored, the 7th running). The interim rows
  went to chat c3897f6 at about 03:40 PST (coordinator update 03:42 PST): the final message gives only what is new.
- The job `post1086` (detached from run 3937) still runs VBench, one clip after another (253-323 s a clip; 6 of 15
  at 03:54 PST, the last at about 04:35 PST). At its end it rewrites the table and writes `post1086.done`.
- Scratch folders removed (/tmp/t1086look.*, meas/look.tmpdir). data/t1086 is 2.0 G.

The ending is mechanical: the waiting hand-off's `on_pass_cmd` is `finish1086.sh` (probe: `post1086.done` exists).
- `finish1086.sh` runs `finish1086.py`: `post1086.done` must be 0, it rewrites TABLE.txt, takes the 4 VBench lines of
  `score1086.py vbverdict`, fills `{VBENCH}` in `handoff-template.json` and writes the done hand-off to $TTP_RESULT;
  then, once (`finish1086.noted`), the VBench result note and `ttp obligation receipt o364`.
- `handoff-template.json` is built by `handoff1086.py` (message for the chat, summary with the `verdict:`,
  `background:`, `reconcile:`, `gap:` and `like-for-like:` lines, tried, follow-ups). Change the text there, then run
  `python_env/bin/python -I tt-project/t1086/handoff1086.py` from the project root.

If the finish step exits non-zero, the task wakes (standard) and judges:
1. `cat post1086.done; tail -30 post1086.log; tail -30 post1086.vbench.log`; clip logs in data/t1086/vb/<clip>.log.
   `post1086.done` 21 = timeout, 33 = VBench failed: start the rest again with
   `ttp detach vb1086 --idle-ok "scoring, one clip at a time" -- tt-project/harness/bin/fasth3-score --local --list /home/smarton/fasth3/data/t1086/vbench.list`
   (clips already scored are skipped), then `score1086.py table`. Never start or stop a scoring process by hand.
2. Exit 3 with "VBench puts the proposed dense arm under ddds": a dddd cell is more than 1% under ddds on a
   dimension. Read section 7, say so in the message beside the proposal (it stays a proposal with its open
   condition; VBench decides no cell's shimmer verdict by RULE.txt's dated line of 03:33 PST), take the guard out of
   the path by writing the hand-off by hand: `python_env/bin/python -I tt-project/t1086/score1086.py vbverdict`,
   edit `handoff1086.py`, rebuild the template, fill `{VBENCH}`, write result.json, send the note and the receipt.
3. Commit changed tracked files with tp-commit; `tp-commit --check` must list none of this task's.
