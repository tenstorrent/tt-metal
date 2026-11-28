# t990 notes (background stability sheet, user msg 1532)

State at 13:12 PST 11-28 (run 3527, first hand-back `waiting`):
- Sheet /home/smarton/fasth3/private/background-stability/index.html (built by `t990/sheet990.py`; tables also in
  /home/smarton/fasth3/data/t990/table.md and table.json), TOOL line beside it (v2). Measure: top of `t990/bgstab.py`.
- Device jobs on blx04: 190 (m6: 28 dense Mystic 6 s clips, exit 0), 194 (b6: 1 base H3 6 s clip, exit 7: the base
  model loads in 380 s, rest of b6 cut), 199 (s6: 6 s Sol arm, submitted 13:01 PST), m10 (10 s dense + Sol) queued by
  chain990a after s6. Chain logs/rc: state/runs/3527/chain990{a,b}.{log,rc}; job logs data/t990/out/batch-<label>/run.log.
- Detached `after990` (t990/after990.sh; log state/runs/3527/after990.log, rc after990.rc): own-mask re-score of the
  flagged pairs and both Mystic cells (own/flag1.jsonl), sheet; waits for both chains; cells990.py, score990.sh, base
  clip rows, sheet, flag2 re-score, sheet. Ends with "after990 finished".

Next step (final wake, after after990.rc exists):
1. `tail -5 state/runs/3527/after990.log; cut -c1-420 /home/smarton/fasth3/data/t990/table.md` (if a chain job failed:
   last 20 lines and first error line of out/batch-<label>/run.log; a rerun only inside 8 jobs / 2 box-hours).
2. `nice -n 19 taskset -c 16-23 python_env/bin/python t990/flagpics.py` writes img/look.<label>.jpg (dense above
   default) for every pair still outside; view the few that decide a cell (t974-fl2v-10s s1, t908-fl2v-6s s0, the
   fixture-4 Sol clip of job 199 beside dense) and record each in t990/eye.json under the pair label
   (verdict "stable" clears that pair, "swims" confirms the cell). Arm static share 0.00: read arm.own / mask_iou in
   own/flag*.jsonl first (a failed own-mask fit is not a swim).
3. Rebuild the sheet (command at the top of sheet990.py), write the final Table 1 and the per-cell lines with the
   removal entry for each cell that swims, `ttp obligation receipt o207`, tp-commit, result.json done.
Clip seconds of the Mystic 6 s cells: dense from job 190, Sol from job 199 (two jobs: say so).

Findings that hold (details on the sheet, sections 1, 5, 6):
- Fixture 4 start frame: our Mystic 8-step clips replace the background behind the counter in dense too (served
  dense, served Sol, tip dense seeds 42 and 43): static share 0.08-0.12 against Chili 0.61, base H3 0.73, Turbo-8
  0.59-0.70. Not Sol, not low-res. Mystic reference job on the same fixture: still camera, share 0.63-0.67.
- Low-res first steps never run on start-frame or reference jobs (`_denoise_lowres`), text jobs only.
- 10Eros-Max (Turbo, Mystic) Sol default holds only on a t2va-task pipeline; on a ref2va pipeline the default is
  dense (job 190: default clips byte-identical to dense). Which task sulphur's workers build: not verified.
- On text jobs the low-res arm renders another layout from the same seed: own-mask ratio is the one to read.
