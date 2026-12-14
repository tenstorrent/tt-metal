# FastH3 task 1871: add the remaining Flash results to the hand-over file (notes only)

Files: main `/home/smarton/fasth3/private/flash-handover/FLASH-HANDOVER.md`, tracked copy
`tt-project/t1858/FLASH-HANDOVER.md` (kept byte-equal). No device job, code change or push.

## Run 7294, 01:31-01:45 PST 12-14

- The prepared reply `tt-project/t1866/note2.txt` went to ltx-rt-mac at 01:32 PST as note 6207c8d24c78cd0c
  (`ttp note --reply a63c65cbf6b9ebc4 "$(cat ...)"`; `--reply` takes no `--to`). No earlier send was on record.
- Added to the file (lines stamped 01:37): "Results addendum 2" header line; item j: 6-step first + last rows of
  forwards 1 and 2 (ROWS/fl-early-forwards.txt of 01:30 PST), two more 4-step figures, task 1792's new times
  (4-step clip and flicker rows about 03:20, 03:40 PST at the latest) and a not-found line; item b: arm B block 32
  of 50 at 01:24 PST, arm A block 12 of 50 at 01:27 PST; the missing list and "Still to come" lines to match.
- Short reply with the new rows and times sent at 01:37 PST as note 1ed98f462e020dab (text: `tt-project/t1871/note3.txt`).
  Commit of the file sync and these notes: 28ccae406995.
- Not arrived at 01:35 PST: ROWS/fl4-forwards.txt, ROWS/bf16-flicker/fl4-*.txt, cmp/halves-f1-hifi4mid-vs-abf16.txt
  (job 096), cmp/OK-refend (six-forward bf16 control), any line in watch/rows.txt. ltx-rt tip bd5ff4ccf50e at the
  01:32 PST fetch; task 1846 queued.

## Wake probe

`tt-project/t1871/probe.sh` (read-only): exit 0 when a watched file exists that `handled.txt` does not list and
the clock is past `notbefore`, or when the clock is past `backstop`. Watched: ROWS/fl4-forwards.txt,
ROWS/bf16-flicker/fl4-*.txt, ROWS/fl-forwards.txt, ROWS/bf16-flicker/fl-*.txt, cmp/halves-f1-hifi4mid-vs-abf16.txt,
cmp/OK-refend, and more lines in watch/rows.txt than the last `rows.txt:<n>` line of handled.txt.
Set at this hand-off: notbefore 02:42 PST, backstop 03:45 PST.

## Next step at each wake

1. `bash tt-project/t1871/probe.sh` names what arrived. Read each arrived file (and for task 1843 the end of
   `tt-project/t1843/NOTES.md`, for task 1841 `tt-project/t1841/NOTES.md` and watch/last.txt, for task 1792 the end
   of `tt-project/t1792/NOTES.md`; ROWS/fl-early-forwards.txt for 6-step forwards 3-6).
2. `git fetch origin ltx-rt`; if the tip moved from bd5ff4ccf50e and holds task 1846's commit, add it to item g.
3. Read the main file, add lines **measured HH:MM** (clock from `TZ=America/Los_Angeles date`) with path, seed,
   commit and box in the item (a: task 1843; b: task 1841; j: task 1792), and move the matching lines of the
   missing list and "Still to come". Edit with targeted replacements: other tasks edit the same file.
4. `cp` main over the tracked copy, `cmp`, `tp-commit "tt-project: t1871 ..." tt-project/t1858/FLASH-HANDOVER.md
   tt-project/t1871/...`.
5. Append each handled path to `handled.txt` (one full path a line; `rows.txt:<n>` for the compare rows), set
   `notbefore` and `backstop` for the next batch, hand off `waiting` on the probe again.
   Batches expected (PST 12-14): job 096 and OK-refend by about 02:40; arm B compare 03:00-03:30 and 4-step clip
   and flicker rows 03:20-03:40; arm A forward-1 compare about 03:45; 6-step rows about 04:00-04:30.
6. All in: hand off `done`. Tasks 1792, 1843 and 1841 send their own row notes to ltx-rt-mac; a reply of ours on
   thread a63c65cbf6b9ebc4 is needed only for what those notes leave out.
