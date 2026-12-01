# t1063: the qkv-confirm cell of t1048 (run 3864, 16:08 PST 11-30)

Final state: done in one run. No device job, no render, no scoring start. Nothing lands (no_push).

## What the task was
The daemon counted t1048 as "24 of 25 cells (missing: qkv-confirm)". The cell was not missing: t1048 finished the QKV confirm at
14:10 PST 11-30 (run 3848; blx04 jobs 675, 678, 683, 690, all exit 0) and its last hand-off (run 3862) reported it under the names
turbo8-sol-qkv, mystic025-8-dense-qkv and turbo6-sol-qkv, never under the spec's name qkv-confirm. Run 3862's chat message also
carried no QKV line, so the table itself had not reached the chat. This task hands the cell off under its spec name with the table
as the message. Nothing was rerun.

## Checked in this run (reads only)
- 40 of 40 pairs on disk (80 clips), one encode (1344x768, 243 frames, x264 ultrafast crf 20), 80 shimmer rows, 48 background rows, 80 VBench logs.
- Verdicts recounted from shimmer.jsonl apart from confirm1048.py: equal to CONFIRM.txt in all three cells.
- The rule (tt-project/t1048/CONFIRM-RULE.txt, 11:34 PST 11-30) is unchanged.

## Added in this run (CPU only, through harness/bin/fasth3-cpu; script addon1063.py)
- qkv-confirm/ADDENDUM-1063.txt: the recount, the two background pairs outside the rule by name, VBench against dense, a look at stills, sound loudness.
- qkv-confirm/audio.jsonl: loudness, range and peak of the 80 clips (ffmpeg ebur128).
- qkv-confirm/look/*-t1063.png: six three-frame sheets of side-by-side pairs.
- A dated paragraph at the end of slow-camera-switches/conclusion.txt.
All under /home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches/, the folder of blx04 ledger entry 6741 (t1048, ends 2026-12-28).

## Open, named in the hand-off
- VBench of Turbo 8 forwards Sol with QKV against dense is not measured: clips/turbo-euler-served-dense-c{1,4}-s{42,43}.mp4 were never scored
  (about 12 to 20 min through fasth3-score --list, three fast dimensions). It belongs to the default-on proposal, which waits for the user's yes.
- Nobody watched the clips play; the look is an AI look at stills.
