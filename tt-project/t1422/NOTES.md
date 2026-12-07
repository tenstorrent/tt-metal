# Task 1422: ErosMax 10 s first+last-frame stream clip, fast recipe (3 small + 1 refine) against full renders

Chat msg 3552 (22:03 PST 12-06), user's words (verbatim): "is the fast as sharp and shimmer and artifact free as
full? Have you been checking for all known artifacts like I told you??" No push: renders, rows and notes only.

## Where things are
- Rule, written before any clip was read: `/home/smarton/fasth3/private/fast-vs-full/RULE.txt`
  (sha256 a6879ccbc3a871b40e9ffd5474b01c80494593062a59b3d6139821e08c5ef519, 22:40 PST 12-06). Pass lines P1-P5 for F
  against arm 5 and arm 50, the bisect trigger and the measure of each artifact column are in it.
- Results folder `R=/home/smarton/fasth3/private/fast-vs-full`: `TABLE.txt`, `table.json`, `rows-s<seed>.txt` (text of
  the ROWS note per seed), `clips/<name>-raw.mp4` + `-diff.mp4` + `-page.mp4` (colour over diff), `crops/*.jpg` (2x
  crops), `pairs/` (side by sides), `log/`.
- Data `D=/home/smarton/fasth3/data/t1422`: `out/<label>/<label>-<token>.{yuv,json,aud.npy}`, tree copy
  `tree-74d30a3909cd` (origin/ltx-rt tip 74d30a3909cd, build e73131f2687c), `frames/`, `cases.json`.
- Scripts here: `prep1422.sh` (stage), `drive_t1422.py` + `run1422.sh` (one model load per job), `blx04-submit.sh`,
  `chain1422.sh <name> <label> <plan> <optional> <max jobs>`, `chains1422.sh` (srv, then v1n and off),
  `post1422.sh` (CPU: exports, diff videos, measures, crops, pairs, table), `extra1422.py` (seams, joins, colour,
  grain, audio, last frame), `table1422.py`, `postwatch1422.sh` (runs the post step as each chain ends),
  `probe1422.sh` (wait probe).

## Arms (hedgehog ex4 first+last-frame request, 10 s, 1344x768, seeds 44, 42, 43, same start noise)
| arm | clip name | what |
| --- | --- | --- |
| S | `srv-ex4fl-10-f4-eu-s<seed>` | one pass as served: v1t, 4 Euler forwards, serving's load switches |
| F | `srv-ex4fl-10-f3r1-2e-s<seed>` | fast recipe: 3 forwards at 896x512, learned upscaler, 1 full forward |
| 5 | `srv-ex4fl-10-f5-eu-s<seed>` | 5 full-size Euler forwards |
| 50 | `v1n-ex4fl-10-f49-eu-s<seed>` | v1n (the full-steps file; v1t's card is low-step only), 49 forwards, no CFG |
| O | `off-ex4fl-10-f4-eu-s<seed>` | S with AGMM accurate, FF-up, SDPA and QKV HiFi2, overlap 64, step cache off, assemble-beside-decode off |
| ba bf bs bv | `<b>-ex4fl-10-f4-eu-s<seed>` | bisect, one switch off each; only if O beats S by the rule's line |
Also: `srv-ex4s-4-f8r3-2p-s<seed>` (4 s start-picture clip as served on the web, 8 small + 3 full LCM; msg 3556:
fur detail at 8 / 24 / 96 and the start-noise sha256) and the face scene ex6, seed 44 (`srv-ex6fl-10-*`,
`v1n-ex6fl-10-f49-eu-s44`), an optional tail of the srv and v1n jobs.

## State (23:45 PST 12-06)
- Chain `chain1422` (detached from run 5121, pid 1417312) runs `chains1422.sh`: srv job 454 was submitted 23:07 PST
  and stood second in blx04's queue at 23:42 PST. Markers: `<N>.state`, `<N>.results`, `<N>.done`, `all.done`.
- The post watch `postwatch1422` (detached) runs `post1422.sh` after each chain and writes `R/log/post-<stage>.done`.
- The scoring watch `scorewatch1422` (detached) runs `score1422.sh` (VBench through `fasth3-score --list`: the three
  fast dimensions on every ex4 stream clip, motion_smoothness on the srv and v1n clips) after each measured stage,
  rewrites the table and writes `R/vb/scored-<stage>`; logs `R/vb/<clip>.fast.log`, `.ms.log`, `R/log/score.log`.
- The post step and the table were run once on scratch copies of task 1380's clips (folder removed): every
  measure parsed, the crop sheets read well, and the serving-like export of those clips gave the relayer's
  front-door rows (not quoted: other clips).
- Root disk on blx04 is at the device-lint's 85% line; a refused submit makes the chain wait and retry. Upstream note
  9aee0291b67986d6 asks for `/tmp/pytest-of-smarton` (another project's 4.3 GB) to be cleared; ledger #7721.
- Commits on fasth3-opt: 64efc04ba4dd (drivers, chain), 5e446ef196f1 (post, measures, table, watch, probe),
  ea2448aaac96 and the one after (VBench list, scoring watch, table block, probe stages).
- `probe1422.sh` wakes for stage srv, v1n and all (each measured and not judged), for the VBench read after
  `judged-all`, and at the epoch in `R/log/wake-by` (a check-in when the queue stalls; rewrite it at each wake).

## State (00:05 PST 12-07, run 5128: an early wake, nothing measured yet)
- blx04's broker went into its own recovery at about 23:51 PST 12-06 (health-gate reset, holds 463-466) and came
  back at 23:57 PST ("device RECOVERED, hold ended"); nobody of ours touched it. Job 453 (task 1419) then started;
  srv job 454 is first in the queue behind it at 00:01 PST. No t1422 clip exists yet.
- `chain1422`, `postwatch1422` and `scorewatch1422` (detached from run 5121) all still run.
- `CARD.md` (this folder) holds the model-card and sources block for the answer, from records.
- The post step already runs the background-stability measure on ex6 (`R/bgstab.jsonl`); no artifact column is
  missing against the memory records.
- Not added: the card's 8+3 LCM two-pass on the stream request as a sixth arm (not in the spec; named in CARD.md as
  the candidate follow-up arm).

## Next step for a wake
1. `bash tt-project/t1422/probe1422.sh` names the stage that is measured and not judged.
2. Read `R/TABLE.txt` and `R/rows-s<seed>.txt`; look at `R/crops/fur-s<seed>.jpg`, `sign-s<seed>.jpg` and frames of
   `R/clips/*-diff.mp4`; a number is quoted only when the look shows the same thing.
3. Post one `ROWS fast-vs-full erosmax s<seed>` note per seed (seconds per clip of each arm, clip and diff-video
   paths, render date, box blx04, tree 74d30a3909cd), the 4 s rows, the cross-check against the relayer's
   `/home/smarton/chat-run/cb/b4` rows (sf = 3+1, so = one pass; a gap over 3% flicker or 0.1 detail gets its cause).
4. `touch R/log/judged-<stage>`. After `all.done`: pass lines against arm 50, the O-vs-S bisect decision
   (`bash chain1422.sh ba ba <plan> - 2` etc. only if it triggers), the VBench block (scoring watch), the answer; `touch R/log/judged-vb` after the VBench read.
5. `ttp obligation progress o569` every 2 h; `ttp obligation receipt o569` once the table is checked.
