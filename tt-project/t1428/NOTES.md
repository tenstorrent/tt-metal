# FastH3 task #1428: fix-evidence page (final state, 05:20 PST 12-07, run 5181)

Page: /home/smarton/fasth3/private/fix-evidence/index.html with MANIFEST.json and TABLE.txt (ledger entry #7739).
Built by `tt-project/harness/bin/fasth3-cpu python3 tt-project/t1428/build.py` (`--no-copy` skips the media copies,
`--table-only` writes only TABLE.txt) from `tt-project/t1428/faults.py` (the fault list; each update is an appended
section at its end, newest last). Media made by `tt-project/harness/bin/fasth3-cpu python3 tt-project/t1428/mkmedia.py
[fault id]` (extra jobs in `mkmedia-more.json`), the step curve of the chunk-join fix by `stepcurve.py`, the export and
measures of the two rendered 'before' arms by `post1428.sh`.

## State
- Last build 05:15 PST 12-07: 21 blocks, 459 file paths in MANIFEST.json, 0 missing.
- Verdict line: 21 known faults: 5 have a fix on ltx-rt (4 served, 1 partial), 5 of them with a like-for-like
  before/after pair on disk; 2 have a candidate only; 3 have the cause located but no fix yet; 8 have no fix;
  3 showed no fault when checked.
- Nothing of this task runs: chains `hfp4` (blx04 job 503) and `lxe16` (blx04 job 504) ended rc 0; the detached
  jobs `post1428` and `mk1428b` of run 5171 ended rc 0. No device job is queued.
- Nothing went to ltx-rt and no serving recipe changed (no_push).

## What each run did
- Runs up to 5144 (to 03:10 PST): the list, the pairs that were on disk, the first page (18 blocks), the two broker
  jobs for the 'before' arms queued.
- Run 5171 (to about 04:55 PST; it ended without a hand-off or a commit): read jobs 503 and 504, exported both clips
  of each pair with one encode, made the diff videos, stills and crops (/home/smarton/fasth3/data/t1428/post/), put the
  two rendered pairs on the page and applied the coordinator's updates of 03:30, 03:47 and 04:30 PST (strongest seed
  and a seed where the fix misses, 'too small to see' wording, Mystic locked-camera material, block 'still camera
  against Chili', the held 10 s low-res cell, seed 43 fast against 49 forwards, block 'repeated pose (held frames)').
- Run 5181 (to 05:20 PST): applied the update of 05:08 PST (HyperFlow: ltx-rt as served 3170ed33b257 against tt-metal
  main 87a83b29395d, 4 s, same noise, seeds 44/42/43: task #1419's clips, rows and sheets; I opened the fur and
  difference sheets of seeds 44 and 43), named the chat agent's as-served files of 12-07 (/home/smarton/chat-run/cb/b6)
  in the top note, rebuilt, committed, posted the ROWS notes and the receipt of obligation o569.

## The two rendered pairs
- HyperFlow, 4 s start-picture clip, seeds 44/42/43, tree 3170ed33b257: before = `H3_SOL_ATTN=1` (job 503,
  /home/smarton/fasth3/data/t1428/post/clips/hfp-ex4s-n107-f8-a-s*-raw.mp4), after = task #1419's as-served arm
  (job 450, /home/smarton/fasth3/data/t1419/post/clips/hfs-ex4s-n107-f8-a-s*-raw.mp4). Head-window flicker
  3.64 -> 2.76 (s42), 3.16 -> 2.35 (s44), 2.29 -> 2.14 (s43); 6.5-6.6 s against 7.7-8.0 s a clip.
- LightX2V, 10 s start-picture clip, seeds 44/42/43: before = `H3_VAE_ENCODER_BF16=1` (job 504,
  .../t1428/post/clips/lxe16-ex4s-n243-f4-a-s*-raw.mp4), after = task #1419's as-served arm (job 453,
  .../t1419/post/clips/lxs-ex4s-n243-f4-a-s*-raw.mp4). float32 lifts the head window 1.3-1.5 grey levels at frames 8
  and 24: too small to see; no time difference (11.1-11.4 s against 11.2-11.5 s).

## Limits a later reader should know
- No video was watched by this task: stills, crops and difference sheets only. Each row says what was opened.
- The fur-detail number rewards grain; no arm is called sharper on it alone.
- Task #1419's frame-0 luma row (-1.7 | -2.6, main | served) uses a window I did not find; in the head window I read
  -2.1 | -1.9. Its difference sheets carry no row labels.
- Main against served has no timing (host load about 72 while the main clips ran).
- Blocks owned elsewhere and still open: task #1429 (HyperFlow speed), #1430 (sharpness against Chili),
  #1431 (head dip), #1432 (17-frame pulse and held frames), #1419 (Parshwa's branch and the authors' code).

## If the page must be rebuilt
Append a section at the end of faults.py, run the build line above, check `missing files: 0`, commit with
`tt-project/harness/bin/tp-commit "tt-project: t1428 <what>" tt-project/t1428/faults.py tt-project/t1428/NOTES.md`.
The chain's runtime files (hfp4.*, lxe16.* except the spec files) stay untracked on purpose.
