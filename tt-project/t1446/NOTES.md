# task 1446: HyperFlow Flash CPU reference at 4 s (notes at 12:35 PST 12-07)

Order: message id 3774 (obligation o569). No push: reference clips, rows and sheets only.

## State

Cells done: card-setup, staged, rate. Open: ref-s44, ref-s42, ref-s43, rows-3seeds.

Three renders of the authors' code (float32, host CPU, 28 threads on CPUs 4-31, 6 forwards, 107 frames, 1344x768),
each from the device twin's start noise (the run logs read `equal` for condition, video and audio):

| seed | box | folder on the box | remote job, pid | change entry | started | forwards kept at 12:32 PST |
| --- | --- | --- | --- | --- | --- | --- |
| 44 | yyz2-d30u08 | /home/smarton/fasth3-ref1446 | bean-s44, 139969 | 7905 | 11:12 PST | 3 of 6 |
| 42 | yyz2-c28u02 | /home/smarton/fasth3-ref1446 | bean-s42, 1642114 | 7906 | 11:12 PST | 3 of 6 |
| 43 | yyz2-b20u20 | /mnt/raid/smarton/fasth3-ref1446 | bean-s43, 1035577 | 7919 | 11:30 PST | 2 of 6 |

Measured rate: 1383 s a forward (23.05 min) on yyz2-d30u08 and yyz2-c28u02, 23.17 min on yyz2-b20u20.
Estimates: seeds 44 and 42 last forward about 13:30 PST, frames 13:45 PST, fetched and posted 13:55 PST;
seed 43 about 20 min later.

Seeds 44 and 42 sit on the root disk: they were placed before the 11:12 PST disk update and a running render is
not moved. Seed 43 is under the raid folder. Only fl2va_bf16 was fetched.

Quad was told before each start (notes a21f0f2c4e91e4a8, 4cf2a6743ab68da3). blx04 data: /home/smarton/fasth3/data/t1446
(change entry 7884).

## Model-free jobs on blx04 (run folder tt-project/state/runs/5267)

- `beanw-s44`, `beanw-s42`, `go43`: bean/watch1446.sh. Each polls its box every 4 min (state in
  /home/smarton/fasth3/data/t1446/bean-<box>-s<seed>.state, `seen=` is the forwards kept), fetches the render at its
  DONE and runs post1446.sh, which ends with /home/smarton/fasth3/data/t1446/post-<box>-s<seed>/DONE.
- `pairs1446`: pairs1446.sh, until 21:07 PST. Per seed: compares the twin's start-noise record of task 1445 with the
  reference's noise (noise-s<seed>.cmp), writes the reference's own read (read-s<seed>-ref.txt), and once task 1445's
  clip /home/smarton/fasth3/data/t1445/post/clips/flashA-ex4s-n107-f6-a-s<seed>-raw.mp4 is there, the pair's read
  (read-s<seed>.txt, pairs-s<seed>.done) and the VBench rows (vb/list.txt through fasth3-score).
- Wait probe: tt-project/t1446/probe1446.sh. The waking run lists what it handled, one key a line, in
  /home/smarton/fasth3/data/t1446/pieces.seen (keys in the probe's header).

## Next step for the waking run

1. `bash tt-project/t1446/probe1446.sh` names what is ready.
2. A fetched reference (post-<box>-s<seed>/DONE and ref-<box>-s<seed>/ with frames, record.json, run.log,
   progress.jsonl, final-latents.pt): check the fetch. The update of 12:10 PST: `ROWS flash-cpu box free <box>` goes
   out at once when the clip is safe on blx04. post1446.sh does that itself through boxfree1446.sh (marker
   /home/smarton/fasth3/data/t1446/boxfree-<box>.posted; its lines are in the watcher's log). A clip
   post-<box>-s<seed>/ref-s<seed>.mp4 with no marker: run `tt-project/t1446/boxfree1446.sh <ref dir> <clip>` or post
   the note by hand. The box folder is removed (the undo of its change entry, `ttp machines change close <id>`,
   a note to Quad that the box is free) only after the seed's clip AND its rows are safe on blx04.
3. Per seed, looks first: look-s<seed>/crops-sheet-s<seed>.png and stack-*.png, then the numbers in read-s<seed>.txt
   (or read-s<seed>-ref.txt while no twin exists), judged by RULE-cpu.txt (P1-P4). Post `ROWS flash-cpu s<seed>`.
4. After three pairs: the three-seed lines with hardware, seeds, frames, size and what is not known.
5. A noise-s<seed>.cmp that says DIFFERS: post it and render that seed again from the twin's noise.
6. Add the handled keys to pieces.seen; while a pair is still open hand off `waiting` on the probe again.

Task 1445 at 12:32 PST: no 4 s clip yet (its clips folder holds only 10 s clips, n243); its scripts name the 4 s
cases ex4s-n107-f6-a-s{44,42,43}, the names pairs1446.sh waits for.

Known gaps to state in the rows: aesthetic_quality is not scored (the project's tool has no model for it); the
reference's sound is read after the export's audio codec; arms S and O (the ltx-rt port) have no twins until task 1445
renders them.

Context row, task 1420 (8-step HyperFlow, seed 42, arm A twin against its CPU reference, export clips): luma PSNR
mean 29.19 dB, PCC 0.9716, lowest 22.11 dB at frame 79 (pass1446.py, /home/smarton/fasth3/data/t1446/pass/s42-8step.json).
