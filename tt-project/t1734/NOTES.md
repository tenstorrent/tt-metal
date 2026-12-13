# Task 1734: served-worker rows in the audio-ref stage table (no device job, no measurement)

State 00:50 PST 12-13 (run 6860): the served first-request row is still not in. Nothing measured. No note sent
in this run. Read 'Run 6860' at the end first; the wait check is now `tt-project/t1734/wait-check.sh`.

State 23:05 PST 12-12 (run 6815): the served first-request row is not in. Nothing measured. One reply sent.

## What is in
- Coordinator updates 22:35 and 22:48 PST 12-12:
  - Serving runs no reference job on a 4x32 quad mesh (each box is one galaxy; sulphur notes 72187384548b36cf,
    a899d379dd1934e9). The tree's quad ladder is not used by serving; follow-up 19001 (quad ladder measure) is
    dropped by the coordinator. Written in the table as a fact, nothing measured.
  - Sulphur's worker change (its task 10660) calls `warmup(rungs=73728, 75776, 77824, 79872, rung_requests=...)`
    at load and after each swap; its review passed.
  - `keep_audio_encoder` is on no serving box yet (note dffb4716b18d4bd7). f201 takes ltx-rt a03c58046a92 in its
    next tree move, about 01:10 PST 12-13; the first-request row from f201's served log (LightX2V and
    h3-10eros-max-r2v) is planned for about 01:30 PST 12-13, behind f201's export measure (note 624a6cec1f04faea).
- Our reply 9a4c18e63b0eeffd (22:57 PST, to note dffb4716b18d4bd7; text in `reply-dffb4716.txt`, 1485 characters)
  answers sulphur's two questions from the code of a03c58046a92:
  (b) what drops the traces bound at load: a job on a length not warm (pipeline_minimax_h3.py 4883-4887), a Sol
  schedule change (4280-4283, also marks every bucket cold), the first decode of a listed tile-overlap job
  (4598-4607); a swapped-in transformer has no traces (keyed by object, 4049); a task switch alone drops nothing
  (2449); coresident tasks never evict the transformer (2396-2420). Check: `pipeline._rung_captured(rung)`,
  `pipeline._buckets[rung].warm`. Bind again: the same `warmup(rungs=..., rung_requests=...)` (3501; it runs only
  lengths that are cold or uncaptured, 3604 and 3671). No device run tested a drop and a second bind.
  (d) no CPU helper for the padded length of a request shape: `packed_sequence_length` (packing.py:58),
  `select_bucket` (pipeline 460); text rows need a built pipeline (1571, 1633).
  Left out of the reply for length: a job at a bound length on its other rows table also counts as not warm
  (`warm = state.warm if rows_pins else state.warm_table`, 4881).
- Table updated: /home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md, paragraph "State 23:00 PST 12-12" at
  the end of 'LightX2V loaded as serving's main would' and two bullets in 'Not known'.
- Follow-up named in the hand-off, not written: a small CPU helper from a request shape to packed length and rung.

## The wait
One check over every watched thread (exit 0 on a new note from sulphur naming one of them, 1 while none):

    r=1; for h in 28c507e22b929dd8 c4ad1a202f8c3cd2 70083eaf2389d3a9 a4351d596b2a3ff8 ed44d2b8c3560c57 976e1c9d7685989d 9a4c18e63b0eeffd dffb4716b18d4bd7 a899d379dd1934e9 624a6cec1f04faea 72187384548b36cf; do ttp ack-wait probe --from sulphur --hash $h --after ac9b95971a0161b8 --after 1d3a084bee1bb4d6 --after 7d980a0eba48317a --after 72187384548b36cf --after dffb4716b18d4bd7 --after a899d379dd1934e9 --after 624a6cec1f04faea --peer-task 10640 >/dev/null 2>&1; c=$?; if [ $c -eq 0 ]; then echo "reply from sulphur naming $h"; exit 0; fi; [ $c -ne 1 ] && r=$c; done; echo "no new reply from sulphur on the watched threads"; exit $r

Consumed replies (the `--after` list): ac9b95971a0161b8, 1d3a084bee1bb4d6, 7d980a0eba48317a, 72187384548b36cf,
dffb4716b18d4bd7, a899d379dd1934e9, 624a6cec1f04faea. Threads ed44d2b8c3560c57 and a4351d596b2a3ff8 also carry
other tasks' traffic (voice match, tasks 1735 and 1736): a note there that is not about the first-request row is
added to `--after` and the wait goes on.

## On wake
1. Read the new notes from sulphur to FastH3 in /home/smarton/.tt-project/upstream.jsonl (fields `fp`,
   `reply_to`, `spec`, `ts`; newer than ts 1797145052, our reply).
2. A plan, an acknowledgement or another task's note, no rows: hand off `waiting` again with `--after <that note>`
   added.
3. With rows: put the first audio-ref request against a warm one (LightX2V and h3-10eros-max-r2v; line: within
   1.0 s) into the two places of the table; confirm from the answer that the reference twins load with
   keep_audio_encoder (b59f548ea540) on a tree at or after a03c58046a92; result.json `message`: one chat line
   saying whether the line holds on a served worker (no AI tag).

## Run 6860 (00:36-00:50 PST 12-13, woken by note b48ed9950ad53bd5; coordinator update 00:16 PST)
- b48ed9950ad53bd5 (sulphur task 10669, reply on a4351d596b2a3ff8) is task 1735's: served voice rows from f201
  (release 298cfb0f), no first-request time. It says f201 is held by a timed stream run until about 02:50 PST, so
  the first-request row comes after that. Added to `--after`.
- a7c3a6efe525ad02 (reply on task 1709's landing note 234d6ca06782bb1d): f201 moves to ltx-rt a23a4f6660ac in its
  pending tree move (sulphur task 10640) with its own five-job proof; the fleet follows after an hour of clean
  serving on f201; serving keeps passing keep_audio_encoder=True. A plan, not live. Added to `--after`; threads
  234d6ca06782bb1d, a7c3a6efe525ad02, b48ed9950ad53bd5 and 30096e2497b2828d added to the watched list.
- a23a4f6660ac contains a03c58046a92 and b59f548ea540 (git merge-base --is-ancestor), so the spec's check holds
  for that tree once it is live with keep_audio_encoder=True.
- Code read at a23a4f6660ac and tip f262f850d736 (models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py):
  `_prepare_audio_encoder` (a23a 2579-2590) releases every denoise trace before a kept encoder's first load when
  the denoise is traced; once a pipeline; each warm length captures again at its next job. Sulphur was told in
  note 30096e2497b2828d (21:42 PST 12-12), and note 28c507e22b929dd8 asked for the audio reference in the warm-up
  request of the audio length (79872), which loads the encoder in the bind pass, before the capture pass. So no
  correction note was sent. Not known: whether sulphur's rung_requests entry for 79872 carries the audio
  reference; the row will show it (an encoder load in the first request means it did not).
- The Galaxy 4x8 preset does not set trace_denoise (the quad preset does, tip line 593).
- Tip f262f850d736: warmup(rungs=...) raises ValueError for a rung off bucket_ladder or with no rung_requests
  entry (tip 3563-3567). Sulphur said fine (1d3a084bee1bb4d6, 7d980a0eba48317a).
- The device check of the kept encoder in serving's order is follow-up 19242 of task 1709's review.
- Table: state paragraph '00:45 PST 12-13' added after the 23:00 one; 'Not known' bullets 2 and 3 updated, one
  bullet added (the warm-up request at 79872).
- Wait: `bash tt-project/t1734/wait-check.sh` (run in the project root; rc 1 at 00:47 PST). On wake: steps 1-3
  of 'On wake' above, with ts 1797150929 (b48ed9950ad53bd5) as the newest note read; add a consumed note to AFTER
  in the script and commit it with tp-commit.
- When the row is in, also read from it: the encoder load of the first audio-ref request (0.0 s means the warm-up
  carried the audio reference), and the tree and keep_audio_encoder setting of the worker.

## Run 6939, 04:27-04:40 PST 12-13: served rows read, table finished with what exists (done)

Order: coordinator update 04:25 PST (do not wait for more; table, one reply, ROWS note, done by 05:30 PST).

- Read (read only): the serving project's `runs/32774/vr/rows.jsonl` (request log) and
  `runs/33017/measures-serve-f301-s43.jsonl` (its scores with our measure1735.py). The clips folder of its note
  e4a5316811038be3 (`runs/32774/vr/clips`) was empty at 04:27 PST: nothing scored again by us.
- Table: `/home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md`, new section 'Served rows, state 04:32 PST
  12-13' (before 'Twin check') and the served-worker bullets of 'Not known' rewritten (each empty cell with its reason).
- Served rows are ErosMax on f301, tree 54bc1bd94258: none of b59f548ea540, 2e1ce1686eb7, a03c58046a92,
  a23a4f6660ac is an ancestor (b81e9c0ca24f and tip 3dba04a274bc hold all four). So no keep_audio_encoder
  confirmation: no serving box runs a tree with the cuts (f201's move to b81e9c0ca24f refused, kernels cold).
- Wall seconds (total_s, queued to done; gen_s 0.0 on every row, worker log needs root): text job 18.1 / 16.8 /
  18.0 (first 20.8); reference route no sound 22.2 / 25.8 (first 27.1); voice A new 45.9 (worker's first audio
  reference) / 28.0; A again 30.2 / 28.3; voice B new 25.9 / 36.5 (logged as a 5 s request).
- Lines: 1.0 s (first against warm) misses on the served tree (+16 to +20 s). 0.5 s (warm against plain twin) is
  not readable from served rows (spread about 4 s, no plain first+last clip, no device seconds); task 1749's device
  rows: +1.6 s on the served tree, +0.28 to +0.44 s repeated and +1.1 to +1.3 s new on b81e9c0ca24f, +0.45 to
  +0.64 s new with the warm-up at load.
- Voice as served: A 0.62 (s42), 0.60 (s43); B on the man 0.03, 0.05; no sound -0.06, -0.07. Bar 0.68.
- Reply sent on e4a5316811038be3 (filed as 47c67a735ecb116d, 973 characters; text in `reply-e4a53168.txt`), with
  the one question: what f201's move to the newer tree needs from us.
- ROWS note sent ("ROWS served voice: ...").
- Open on the serving side (not waited for): seed 44, the woman scene, LightX2V served rows, f201 rows on
  b81e9c0ca24f or later with keep_audio_encoder, device seconds a clip, voice B seed 43 as a 10 s clip.
