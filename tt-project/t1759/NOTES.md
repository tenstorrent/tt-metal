# Task 1759: served audio-ref rows on a tree with the cuts (continues task 1734; no device job, no measurement)

Earlier notes: tt-project/t1734/NOTES.md (runs 6815, 6860, 6939).

## Run 6942, 04:33-04:42 PST 12-13: no answer yet, waiting

- Our reply 47c67a735ecb116d went out at 04:31:58 PST 12-13 (on sulphur's note e4a5316811038be3, with the one
  question: what f201's move to b81e9c0ca24f or later needs from us). At 04:36 PST no note from sulphur to
  FastH3 is newer than it (/home/smarton/.tt-project/upstream.jsonl; `ttp ack-wait probe` rc 1).
- Sulphur's request log `/home/smarton/sulphur/ltx-server/tt-project/state/runs/32774/vr/rows.jsonl` was last
  written 01:47 PST 12-13 (before task 1734's read at 04:27 PST); `vr/clips` is empty; no voice-f201 folder.
  So no new served rows, and none from a tree with the cuts. Nothing changed in the table.
- State as task 1734 left it: every serving H3 box serves ltx-rt 54bc1bd94258 (none of cuts 1-3, no
  keep_audio_encoder); f201's flip to b81e9c0ca24f was refused (kernels cold); cs04 down since 03:53 PST
  (sulphur's note e4a5316811038be3). The 1.0 s line misses on the served tree (45.9 s first against
  25.9-30.2 s warm); no keep_audio_encoder confirmation.

## The wait
`bash tt-project/t1759/wait-check.sh` (project root; rc 1 at 04:37 PST). Exit 0 on a reply from sulphur naming
47c67a735ecb116d, or on a newer sulphur note that names f201 with a tree that has the cuts, keep_audio_encoder
or a first audio request.

## On wake
1. Read the new notes from sulphur to FastH3 in /home/smarton/.tt-project/upstream.jsonl (ts above 1797165118.7).
2. Only a plan or an answer on what the move needs, no rows: answer it if it asks something of us (one note,
   under 4,000 characters), add the note to AFTER and move T0 in wait-check.sh, commit with tp-commit, wait again.
3. Rows from a served worker on b81e9c0ca24f or later with keep_audio_encoder: read them read only; put them into
   /home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md, section 'Served rows, state 04:32 PST 12-13'
   (line 487) and the served-worker bullets of 'Not known' (line 568): first audio-reference request after a
   worker load against warm (line: within 1.0 s), LightX2V and h3-10eros-max-r2v, seed 44, the woman scene,
   device seconds if the server returns them, the encoder load of the first audio-ref request (0.0 s means the
   warm-up carried the audio reference), the tree and the keep_audio_encoder setting of the worker.
   result.json `message`: one chat line saying whether the 1.0 s line holds on a served worker (no AI tag).
