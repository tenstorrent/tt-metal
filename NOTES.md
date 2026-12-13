# t1772 notes (H3 audio decoder: prepare an unwarmed clip length itself)

## Done (09:16 PST 12-13)
- Code commit 4faae95565f6 on ttp/t1772-... (base cbe00d7cae34 = ltx-rt tip): vocoder_ltx.py traced branch
  releases this decoder's traces, warms eagerly, captures. Test file updated.
- New test id: models/tt_dit/tests/unit/test_h3_audio_ccl_preparation.py::PreparationTest::test_new_shape_with_a_live_trace_releases_then_warms_and_captures
  - on base cbe00d7cae34 (my test file on base code): 1 failed, RuntimeError "audio CCL is not prepared for this decoder/shape; warm before capture"
  - with the change: test_h3_audio_ccl_preparation.py + test_ltx_audio_trace_control.py -> 45 passed, 71 subtests passed
  - command: PYTHONPATH=$PWD /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest --rootdir=. --noconftest <tests> -q -p no:cacheprovider
- Two tests failed on the tip before my change (fake pipelines lacked _audio_encoder_kept, read by warmup() since 75052f5a2643): fixed in the same commit.
- pre-commit on the two files: all hooks pass except "Forbid models from importing the tests package", which
  names models/tt_dit/tools/diffvae_bench.py:756 (not my file, last touched by 978935ae2fce; fails on the tip too).
- LTX: Vocoder without prepare_audio_ccl returns before the changed branch; LtxUnchangedTest + test_ltx_audio_trace_control.py pass.
- test_trace_release_minimax_h3.py needs a real ttnn: only through `ttp checks --target origin/ltx-rt`.
- Order o788 (msg 5339, loudness/Flash): not this task's; nothing changed for it.

## Next
1. Device job on yyz2-d35u02 (lock yyz2-d35u02, folder /mnt/raid/smarton/fasth3-d35u02): occupancy, activity,
   find staged tree of today's tip, overlay vocoder_ltx.py, one process 10 s -> 5 s -> 10 s LightX2V 4 forwards,
   start picture /home/smarton/fasth3/data/t1431/frames/ex4-first.png, 1344x768, seed 44, body <= 570 s.
   Notes FIRST: / ROWS vocoder shape:. Template: tt-project/t1740/.
2. ttp slop, ponytail lane (opus), ttp checks --target origin/ltx-rt, land branch + ttp push --detach,
   note landed:, reply d6472bbdfa81e048, result.json.

## State at 09:24 PST (after compaction 4)
- Code commit 4faae95565f6 (vocoder_ltx.py + test_h3_audio_ccl_preparation.py); notes commit 66a920069947.
- Box: yyz2-d35u02 is held by Quad task 15777's 12 h soak since 02:55 PST (to about 14:55 PST) -> move the
  device job to yyz2-c21u08 (only short shared CPU holds by FastH3 tasks) or yyz2-d30u08; write a `BOX:` note.
- Device plan: copy 1740's stack (project root `tt-project/t1740/swap/{drive1740.py,job1740.sh,send1740.sh}`)
  to `tt-project/t1772/` here as drive1772.py / job1772.sh / send1772.sh. Driver TOKEN gets an optional
  repeat suffix (`-r2`) so the third clip (243 again) has its own name. Overlay tree on the box:
  `cp -al t1757/tree-3dba04a274bc t1772/tree-4faae95565f6` + rsync of the Python files that differ.
  Plan `lex4s-n243-f4-a-s44,lex4s-n124-f4-a-s44,lex4s-n243-f4-a-s44-r2`, label `t1772lx-served`, budget 570.
- Read from results.jsonl: frames_sha256 / audio_sha256 / latent_sha256 of clip 3 against clip 1;
  audio decode seconds = marks `audio:end - audio:start`; middle clip's sound from frames/<name>.audio.npy.
- Still to do after the job: ttp slop, ponytail lane (opus subagent), ttp checks --target origin/ltx-rt,
  land branch + ttp push --detach, `landed:` note, reply note d6472bbdfa81e048, result.json.

## State at 09:31 PST 2026-12-13 (run 6999, after the 5th compaction)
- `ttp checks --target origin/ltx-rt` passed on b2495fbb255c (4 checks; log state/runs/6999/checks.log).
- Device job: sent detached as `t1772-send` (pid 3490550) under the yyz2-c21u08 lane lock (`ttp detach --lock`), queued
  behind the lane's waiters. yyz2-d35u02 is held by Quad task 15777's soak until about 14:55 PST, yyz2-d30u08 by Quad
  task 15829: BOX note written. Ledger entry #9963 covers /mnt/raid/smarton/fasth3-c21u08/t1772 (expires in 3 d).
  - log `tt-project/state/runs/6999/t1772-send.log`, rc `.../t1772-send.rc`;
    probe: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6999/t1772-send.rc`
  - the script stages (output `/home/smarton/fasth3/data/t1772/jobs/vshape-1.stage`), then starts job1772.sh on the box
    (tag vshape-1, label t1772lx-served, plan 243, 124, 243 again as `-r2`), then brings back
    `/home/smarton/fasth3/data/t1772/out/` and `/home/smarton/fasth3/data/t1772/jobs/vshape-1.log`.
  - rc 0 done; 7 out of time (a re-send is a new process: use a fresh label, `T1772_LABEL=t1772lxb-served`, or the
    plan 158, 107, 158); 75 not now (send again); 255 not started or staging failed (read vshape-1.stage / .log).
- Next: read results.jsonl (frames_sha256, audio_sha256 of clip 3 against clip 1; audio:start/audio:end marks per clip;
  the middle clip's sound from frames/<name>.audio.npy), ROWS note, `ttp slop --diff cbe00d7cae34..HEAD`, ponytail lane
  (opus subagent), land branch at 4faae95565f6 + `ttp push --detach`, `landed:` note, reply to d6472bbdfa81e048,
  result.json.

## State at 09:36 PST (hand-off `waiting` of run 6999)
- The job still waits for the yyz2-c21u08 lock: 5 ahead in the queue at 09:34 PST (holder: task 1758's chain, shared).
- Ponytail lane (opus subagent) on 4faae95565f6: verdict pass, no findings; `state/runs/6999/ponytail.json` written.
- `ttp slop --diff cbe00d7cae34..4faae95565f6`: "the change adds none of what the scan counts".
- Reader: `fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1772/read1772.py` prints the
  three rows and clip 3 against clip 1 (tried on made-up records).
- On wake: (1) `cat state/runs/6999/t1772-send.rc`; `tail -n 12 /home/smarton/fasth3/data/t1772/jobs/vshape-1.log`;
  rc 75 or 7: send again with the same detach command (rc 7: fresh label or the 158, 107, 158 plan);
  a failed job: its last 20 log lines and first error line from `ssh yyz2-c21u08 tail ...t1772/jobs/vshape-1/flash.log`
  (under `ttp lock --cpu yyz2-c21u08 --`). (2) run the reader, write the `ROWS vocoder shape:` note.
  (3) Only after the job has ended (its script lives in this worktree): `git fetch origin ltx-rt`,
  `git checkout -b ttp/t1772-h3-audio-decoder-prepare-an-unwarmed-cli-land 4faae95565f6` (rebase onto the tip if it moved,
  rerun the unit tests), `ttp push --detach`, then `git checkout ttp/t1772-h3-audio-decoder-prepare-an-unwarmed-cli`.
  (4) `landed:` note, the reply `ttp note --reply d6472bbdfa81e048 "..."` (at most 1000 characters, AI tag), result.json
  with `message` for the chat and `no_push`.

## 09:38 PST: the job runs

- `t1772-send` got the yyz2-c21u08 lock at about 09:36 PST (after 5.6 min), staged (overlay-ok, start picture sha fa775f75…),
  and started job `vshape-1` on the box at about 09:37 PST. Body at most 570 s: ends by about 09:48 PST.
- ltx-rt is still at cbe00d7cae34 (fetched 09:37 PST): the land branch needs no rebase so far.
- Next: when `state/runs/6999/t1772-send.rc` exists: read `/home/smarton/fasth3/data/t1772/jobs/vshape-1.log`, run
  `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1772/read1772.py`,
  ROWS note, then the land steps above.

## 09:47 PST: device rows (job vshape-1, rc 0)

- yyz2-c21u08, body 137 s (09:38:13-09:40:30 PST), host load about 25. Records: `/home/smarton/fasth3/data/t1772/out/t1772lx-served/`,
  log `/home/smarton/fasth3/data/t1772/jobs/vshape-1.log`, rows `/home/smarton/fasth3/data/t1772/rows-vshape-1.jsonl`.
- clip 1 (243 frames): audio decode 15.40 s, call 35.2 s. clip 2 (124 frames): audio decode 16.77 s, call 21.8 s; sound
  5.175 s, longest silent block 0.003 s, RMS -20.36 dBFS (clip 1: -18.06), quietest half second -27.18 dBFS, peak 0.716.
  clip 3 (243 again): audio decode 1.85 s, call 12.4 s; frames_sha256, audio_sha256 and latent_sha256 equal clip 1's.
- run.log: three `capturing trace...` lines (one per clip), so clip 2 and clip 3 each released, warmed and captured.
  No error line. One `potentially unsafe ... active trace` warning, at clip 1 (09:39:46 PST), before any switch.
- Cost of a switch: first time for a length 15-17 s (as any first decode of a length in a process); back to a seen
  length 1.85 s (against about 0.06 s when the trace is kept). Each switch releases the other length's trace, so
  alternating lengths pays about 1.85 s at every switch.
- Next: land 4faae95565f6 (`-land` branch, `ttp push`), `landed:` note, reply to d6472bbdfa81e048, final result.json,
  clean the box folder (ledger entry #9963).

## 10:02 PST: landed, replies sent, box cleaned (the task is finished)
- Landed: ltx-rt 4faae95565f6 (cbe00d7cae34..4faae95565f6, fast-forward) through `ttp push` from the `-land` branch,
  after `ttp checks --target origin/ltx-rt` passed on that exact commit (4 checks) and the ponytail lane passed on it
  (no findings). `landed:` note written.
- Reply to sulphur: `ttp note --reply d6472bbdfa81e048`, filed as 27d13ccacecb23fe (982 characters of mine). One short
  addition filed as fa6af5a999431c4a: `release_trace()` clears every prepared record of this decoder
  (vocoder_ltx.py:440), so once one unwarmed length has arrived, each later change of clip length pays about 1.85 s
  on its first audio decode (also for lengths warmed at start), until the warm-up runs again.
- Box: `/mnt/raid/smarton/fasth3-c21u08/t1772` on yyz2-c21u08 removed under the lane lock (the job's rc file read 0
  first; the base tree t1757/tree-3dba04a274bc is still there); ledger entry #9963 closed.
- Nothing was changed for order o788 (card file loudness, Flash sparse arm): not this task's work.
- Open idea, not started (optimization work, needs the user's order): keep the other lengths' prepared records
  across a switch, or prepare them again, so that only the new length pays.
- Next: nothing. The final hand-off is result.json of run 6999.
