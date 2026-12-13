# FastH3 task 1769 notes (luma stages)

## State at 09:30 PST 12-13 (run 6990)
Done:
- Step 1 (records, cell luma-records): /home/smarton/fasth3/data/luma-stages/RECORDS.md (table of about 65 arms,
  what is known a-h, flags). Conclusion: the card's own workflow on CPU shows the same dark frame 0 (task 1125:
  shadows -5.61, highlights -5.12 at 448x256; task 1342: -3.54 CPU card workflow against -4.02 device as served, 22
  frames, seed 44); task 1472 put over 80 % on the model's own latents (first+last path). So the loss is the model's
  own, and step 3 shrinks to one confirming stage job. Not on record: device stage decodes after the small pass and
  after the learned upscale, a device VAE round trip of the still on the two-pass path.
- Step 2: RULE.md (rule block 1, committed c8dcd30caba0, before any clip).
- Update 08:42 PST acked: my job goes after jobs of tasks 1763, the stream task (1771), 1770 and 1768 on
  yyz2-d30u08; neither refine-denoise 0.2 nor Mystic two passes is rendered.
Not done yet: driver, staging, job, measure, ROWS notes, result.json.

## Plan for step 3 (hook design, no tree change)
- Copy tt-project/t1741/{drive1741.py,job1741.sh,stage1741.sh} to t1769 with 1741 -> 1769, label em-a1769, plan
  ex4s-10-f8r3-2p-s44-w,ex4s-10-f8r3-2p-s44,ex4s-10-f8r3-2p-s42 (same keys and noise as task 1741's em-a1741).
- Hook in the driver: wrap module function pm.lowres_handoff_rows (called in _denoise_lowres): its arg lowres_rows is
  the clean small-pass latent as rows (b); wrap the upscaler it is given to keep the upscaled latent (c); final rows
  are held["rows"] (d). Save each as .npy, then decode (b) and (c) with the original pipeline._decode_video
  (num_condition_video_rows=0) and write frames/<clip>.<stage>.yuv.
- (a): device keyframe encode is pipeline._encode_keyframes (T=1); a single latent decoded alone is no measure.
  Decide after reading vae.encode_clips whether a still clip can be encoded on the device; else (a) from records.
- Tree on the box at 3dba04a274bc was removed at the end of task 1741: stage again (stage1741.sh), ledger entry.
- Box checks before sending: ttp occupancy yyz2-d30u08 --step test; ttp lock --probe yyz2-d30u08; no job of tasks
  1763, 1764, 1768, 1770, 1771 waiting.
- Scratch copy of the pipeline at 3dba04a274bc: /tmp/claude-p1769.py (delete at the end).

## State at 09:02 PST 12-13 (the "09:30 PST" stamp above was wrong: that block was written at about 08:50 PST)

Done: records table (/home/smarton/fasth3/data/luma-stages/RECORDS.md, cell luma-records) and the rule (RULE.md).
Records verdict: CPU runs of the card's workflow show the same dark frame 0 (task 1125: -5.6/-5.1 at 448x256;
task 1342: CPU card workflow -3.54, device as served -4.02 at 1344x768 seed 44; task 1472: over 80 % of the loss is in
the model's own latents, VAE round trip 0.85, device decode 0.20, export 0). So step 3 is one confirming stage job.

Driver design (not yet written at 09:02 PST): mk1769.py patches tt-project/t1741/drive1741.py into drive1769.py
(anchored inserts, then 1741 -> 1769). Hooks: pm.lowres_handoff_rows (keeps the small pass's clean rows (b), wraps
the learned upscaler to keep its output (c)), pipeline._encode_keyframes (keeps the encoded start picture), and the
decode wrapper keeps the decode args. After each kept clip: decode (c) and (bb) = (b) upscaled bicubic in latent space,
at full size with the pipeline's own _decode_video; at the end: (a) = the encoded picture repeated in every latent slot,
then (b) decoded at its own 896x512. Each stage writes frames 0, 8, 24, 120 (npy) and the mean Y of every frame.
Label em-a1769, plan ex4s-10-f8r3-2p-s44-w,ex4s-10-f8r3-2p-s44,ex4s-10-f8r3-2p-s42 (same clips as task 1741).
Same-clip proof: frames_sha256 of (d) against task 1741's results.jsonl (s44 2a9a668f..., s42 097e8f60...).
Measure on blx04 (fasth3-cpu): a reduced clip from the 4 frames, same x264 command, dark.py, B1 arithmetic; the method
is checked on (d) against task 1741's row (-4.22/-3.63/-3.84/-3.47).

Box at 09:01 PST: lock held by task 1771 (chain1771) since 08:58 PST, 0 waiting. tree-3dba04a274bc exists at the lane
top (COMMIT 3dba04a274bc, BUILD a29b7b89691c): no tree staging is needed, only in/t1769, bin/job1769.sh, tasks/t1769.env.
Queue order (update of 08:42 PST): after tasks 1763, 1771, 1770, 1768. Render neither refine 0.2 nor Mystic two passes.

Next step: write mk1769.py, job1769.sh; py_compile, bash -n, killscan; commit; stage the small files when the lock is
free; ledger entry; send the one job detached; RATE note.

## State at 09:11 PST 12-13 (run 6990, after the 6th compaction)
- Written and committed: mk1769.py -> drive1769.py (stage hooks in the job driver, no tree code), job1769.sh, stage1769.sh
  (stage | unstage; unstage also removes jobs/t1769-*), send1769.sh (the ONE send: occupancy, then under the box's lock
  the staging of the small files, the ledger entry, the job, the pull of records + frames 0/8/24/120 of each stage, the
  box-hours row), mkred1769.py + measure1769.sh (the measure: task 1712's ruleA1712.sh + lines2dp.py unchanged on
  121-frame clips that hold a stage's 4 frames at their own indexes; `val` = proof on task 1741's own lossless clips).
- Nothing staged on the box, no ledger entry, no job sent, no RATE note yet. Box at 09:10 PST: lock held by task 1770's
  chain1770 (since 09:03 PST), 2 waiting. Queue order (update 08:42 PST): after the jobs of tasks 1763, 1771, 1770, 1768.
  Ledger entry 9961 (task 1771) names tree-3dba04a274bc in its undo: send1769.sh checks the tree first (exit 5 if gone).
- `val` proof started detached at 09:10 PST: log state/runs/6990/val1769.log, rows in
  /home/smarton/fasth3/data/luma-stages/measures/val.lines.txt; must give task 1741's row (seed 44: -4.22 -3.63 -3.84 -3.47).
- Next step, exactly: when `ttp lock --probe yyz2-d30u08` is free (and chain1770 has ended):
  `ttp detach send1769 --idle-ok "waits on the yyz2-d30u08 lock" -- tt-project/t1769/send1769.sh send t1769-em-a1769-1-<HHMMSS>`;
  `ttp note "RATE: luma stages <HH:MM PST>"`; when its .rc is there: `t1769/measure1769.sh stages` (detached), table from
  measures/stages.lines.txt + stages.jsonl (ymean, frames_sha256 of d against task 1741's), verdict by RULE.md, the
  FIRST and both ROWS notes (also to sulphur), then `stage1769.sh unstage`, close the ledger entry, result.json.

## State at 09:14 PST 12-13 (replaces the 09:11 block where they differ)

- Nothing staged on the box, no ledger entry of mine, no job sent, no clip rendered, no RATE note.
- Box yyz2-d30u08: held by task 1770's chain1770 (run 6991) since 09:10 PST; in its lock queue wait Quad task
  #15829 (run 46569) and FastH3 task 1771 (run 6995). My job goes after all of them and after tasks 1764 and 1768
  when they wait there (update 08:42 PST). Order 5339 (09:12 PST update) is for tasks 1762 and 1772: no change here.
- Measure proof done (09:14 PST): the first try at 09:10 PST failed (ruleA1712.sh is not executable; measure1769.sh now
  calls it with bash). Rerun on task 1741's lossless clips through the reduced 121-frame clip
  (/home/smarton/fasth3/data/luma-stages/measures/val.lines.txt): seed 44 f0 -4.22 f8 -3.63 f24 -3.84 f120 -3.61,
  seed 42 -4.34 -4.24 -4.66 -4.56. Task 1741's row for seed 44: -4.22 -3.63 -3.84 -3.47. Frames 0, 8 and 24 are the
  same to 0.01; frame 120 reads 0.14 lower (one x264 frame after a 96-frame hold): inside the rule's 0.3.
  mkred1769.py gives the same bytes from a 4-frame array as from the full clip (cmp).
- New: probe1769.sh (read-only; exit 0 only when the lock is free, its queue is empty and chain1770 has ended) and
  go1769.sh (runs probe1769.sh, then `ttp detach send1769 ... go1769.sh _run <tag>` = send1769.sh send, then
  measure1769.sh stages on the pulled frames; writes chain/SENT and the RATE note).

Exact next step:
1. When `tt-project/t1769/probe1769.sh` exits 0: run `tt-project/t1769/go1769.sh` once inside the run (exit 0 sent,
   75 box held again: wait again, 2 already sent). It prints the tag and ttp detach's retry_when; hand off waiting on
   that (wake_tier standard).
2. When send1769.rc is there: read /home/smarton/fasth3/data/luma-stages/chain/<tag>.log (a failure: its last 20
   lines and first error line), `ttp machines change list yyz2-d30u08` (my entry; add it by hand if the log says it
   was not written), out/em-a1769/stages.jsonl (frames_sha256 of stage d against task 1741's 2a9a668f... seed 44 and
   097e8f60... seed 42; ymean per stage; a-check cosine), measures/stages.lines.txt.
3. Table (stage x seed x frames 0/8/24/120, lossless frame-0 offset = (ymean0 - 124.7) x 255/219) under
   /home/smarton/fasth3/data/luma-stages/, verdict by RULE.md, notes FIRST, ROWS luma stages, ROWS luma stages next
   (both ROWS also `ttp note --to sulphur`, at most 1000 characters, [Authored by AI], no person watched the clips).
4. `tt-project/t1769/stage1769.sh unstage`, close my ledger entry, remove /tmp/claude-p1769.py and
   /tmp/claude-v1769.py, tp-commit, result.json (cells luma-records, luma-stages-erosmax, luma-next; no_push).

## State at 10:30 PST 12-13 (run 7021; replaces the 09:14 block's "exact next step" 1)

- Woken by probe1769.sh (box free, no queue). Not sent: the update of message id 5355 puts the loudness proof before my
  job on yyz2-d30u08, and its third run (task 1775, -18.0 LUFS, continues task 1773) started at 10:15 PST and had not
  yet sent its device job. Task 1771's clips are rendered (its pulls ended 10:15 PST); task 1762 is on yyz2-c21u08.
- New wait1769.sh (commit eb7ab32af17b), started detached in run 7021 at 10:28 PST (pid 2355742, log and rc:
  tt-project/state/runs/7021/wait1769.{log,rc}): one read-only check a minute, up to 4 h, until task 1775's
  `ROWS card level 3:` note is in a run's progress.md or task 1775 has ended, and probe1769.sh passes; then it writes
  chain/SENT and the RATE note and runs `go1769.sh _run <tag>` (the send, then measure1769.sh stages).
  Stop it without a send: `touch /home/smarton/fasth3/data/luma-stages/chain/STOP`.
- Exit codes of wait1769: the job's (0 all rows, 7 stopped on time, 6 failed, 4 chips, 3 staging, 5 tree gone,
  75 box busy at the send: SENT removed), 2 already sent, 75 stop file or 4 h over.

Exact next step (when wait1769.rc is there): steps 2 to 4 of the 09:14 block, unchanged (read chain/<tag>.log,
my ledger entry, out/em-a1769/stages.jsonl, measures/stages.lines.txt; table, verdict by RULE.md, FIRST and both ROWS
notes, also to sulphur; unstage, close the ledger entry, tp-commit, result.json). rc 75 with "4 h over" or a busy box:
start wait1769.sh again detached the same way.

## Result at 10:50 PST 12-13 (run 7027): done

- The one job ran at 10:28 PST on yyz2-d30u08 (158 s, rc 0, all rows; box-hours row written). No second job: the
  first names one stage.
- Table, verdict and the next change: `/home/smarton/fasth3/data/luma-stages/STAGES.md`.
  Frame 0 offset in grey levels, seed 44 / 42: after the small pass -5.97 / -6.20, after the learned upscale
  -6.43 / -6.55, the clip -4.22 / -4.34 (the clip of task 1741 by sha256).
- Verdict by RULE.md: the small pass loses the luma (over 1.0 on both seeds); the upscale adds 0.46 / 0.35; the full
  pass gives 2.21 / 2.21 back. Stage (a) as built (the picture's latent in every slot) is no still video and gives
  no valid row; the record's round trip of about 1.05 stands in.
- From the records: the dark level is the low-step file's own (card's workflow on CPU -4.12, 50-step file -1.6), and
  the full pass sets its own level whatever it gets (bicubic record of task 1317), so a fix after the small pass is
  expected to move the clip by about 0.
- The one change to try first, named and not made: a luma constant a clip in `ChromaRampTrim`
  (models/tt_dit/pipelines/minimax_h3/chroma_ramp.py), the picture's mean luma minus decoded frame 0's, off by default.
  Expected from this job's rows: frame 0 to about 0, frames 8, 24, 120 within 0.6; 3.6 to 4.7 grey levels gained.
- Notes sent: FIRST, ROWS luma stages, ROWS luma stages next; both ROWS to sulphur (04fc0ea830a1376d,
  d9bb35660367f32c). No person watched the clips.
- Box: unstaged (stage1769.sh unstage), ledger entry 9973 closed. Nothing of this task is left on yyz2-d30u08.
- Not rendered, by the owner's agent's word: refine-denoise 0.2 and Mystic two passes. Order 5376 (audio decode
  traces) is another task's: nothing changed here for it.

Nothing is left to do in this task.
