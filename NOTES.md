# t1809 Flash reference overhead: notes (run 7127)

State at 18:15 PST 12-13: no code change, no device job, no copy, no ledger entry yet.

## Settled
- Why the reference job is slower, from code: the Flash speed tables are keyed ("t2va", 4, 8) only
  (pipeline_minimax_h3_flash.py:28-67: FLASH_TABLE_FLOOR_RUNGS, FLASH_BALANCED_RUNGS, FLASH_FLOOR_ONE_CANVAS_RUNGS).
  A ref2va Flash pipeline gets no floor rungs, no BALANCED pins. Reference packs 78025 (voice) / 79700 (sheet)
  -> rung 79872 (9984 rows/device); twin 77510/77676 -> 77824 (9728 rows/device, floor + BALANCED).
- 1793 ran dit_fsdp=False, MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1: FSDP is not the cause.
- Recorded table gains (code comments): BALANCED at 77824 0.48 s a call, floor 0.2 s+ a clip: about 0.7 s of the
  +2.15 s (voice) / +2.52 s (sheet) a clip; +2.6% length about 0.06 s a forward; about 0.19 s a forward unexplained.
  Candidate: AdaLN tile-row map fallback to one-hot gather (pipeline_minimax_h3.py:5145-5154, log line
  "adaLN tile-row map not used") with ref2va's 12 slot rows / 4 roles. Not in 1793's logs (those keep no such line).
- Box: yyz2-c21u08 /mnt/raid has 62 GiB free; reference weights 26 GiB + cache leaf 37.3 GiB = 63.3 GiB do not fit;
  the leaf exists only on yyz2-d30u08; d30u08 cannot log in to c21u08; ttp copy through the project host is
  2000 KB/s. yyz2-d30u08 has all staged (/mnt/raid/smarton/fasth3-t1793: bin, in, weights; lane folder
  /mnt/raid/smarton/fasth3-d30u08: build-a29b7b89691c, tree-608e213b7de3, tree-b5fe2096ada7, venv), leaves about 19:30 PST.
  Its lock: #1810 at 18:06, #1808 at 18:11 PST.
- 1793 kit (templates): /home/smarton/fasth3/tt-metal/tt-project/t1793/{drive1793.py,job1793.sh,send1793.sh,read1793.py}
  logs /home/smarton/fasth3/data/flash-ref-weights/jobs/.

## Next step
1. Write tt-project/t1809/{drive1809.py,job1809.sh,send1809.sh} from 1793's kit: arms (a) twin, (b) twin with
   MINIMAX_H3_AGMM_TABLE_FLOOR=0, (c) voice ref, (d) voice ref with ("ref2va",4,8) lines added to the Flash tables
   by the driver; each arm its own process <= 570 s; first clip untimed; per-step times from on_event.
2. Stage worktree python on d30u08 (ttp copy rsync --link-dest tree-608e213b7de3), run under ttp lock yyz2-d30u08
   before 19:10 PST; results to /home/smarton/fasth3/data/flash-ref-overhead/.
3. Change tables, CPU test in models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py, device check, push.

## State at 18:26 PST 12-13 (run 7127, after the 5th compaction)
- Box: the split runs on yyz2-d30u08, not yyz2-c21u08 (c21u08 /mnt/raid has 62 GiB free; reference weights 26 GiB +
  ref2va cache leaf 37.3 GiB = 63.3 GiB do not fit; d30u08 cannot log in to c21u08; a copy by the project host is
  capped at 2000 KB/s). d30u08 leaves for another project's 12 h run at about 19:30 PST: nothing sent after 19:10 PST.
- Staged on d30u08: /mnt/raid/smarton/fasth3-d30u08/tree-13e7d49f9579 (COMMIT 13e7d49f9579..., build a29b7b89691c)
  and /mnt/raid/smarton/fasth3-d30u08/t1809/{out,jobs}. Ledger entry 10133 (undo: rm -rf of both).
- Finding from code: `_call_ref2va` passes no keyframe_anchors to `_denoise`, so Flash's `_request_ladder` gives a
  reference request `own = text rungs` = () for ref2va, and a ref2va floor rung would be skipped. The change must
  add ("ref2va", 4, 8): (79872,) to FLASH_TABLE_FLOOR_RUNGS and FLASH_FLOOR_ONE_CANVAS_RUNGS AND let
  `_request_ladder` keep a ref2va request's floor rung.
- Kit in the project root: tt-project/t1809/drive1809.py (written, one arm per process, T1809_* env; two warm clips of
  seed 41, then 42-44; rows for fasth3_ab.py; compares against earlier clips by T1809_CMP). To write: job1809.sh
  (from t1793/job1793.sh) and send1809.sh (from t1793/send1793.sh), then tp-commit.
- Arms: a twin as is; b twin with MINIMAX_H3_AGMM_TABLE_FLOOR=0; a79 twin at 79872 (OVR r79); c voice as is;
  d voice + OVR floor; d2 voice + OVR floor,pins; cs/ds sheet. Ref arms: MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0.
  Job 1 = c d a; job 2 = b a79 d2. About 135 s an arm, 3 arms a job (body 570 s).
- 18:25 PST: d30u08's lock is held by task 1808 (sheet1808). Next: finish the kit, send job 1 under
  `ttp lock yyz2-d30u08` detached, write the code change and its CPU test while it runs.

## 18:31 PST state (6th compaction)
- Kit committed in the project root: de746cebca17 (tt-project/t1809/{drive1809.py,job1809.sh,send1809.sh}).
- Job 1 = t1809-j1 (arms c d a, tree-13e7d49f9579) started on yyz2-d30u08 at 18:27:46 PST via
  `ttp detach split1809a` (log/rc: tt-project/state/runs/7127/split1809a.{log,rc}).
  Results sync to /home/smarton/fasth3/data/flash-ref-overhead/{jobs/t1809-j1.log,out/tree-13e7d49f9579/<arm>/}.
- DUE note and the box-deviation note are sent.
- Reading of the floor: a matmul blocking choice (agmm_config.py agmm_block_size floor=) plus
  FLOOR_RUNG_SDPA_CHUNKS / EXTRA_CORES, which only have 14208 rows/device (113664), not 9984.
  So at 79872 the floor is blocking only: exact maths expected. BALANCED pins are an approximation
  (missed picture lines elsewhere): not for ref2va unless d2 holds the picture.
- Next: read job 1 rows (c vs d steady step; d against base_c), send job 2 `b a79 d2` before 19:15 PST,
  note SPLIT; code change in pipeline_minimax_h3_flash.py (ref2va lines in FLASH_TABLE_FLOOR_RUNGS and
  FLASH_FLOOR_ONE_CANVAS_RUNGS; _request_ladder keeps a ref2va request's floor rung) + CPU test.

## 18:42 PST state (7th compaction)

- Code change committed: task branch 698b853489f3; land branch `ttp/t1809-flash-ref-floor-land` = origin/ltx-rt e0173af8d3b3
  (the steps key MINIMAX_H3_FLASH_STEPS_JOB landed) + cherry-pick = **01eb7c1234e5** (2 files, +30 -7).
  Commit needs `SKIP=check-models-do-not-import-tests` (hook fails on models/tt_dit/tools/diffvae_bench.py:756, not ours).
- CPU tests: 20 passed with B=/home/smarton/fasth3/data/builds/a29b7b89691c (eead2da1685c is an empty shell). Still to do:
  the other ids named in the summary, and the new test failing on base.
- Job 1 (t1809-j1, base tree, 6 forwards, seeds 42-44; clip wall s / steady step s / first step s):
  a twin 77824: 14.81 / 2.16 / 2.24 (same hash as t1793's)
  c voice ref 79872 as is: 16.98 / 2.54 / 2.72 (same hash as t1793's; sound same)
  d voice ref + floor: 16.04 / 2.375 / 2.56 -> floor gets back 0.94 s a clip (0.16 s a forward); 1.23 s over the twin left.
  **d against c is NOT the same picture**: mean 2.5-4.8 grey levels, PSNR 26.1-28.6 dB, sound cos 0.66-0.80
  (rms within 0.4 dB, clipping the same). The floor changes only matmul block sizes (agmm_config.py agmm_block_size):
  exact maths, but the 6-forward sampler re-rolls. So the floor is a picture change: it lands only with quality rows
  (VBench not worse, background stability, likeness), not on "hash or float noise".
  Sections: all of the overhead is in denoising (15.43 vs 13.06); vae 1.39, audio 0.06, encoder 0.03 on both.
- Job 2 (t1809-j2: cs ds a79, base tree) sent 18:36:53 PST: `split1809b.rc` in the run folder.
- Head tree staged on the box: /mnt/raid/smarton/fasth3-d30u08/tree-01eb7c1234e5 (ledger #10146).
- job1809.sh has arms c4 / a4 (4 forwards) (tp-commit 396c04e52d08).
- Plan before 19:15 PST: job 3 head tree `c cs a c4` (head c must equal base d by hash, cs = base ds, a = base a);
  job 4 head tree `a4 b b79` (b: spec arm, and the yardstick: what a re-blocking does to the twin's picture).
- No ffmpeg on the box; frames.yuv stay there (376 MB a clip). Quality rows need clips off the box: open.
- Order 5555 (cut at 500 chars) read and acked: nothing in it names this task.

## 18:55 PST state (8th compaction: hand off `waiting` on jobs 3 and 4)

Job 2 (t1809-j2, base tree, 6 forwards, seeds 42-44, 398 s, load 4.7), clip / steady step / first step:
- cs sheet reference as is (79700 tokens at 79872): 17.31, 17.30, 17.24 (mean 17.28) / 2.57 / 2.77; same hash as
  #1793's clips.
- ds sheet + floor: 16.26, 16.31, 16.27 (mean 16.28) / 2.41 / 2.59: the floor gets back 1.00 s. Against cs: PSNR
  28.3-29.1 dB, sound cosine 0.87-0.94 (not the same clip, as with the voice).
- a79 twin padded to 79872, floor on: 15.51, 15.44, 15.38 (mean 15.44) / 2.265 / 2.35. Against a: PSNR 25.3-27.4 dB,
  sound cosine 0.51-0.68: a change of padded length re-rolls the clip as much as the floor does.

SPLIT (voice, sums to 2.18 s against 2.17 measured; sheet 2.45 against 2.47):
1. no floor at the reference rung: 0.94 s voice / 1.00 s sheet (0.16 s a forward). (d) gets it back.
2. padded length 79872 instead of 77824: 0.63 s (a79 - a; 0.105 s a forward, attention grows with length squared).
3. the reference task at the same rung and floor: 0.66 s voice / 0.87 s sheet (step 2.375 / 2.41 against 2.265).
4. first-step set-up: +0.10 s (0.185 s against 0.085 s).
5. the twin's start + last picture encode, which the reference job does not pay: -0.15 s.
Audio: `audio` 0.06 s and `encoder` 0.03-0.07 s on twin and reference alike after warm-up: no encoder reload and no
decode re-capture a clip; the kept-encoder and kept-trace cuts need nothing more on Flash.
Left with the floor: 1.23 s voice / 1.47 s sheet over the twin (line: 0.5 s).

Landing: HELD. The floor is the same matmul with other block sizes, but the clip is another realization (PSNR 26-29 dB,
sound cosine 0.66-0.94; loudness within 0.5 dB, clipping alike). The spec wants the clip unchanged (hash or float
noise), and the ponytail lane (opus, on e0173af8d3b3..01eb7c1234e5) gave `fix` with one block for exactly this, plus
a note: the new test uses the t2va ladder; set `pm.MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8` and expect 79873 -> 90368.
`ttp slop --diff e0173af8d3b3..01eb7c1234e5`: nothing counted. To land the floor line it needs quality rows on arms
d / ds against c / cs: VBench through fasth3-score, background stability, voice likeness (audio.wav of each clip is
under /home/smarton/fasth3/data/flash-ref-overhead/out/tree-13e7d49f9579/<arm>/s4x/; frames.yuv only on d30u08 under
/mnt/raid/smarton/fasth3-d30u08/t1809/out/<tree>/<arm>/s4x/, 1344x768 yuv420, 376 MB a clip, no ffmpeg there).

CPU tests on task head (build a29b7b89691c): 20 + 3 passed. New test fails on base flash.py ("82688 != 79872").

Jobs 3 and 4 sent 18:50 PST as one detached chain (scratch/chain34.sh; rc file
/home/smarton/fasth3/tt-metal/tt-project/state/runs/7127/split1809c.rc, log split1809c.log beside it):
- j3 base tree `b c4 a4 b79`: b = twin, floor off (spec arm b; b against a = what the floor does to the twin's
  clip); c4 / a4 = voice / twin at 4 forwards as is; b79 = twin at 79872 with the floor off.
- j4 head tree tree-01eb7c1234e5 `c cs a c4`: head c must equal base d by hash, cs = base ds, a = base a.
The sender refuses a send after 19:15 PST; d30u08 is away from about 19:30 PST 12-13 for about 12 h.

Next step (next run): `python3 scratch/read1809.py tree-13e7d49f9579 b c4 a4 b79` and
`python3 scratch/read1809.py tree-01eb7c1234e5 c cs a c4`; jobs' .res and .log under
/home/smarton/fasth3/data/flash-ref-overhead/jobs/. Then note `ROWS flash ref overhead: ...`, and hand off `done`
(nothing pushed; code on ttp/t1809-flash-ref-floor-land 01eb7c1234e5) with follow-ups:
(1) quality rows for the floor line, then push it (and fix the test's ladder);
(2) the two cuts left: a rung nearer the voice pack (78025 tokens; serving's rungs step by 2048, so 79872 pads 1847
    tokens: a rung at 78336 would cost about 0.17 s a clip instead of 0.63 s) and a profile of one ref2va forward
    against one t2va forward at 79872 (+0.11 s voice, +0.145 s sheet; candidates: 12 AdaLN rows a step against 9,
    per-token timestep rows, the static reference tokens), plus the 0.10 s first-step set-up.
No note to sulphur unless something lands.

## 19:30 PST 12-13 state (run 7152)

Jobs 3 and 4 read (6 forwards, 10 s 1344x768, start + last, seeds 42-44, yyz2-d30u08; clip s / steady step / first step):
- base 13e7d49f9579: a twin 14.81 / 2.16 / 2.24; b twin tables off 16.24 / 2.40 / 2.49; a79 twin at 79872 floor on
  15.44 / 2.265 / 2.35; b79 twin at 79872 floor off 16.36 / 2.42 / 2.50; c voice 16.98 / 2.54 / 2.72; d voice + floor
  16.04 / 2.375 / 2.56; cs sheet 17.28 / 2.57 / 2.77; ds sheet + floor 16.28 / 2.41 / 2.59; 4 forwards by the driver:
  c4 11.99, a4 10.50.
- head 01eb7c1234e5 (job 4, 435 s): c 15.96 (same hash as base d), cs 16.29 (same hash as base ds), a 14.80 (same hash
  as base a and as #1793's twin). c4 did not run (108 s left of the body).

Corrected split, voice (+2.17 s as served): no floor 0.94 (sheet 1.00) | no BALANCED pins about 0.50 | padded length
0.13 | the reference model itself 0.66 voice / 0.87 sheet | first-step set-up +0.10 | twin's picture encode -0.15.
"padded length 0.63 s" of the earlier section was pins 0.50 + length 0.13.

NEW: the reference checkpoint is a bigger model than the twin's. /home/smarton/fasth3/data/flash/fl2va_bf16/config.json
has dropped_blocks [6, 21, 22] (47 of 50 blocks run), ref2va_bf16/config.json has [9] (49 run), and its lowrank_ranks
are higher (transformer_blocks.1.attn.to_k 990 against 670, to_out.0 1872 against 1731). The logs say "building the
49-layer transformer from transformer_ref/" against "the 47-layer transformer from transformer/". 2 of 47 blocks is
about 0.10 s a forward, 0.58 s over 6 forwards (0.39 s over 4). Not removable with exact maths.
Left with the floor: voice +1.16 s, sheet +1.49 s; with pins too about +0.66 / +0.99 s. The 0.5 s line cannot be met
with exact maths.

Coordinator updates: 18:55 PST (box ours until 20:40 PST; key MINIMAX_H3_FLASH_STEPS_JOB=4 rides as an arm) and
19:17 PST (after the first push go on to the pieces left; one `SPLIT flash refs left:` note per piece; only a piece that
leaves picture and sound unchanged is built). Notes sent 19:27 PST: update ack, corrected SPLIT, five SPLIT-left lines
(pins 0.50 not exact; padded length 0.13 not exact; 49 blocks 0.58 not exact; sheet over voice 0.33 cause not read;
first-step set-up 0.10 exact if a table write).

Running, detached from run 7152 (rc and log under /home/smarton/fasth3/tt-metal/tt-project/state/runs/7152/):
- t1809-j5 (scratch/chain5.sh): head tree arms d2 (voice floor + pins), d2s (sheet floor + pins), ck4 (voice, key 4).
  Rows: `python3 scratch/read1809.py tree-01eb7c1234e5 d2 d2s ck4`. Then note `ROWS flash ref 4-step: ...`.
- t1809-snd (tt-project/t1809/snd1809.sh): likeness + loudness of c, d, cs, ds on yyz2-c31u02 ->
  /home/smarton/fasth3/data/flash-ref-overhead/snd/{t1809-voice,t1809-pics}/measures.jsonl, snd/lufs.jsonl.
- t1809-exp (tt-project/t1809/exp1809.sh, under the box's CPU lock): mp4s of c, d, cs, ds x 3 seeds and look grids ->
  /home/smarton/fasth3/data/flash-ref-overhead/clips/tree-13e7d49f9579/, pictures -> .../in/{voice,pics}/.

The floor line's quality rows: rule tt-project/t1809/RULE-1809.txt (root commit ada35a8c4660), written before any clip
was opened. Next: tt-project/t1809/post1809.sh (measures of lines 2-5, 7 under fasth3-cpu), VBench list through
fasth3-score --list (line 6), the looks (lines 9, 10), then the verdict. Pass on both cells: rebase the land branch
onto origin/ltx-rt, fix the test's ladder, CPU tests, ponytail on the exact head, ttp checks --target origin/ltx-rt,
ttp push, notes (landed, sulphur, SENT, ROWS). Miss: nothing lands; ROWS names the miss.

## 19:50 PST 12-13 state (run 7152, after the 4th compaction)

Done this stretch
- Job 5 (head tree 01eb7c1234e5, rc 0, 390 s): d2 voice + floor + BALANCED pins 15.54 s (pins save 0.42 s, leave +0.74 s over
  the twin; pair PSNR 25.5-30.1 dB against as served, so not exact, not built); d2s sheet + pins 15.85 s (save 0.44 s, leave
  +1.05 s); ck4 voice with MINIMAX_H3_FLASH_STEPS_JOB=4 11.26 s, a clip on 3 of 3 seeds. Note `ROWS flash ref 4-step` sent.
- Five `SPLIT flash refs left:` notes sent (update 19:17 PST).
- Rule rows: `tt-project/t1809/post1809.sh` + `judge1809.py` (tp-commit 6dd67fbc3307) -> $D/ROWS-floor.md, measures.jsonl,
  audio.jsonl; the look -> $D/looks.json, $D/LOOK-1809.md. Both cells stand at "open (line 6)": every other line passes.
- Line 6: VBench job `t1809-vb` detached (rc file in run dir 7152), list $D/vb/t1809.list, logs $D/vb/logs/.
- Land branch `ttp/t1809-flash-ref-floor-land` = origin/ltx-rt 29a2f8f5d5cc + 72b95fa855b1 (the floor line at 79872 for
  ref2va, +30 -7, test ladder fixed). CPU tests: test_flash_minimax_h3.py 76 passed (build a29b7b89691c).
- Device check of the exact head: tree-72b95fa855b1 staged on yyz2-d30u08 (ledger #10165; hard links to tree-01eb7c1234e5
  plus the 6 files that differ, sha256 checked), job `t1809-j6` detached (arms c cs a, T1809_CLOSE 20:30 PST), waits on the
  box lock (task #1818 held it at 19:45 PST). Expect the hashes of job 4's c / cs / a... no: c and cs on the head tree read
  the floor now, so expect job 4's d / ds hashes for c / cs and the twin's hash for a.

Exact next step
1. `ttp detach --check <run dir>/t1809-vb.rc` passes -> `python3 tt-project/t1809/judge1809.py` (project root), read
   `grep "^| 6\|VERDICT" $D/ROWS-floor.md`. Both cells pass -> land; a miss -> nothing lands, ROWS names it.
2. `ttp detach --check <run dir>/t1809-j6.rc` passes -> compare hashes in $D/jobs/t1809-j6.log / $D/out against job 4.
3. Land: fetch origin/ltx-rt, rebase the land branch if the tip moved, CPU tests, ponytail on the exact head, `ttp push`,
   then notes `landed:`, sulphur note, `SENT flash ref overhead:`, `ROWS flash ref overhead:`.
4. Nothing of ours on yyz2-d30u08 after 20:40 PST.

## 20:03 PST 12-13 state (run 7152, after the 6th compaction)
- Land branch `ttp/t1809-flash-ref-floor-land` head 4065f4f711520f4a72bd3c90a4d113735389878c (on origin/ltx-rt 232250cdd29c). CPU tests: test_flash_minimax_h3.py 76 passed.
- Ponytail on 4065f4f71152: pass, 3 notes (run dir 7152 ponytail.json): floor reaches ref2va jobs not measured (4-forward, other reference mixes at 79872); default ref2va ladder gains rung 79872 (one more warm-up rung); a voice job that pads to 77824 gets no gain.
- Device job 6 on 72b95fa855b1 (rc 0, 415 s): all 9 clips equal by sha the clips of head 01eb7c1234e5 and the scored arm clips of tree-13e7d49f9579 (d -> c, ds -> cs, a -> a). Seconds: voice 16.00, sheet 16.29, twin 14.83.
  (Correction of the 19:50 line on hashes: the expected hashes of a head with the floor are the ARM hashes d / ds of tree-13e7d49f9579, and the twin a unchanged.)
- Device job 7 on the exact head 4065f4f71152 started 20:00:13 PST (t1809-j7; arms c cs a; expect the same 9 hashes as tree-72b95fa855b1). Check: `ttp detach --check tt-project/state/runs/7152/t1809-j7.rc`; result `$D/jobs/t1809-j7.res`, `$D/out/tree-4065f4f71152/<arm>/results.jsonl`.
- VBench job t1809-vb: imaging_quality 12 of 12, motion_smoothness 8 of 12 at 20:00 PST. When over: `cd /home/smarton/fasth3/tt-metal && python3 tt-project/t1809/judge1809.py`, then `grep "^| 6\|VERDICT" $D/ROWS-floor.md`.
- Code read (subagent): set-up before the first forward 0.10-0.11 s a clip (reference job pads, uploads and projects condition rows at cap size; exact by code read; not built: follow-up). Sheet over voice 0.24-0.33 s (more real tokens; inherent).
- Next: both cells pass -> from the land branch `git fetch origin ltx-rt` (rebase if moved, CPU tests), `ttp push --detach`, `ttp push --result <marker> --pushed`; then notes `landed: <sha> flash reference overhead`, sulphur note, `SENT flash ref overhead: <id>`, `ROWS flash ref overhead: ...`. A miss -> nothing lands; ROWS names it. Nothing on yyz2-d30u08 after 20:40 PST. Hand off by 20:45 PST.

## 20:13 PST 12-13 state (7th compaction)
- Job 7 (t1809-j7, exact land head 4065f4f71152, rc 0, 408 s, load 7.36): voice 16.01 s, sheet 16.28 s, twin 14.64 s.
  All 9 clips equal by sha the clips of 72b95fa855b1 (= scored arms d, ds of tree-13e7d49f9579 and the as-served twin).
  Twin 14.64 against 14.83: the base 232250cdd29c keeps the VAE rows of repeated keyframes (not this change).
- Land branch ttp/t1809-flash-ref-floor-land = origin/ltx-rt 232250cdd29c + 4065f4f71152; CPU tests 76 passed;
  ponytail.json pass on that head. Not pushed yet: RULE-1809 line 6 (VBench) is open on both cells.
- Quad matter (coordinator 20:07 PST): scoring on yyz2-c31u02 ended 20:01 PST (the driver moved the list to
  yyz2-c21u08 itself); reply to Quad cac7b6cb22c91eee; SENT line noted. Nothing more on yyz2-c31u02 / yyz2-d26u08.
  Left there: /mnt/raid/smarton/fasth3-score/runs/1797219369-428245 (77 MB), delete once Quad frees the box.
- yyz2-d30u08: three staged trees removed, ledger 10146 / 10165 / 10171 closed; left /mnt/raid/smarton/fasth3-d30u08/t1809 (ledger 10133).
- Line 6: CPU list `t1809-vb` runs on yyz2-c21u08 (rc file state/runs/7152/t1809-vb.rc; logs $D/vb/logs);
  device first read `t1809-vbd` (list $D/vbd/t1809dev.list, logs $D/vbd/logs) was held at ttp detach's occupancy gate at 20:13 PST.
- Drafts in $D: note-sulphur.tmpl (@SHA@; 1002 chars with the sha: cut 2 more), note-rows.tmpl (@LINE6@), message.draft (@ROWS@, @COMMIT@).
- Next: read line 6 (judge1809.py once CPU rows are in; device rows as a first read). Both cells pass -> land branch,
  fetch, rebase if moved + CPU tests, `ttp push --detach`, then notes `landed:`, sulphur, `SENT flash ref overhead:`, `ROWS flash ref overhead:`.
  A miss -> nothing lands; ROWS names it. Hand off by 20:45 PST.

## 20:16 PST 12-13: exact next steps (for the wake)
D=/home/smarton/fasth3/data/flash-ref-overhead ; R=/home/smarton/fasth3/tt-metal
1. Line 6 rows. Device first read: `python3 $D/vbd/read_dev.py $D/vbd/logs t1809dev` (job t1809-vbd2, started 20:14 PST with
   `ttp detach --step none --idle-ok ... t1809-vbd2 -- fasth3-score --device --list $D/vbd/t1809dev.list`; options go BEFORE the name).
   CPU rows (decide the rule): `cd $R && ttp detach --check tt-project/state/runs/7152/t1809-vb.rc`, then
   `python3 tt-project/t1809/judge1809.py; grep "^| 6\|VERDICT" $D/ROWS-floor.md | cut -c1-250`.
   Bars: three-seed mean imaging_quality arm - as served >= -0.004, motion_smoothness >= -0.001. Coordinator 20:07 PST: a device line
   more than 0.002 clear of its bar stands; one within 0.002 goes to CPU rows (the c21u08 list; if it failed, blx04 within the cap of 4,
   only through fasth3-score, only those clips). Nothing on yyz2-c31u02 / yyz2-d26u08.
2. Both cells pass: `git checkout -q ttp/t1809-flash-ref-floor-land; git fetch origin ltx-rt`; tip moved -> rebase, CPU tests
   (76 passed on 4065f4f71152), say the device job ran on 4065f4f71152; `ttp push --detach`; `ttp push --result <marker> --pushed`.
   Then: `ttp note "landed: <40-char sha> flash reference overhead"`; sulphur: `sed "s/@SHA@/<sha>/" $D/note-sulphur.tmpl` (997 chars)
   through `ttp note --to sulphur`; `ttp note "SENT flash ref overhead: <note id>"`.
   A miss: nothing lands; the ROWS note names it.
3. Either way: the ROWS note from `$D/note-rows.tmpl` (@LINE6@ = the line 6 numbers; with device rows add the header sentence
   'device backend: wide sweeps and first reads; CPU scoring: any line within 0.002 of its bar and every figure on a page against Console').
4. Hand-off: `python3 $D/mk_result.py <status> "<line 6 text>" <landed sha or -> [key=value ...]` writes result.json (set OUT= to the
   new run dir's result.json: never run 7152's from a later run); worktree back on the task branch; `tp-commit --check`.

## 20:45 PST 12-13: landed (run 7179)

- Line 6 (VBench, CPU rows, three-seed means): voice imaging_quality 0.6776 -> 0.6779, motion_smoothness 0.9947 -> 0.9947;
  sheet 0.7837 -> 0.7835, 0.9947 -> 0.9946. Both cells pass; RULE-1809 lines 1-10 all pass.
- Landed on ltx-rt: a3d221d5324c930ca70d96cb47331f9097b49e96 (the floor patch, patch-id 4686dc5ff03b, rebased over
  29d209623da1 and fd342a5f7f68). CPU: 88 passed on that head; `ttp checks` 4 of 4 on yyz2-c21u08; `ttp push` pushed.
- Device job (t1809-j7) ran on 4065f4f71152, the same patch two commits below; none on the rebased head
  (yyz2-d30u08 closed to us at 20:40 PST, yyz2-c21u08 lacks the disk for the reference weights).
- Notes sent: `landed:`, sulphur 11790b219f5e6562, `SENT flash ref overhead`, `ROWS flash ref overhead`.
- Nothing left to do here but the hand-off. Follow-ups are in result.json (set-up rows, pins, unmeasured floor rows,
  sheet-over-voice profile, scoring folder on yyz2-c31u02).
