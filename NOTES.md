# Task 1487: ErosMax two passes, per-clip chroma ramp trim (form pr with a bound)

Run 5513 (12-07 23:38 PST start).

## Done
- Step 1 rule: addendum "2026-12-07 23:45 PST (task 1487, cell ramp-guard ...)" appended to
  /home/smarton/fasth3/private/erosmax-colour/RULE.txt before any clip was opened (bound 0.93-1.00 at frame 8,
  lines G-a to G-e, clips G1 pan ex2 s44/42/43, G2 pan 12-04 render, G3 owl ex1 s44, H hedgehog, stand-ins S1 face
  text and S2 motion text; no face or fast-motion start-picture clip is at hand).

## Where things are
- 1482's reference scripts (read only): tt-project/worktrees/t1482/tt-project/t1482 (ramp1482.py, ramplut1482.py,
  rule1449.py, sat1449.py, motionrows1482.py), commit e75ff0db8240.
- My drivers: tt-project/t1487/ in this worktree. Results: /home/smarton/fasth3/private/erosmax-colour/t1487/.
  Frames (removed after each clip): /home/smarton/fasth3/data/t1487/.

## Next step
- Run tt-project/t1487/guard1487.sh through fasth3-cpu, read crops and difference videos first, then the numbers,
  post `ROWS erosmax-colour ramp-guard`. Miss: no code, hand back with a pick. Pass: step 2 (build).

## State 2026-12-08 00:00 PST (run 5513, after the 3rd compaction)
- Guard job done (rc 0, log state/runs/5513/guard1487.log, "GUARD DONE"). Ledger #8153 on blx04 for /home/smarton/fasth3/data/t1487 (close after rm -rf).
- g_8 per clip: ex2 v1tp s44 0.9969 trim, s42 1.0039 no trim, s43 1.0034 no trim; ex2 v1te s44 0.9914 trim; ex1 v1tf s44 0.9854 trim;
  hedgehog s44 0.9619, s42 0.9544, s43 0.9522 (all trim); fat s44 1.0010 no trim; mot s44 0.9916 trim, s42 0.9547 trim, s43 1.0089 no trim;
  shapes: 10 768x1344 1.0129 no, 10 768x768 0.9981 trim, 5 1344x768 0.9736 trim, 15 1344x768 0.9849 trim, 5 768x1344 1.0049 no, 15 768x768 0.9898 trim.
- Rows: /home/smarton/fasth3/private/erosmax-colour/t1487/<scene>/rows/<name>-{a0,prb}.json; curves <scene>/ramp/<name>.json; shapes/<name>.json.
- Next: write tt-project/t1487/guardtable1487.py (G-a..G-e), look at crops/strips/diff videos first (subagent), post `ROWS erosmax-colour ramp-guard`.
- Build map (Explore subagent): hook in pipeline_minimax_h3.py `_denoise_and_decode` around the `_decode_video` call (about line 3267-3276);
  video is np.uint8 (F, H*3//2, W) planar; the decode streams chunks to on_video_frames (first hand-out frames 0-16, read-only views), so a
  streaming caller needs the trim in a wrapper of on_frames; policy pattern = `vae_tile_overlap` in policy.py (key, table by weights digest);
  job kind via `sol_ref_job_kind(reference_kinds, keyframe_anchors) == "image"`; two-pass = `scheduler is not whole_schedule and refine is not None`
  and LOWRES_UPSCALE_ENV == "learned"; weights `EROS_MAX_V1_TURBO` (policy.py:121); tests: test_policy_minimax_h3.py (~715),
  test_decode_order_minimax_h3.py:157 (drives _denoise_and_decode with stubs). Log with `self._log(f"chroma ramp trim: ...")`.

## 00:10 PST 12-08: guard read done, MISS on G2 -> no code (the rule of 23:45 PST)
- Table: `/home/smarton/fasth3/private/erosmax-colour/t1487/GUARD-TABLE.txt` (python -I tt-project/t1487/guardtable1487.py).
  Verdict line: G1:holds G2:MISS G3:holds S1:holds S2:MISS G-e:holds -> BUILD does not start.
- Look first (stills, difference x16 sheets, /home/smarton/fasth3/data/t1487/look): no new artifact in any clip;
  prb only lowers colour slightly and evenly; frame 0 bit-identical; mp4s not played.
- G2 (v1te ex2 s44, the 12-04 pan render, served recipe): g_8 0.9914, trimmed; colour/own frame 0 at 48 and 120
  goes 0.996 0.986 -> 0.987 0.978 (0.009 and 0.008 farther from 1.0, allowance 0.005). Flicker, luma, copies ok.
- S2 mot-s44 (text stand-in): g_8 0.9916, frame 8 0.952 -> 0.945 (0.007 farther). Others hold or are not trimmed.
- G-e: hedgehog s44/42/43 g_8 0.9619 0.9544 0.9522, prb export sha = task 1482's pr export.
- My pick for the coordinator: prb with the bound 0.93 <= g_8 < 0.990 (trim only when the clip's own rise at
  frame 8 is outside the 0.99-1.01 line). By the rows at hand G2 (0.9914), v1tp s44 (0.9969), mot-s44 (0.9916)
  stay as served; owl (0.9854), mot-s42 (0.9547), hedgehog stay trimmed and hold. Caveats: a line changed after the
  clips were opened (needs a new dated addendum and a fresh clip); thin margin G2 0.9914 / owl 0.9854; hedgehog
  15 s 768x768 (0.9898) still trimmed and moves 0.010 farther at 24-120 on decoded frames.
- Not built: build, cpu-tests, device-on-off, unchanged-cells, checks, push, sulphur-note.
- Left in this run: ROWS notes, frame0-read (step 5, CPU, capped), clean-up (keep look sheets in X/look, rm
  /home/smarton/fasth3/data/t1487, close ledger 8153), tp-commit --check, result.json (hand back with the pick).

## 00:25 PST 12-08: ROWS notes posted, frame0-read done, clean-up done
- ROWS erosmax-colour ramp-guard posted in 3 parts (texts: tmp/rows1-3.txt, not tracked).
- frame0-read (subagent, CPU): mp4 frame 0 / start picture s44 1.052, s42 1.051, s43 1.049. Not the measure or
  the export (both BT.601 limited; the picture through the same x264 export +0.1 %). Frame 0 is generated, not held:
  final latent frame 0 against the picture's condition rows: spread ratio 1.019, correlation 0.996; hand-off before
  the refine 1.000 -> the refine adds about 2 % in the latent. VAE round trip share: not measured. Raw yuv gone.
  Files: /home/smarton/fasth3/private/erosmax-colour/t1487/frame0/ (frame0.py, frame0.json, arms.py, arms.json).
- Look sheets kept: /home/smarton/fasth3/private/erosmax-colour/t1487/look/ (49 files).
- /home/smarton/fasth3/data/t1487 removed, ledger 8153 closed. Obligation o569 progress recorded.
- Next: result.json (hand back with the pick; follow-up `continue:` for the build once the coordinator decides).

## Hand-off check send-back (00:30 PST 12-08): driver names and comments
- The hand-off check's scan named duplicate function names and two dated comment lines in the drivers.
- Fixed: guard1487.sh `clip` -> `guard_clip`; ramp1487.py `trim` -> `ramp_trim`, `decode` -> `decode_frames`;
  guardtable1487.py `row` -> `rows_json`, `clip` -> `clip_lines`; the head comments of the three state the rule.
- Checked: guardtable1487.py prints GUARD-TABLE.txt byte for byte; ramp1487.py info on the hedgehog s44 clip gives
  g_8 0.9619 as before.
- Stay: rule1449.py and sat1449.py are byte-identical copies of task 1482's measuring scripts (cmp), kept so the
  rows match 1482's; the numbers in the drivers are the rule's frames, boxes and thresholds.
- Next step: write result.json again (scan_fixed, scan_stays, new head) and stop. No build, device job or push.

## 00:40 PST 12-08 (run 5524): coordinator's decision of 00:27 PST, addenda, prc guard table
- Decision: form kept with the dead band (trim only for 0.93 <= g_8 < 0.990; outside: export byte for byte as
  served). Before any code: addendum, one fresh-clip blx04 job, picture-referenced measure, ROWS ramp-confirm.
- RULE.txt (/home/smarton/fasth3/private/erosmax-colour/RULE.txt) has two new addenda, earlier text unchanged:
  00:2x PST (form prc, cell, P1-P4) and 00:33 PST (fresh clips F1 face s44, F2 tracking s44, F3 hedgehog s45; lines
  for should-hold and really-changes clips; shapes line; picture-referenced read). F1's two static windows must be
  named in RULE.txt before its clip is opened.
- prc guard table (CPU, guard clips; /home/smarton/fasth3/private/erosmax-colour/t1487/prc/GUARD-TABLE.txt): all
  groups hold. g_8: ex2 v1tp s44 0.9969 / s42 1.0039 / s43 1.0034 no trim; v1te ex2 s44 0.9914 no trim; owl 0.9854
  trim holds; srv-fat 1.0010 no trim; srv-mot s44 0.9916 no trim, s42 0.9547 trim holds, s43 1.0089 no trim;
  hedgehog s44/42/43 0.9619 0.9544 0.9522, export sha equal to task 1482's pr export.
- Shapes (hedgehog s44): 15 s 768x768 g_8 0.9898 trims and sits 0.010 farther at 24/48/120 (line 0.005): MISS of the
  shapes line -> the first landing covers 10 s 1344x768 start-picture requests only. 15 s 1344x768 and 5 s 1344x768
  hold; portrait and square 10 s and 5 s portrait are outside the bound (no trim).
- Drivers changed: ramp1487.py (HI 0.990), guard1487.sh (GUARD_X root, skip done), guardtable1487.py (GUARD_X).
- Data folder /home/smarton/fasth3/data/t1487 (ledger 8154) is back in use for the confirm job.
- Next step: the confirm job (b): stage /home/smarton/fasth3/data/t1487 (tree of origin/ltx-rt 9ef37adb150f by
  git archive, reflink dit_cache/jit from /home/smarton/fasth3/data/t1482, frames {ex4,fa,tr}-first.png, cases.json),
  copies of task 1482's drivers (worktrees/t1482/tt-project/t1482: drive_t1482.py, run1482.sh, chain1482.sh,
  probe1482.sh, blx04-submit.sh, spec-ja.txt) with names changed and cases fa/tr added, CPU collect proof, lint,
  gates, one 600 s preemptable job through chain_job under ttp detach --idle-ok. Then read (play pairs first), the
  picture-referenced measure (c), ROWS erosmax-colour ramp-confirm, then build only if the fresh clips hold.

## 00:48 PST 12-08 (run 5524): the confirm job ran

- Coordinator update of 00:32 PST: form kept with the dead band (trim only for 0.93 <= g_8 < 0.990). Steps: (a) rule
  addendum, (b) one blx04 job with fresh clips, read as served against trimmed with the played pair, (c) the
  picture-referenced measure on the same frames, ROWS note `erosmax-colour ramp-confirm`, build only if the fresh
  clips hold.
- (a) done: RULE.txt holds the addenda of 00:33 PST and "00:47 PST" (really written 00:43 PST by the file's clock,
  before the submit of 00:44 PST; a time-correction line under it says so). Windows, flicker measure, played-pair
  read and the exact picture-referenced form are in it.
- (b) job: prep1487.sh staged /home/smarton/fasth3/data/t1487 (ledger #8154, #8155). Collect proof
  `test_t1487[NOTSET-4x8]` (/tmp/t1487-collect.log). Chain `confirm` (chain1487.sh + blx04-submit.sh +
  spec-confirm.txt) launched with ttp detach; blx04 broker job 013 submitted 00:44:12 PST, ended 00:46:43 PST,
  completed exit 0. Clips (lossless frames + record) in /home/smarton/fasth3/data/t1487/out/v1th/:
  v1th-fas-10-f8-2p-s44 (F1 face), v1th-mos-10-f8-2p-s44 (F2 tracking), v1th-ex4s-10-f8-2p-s45 (F3 hedgehog).
- Next: the reader (confirm1487.py): .yuv -> as served / prc frames -> rule1449 post (raw export, rows) -> window
  flickers, played-pair video and frame sheets (read FIRST), then numbers; (c) picture-referenced rows; ROWS note;
  then build or hand the rows back.

## 01:00 PST 12-08 (run 5524): the reader of the fresh clips

- Reader: `tt-project/t1487/confirm1487.py` (frames | read) and `confirm1487.sh` (the three clips). Launched detached
  as `read1487` through fasth3-cpu about 00:54 PST; log `$TTP_RUN_DIR/read1487.log`, rc `read1487.rc`.
  Outputs: `/home/smarton/fasth3/private/erosmax-colour/t1487/confirm/{fa,ex4s45,mo}/` (rows/, clips/ with the
  played pairs, their sheets and crops, `read-<name>.txt` and `.json`).
- F1 face `v1th-fas-10-f8-2p-s44`: g_8 0.9877 (trim); picture-referenced g_8 0.9477. Raw export, colour against the
  start picture at 0 2 4 8 24 48 120: as served 1.042 1.053 1.051 1.050 1.051 1.047 1.049; prc 1.042 1.045 1.043
  1.040 1.040 1.035 1.038; picture-referenced 0.998 1.002 1.001 0.998 0.998 0.993 0.996. The numeric lines of F1
  print ok for both; the played pair is still to be read (rule: play first, then numbers decide).
- F3 hedgehog seed 45 `v1th-ex4s-10-f8-2p-s45`: g_8 0.9510 (trim); picture-referenced g_8 0.9064 (trim).
- F2 tracking `v1th-mos-10-f8-2p-s44`: not read yet. Walker crop windows for its 1 x crops, if it is trimmed:
  `head=480,150,192,192 jacket=400,500,192,192` (rerun `confirm1487.py read <X>/mo <name> motion <pic> <out> <windows>`).
- Next: when `read1487.rc` holds 0, view `clips/<name>-prb-played-pair-sheet{0,1,2}.png` and `-crops.png` per trimmed
  clip first, then `read-<name>.txt`; verdict per clip (F1/F3: G-a..G-d + C-1 by eye; F2: C-1..C-4); post the note
  ROWS erosmax-colour ramp-confirm (3 parts under 1,100 characters) with the picture-referenced rows; then build only
  if every fresh clip holds (cell: ErosMax v1t two passes, start picture, 10 s 1344x768; key
  MINIMAX_H3_CHROMA_RAMP_TRIM), else hand the rows back with no code.

## 00:59 PST 12-08 (run 5524, after the 7th compaction): state of the confirm read

- F1 face `v1th-fas-10-f8-2p-s44`: g_8 0.9877, trimmed. Numeric lines G-a to G-d ok for prc; the picture-referenced
  measure ok too. Played pair viewed (sheet0 frames 0-7, 1x crops of wall and curtain): the 8x difference panel is
  near black on the static regions; no colour step, no dither or banding pattern, no hue change. C-1 holds by eye.
- F3 hedgehog seed 45 `v1th-ex4s-10-f8-2p-s45`: g_8 0.9510, trimmed. G-a to G-d ok (rows in `read-<name>.txt`).
  Played pair viewed (sheet0, 1x crops of sign and leaves): difference panel near black on sign, leaves and ground,
  a faint outline on the hedgehog and on the saturated green poster at 8x; nothing at 1x. C-1 holds by eye.
- F2 tracking `v1th-mos-10-f8-2p-s44`: trimmed (a prb export exists); its read was still running at 00:59 PST
  (`$TTP_RUN_DIR/read1487.rc` absent). Colour against the start picture at 0 2 4 8 24 48 120: as served
  1.072 1.096 1.093 1.040 1.103 1.532 2.431, prc 1.072 1.070 1.067 1.015 1.075 1.492 2.365, picture-referenced
  0.994 0.994 0.990 0.941 0.996 1.386 2.200 (the scene changes, so later frames are not a colour-hold read).
- Next: F2's lines C-1 to C-4 (`X/mo/read-v1th-mos-10-f8-2p-s44.txt`, sheet0 and crops with head and jacket
  windows), the verdict per clip, the note `ROWS erosmax-colour ramp-confirm`, then the build only if all three hold.
- No build code written yet. Build design: NOTES section of 01:00 PST and the summary in the run's transcript.

## 01:06 PST 12-08 (run 5524, 8th compaction): confirm read finished, all three fresh clips hold; hand-off before the build

Done in this run (steps (a), (b), (c) of the coordinator's update of 00:32 PST):
- blx04 job 013 (600 s, preemptable) rendered three fresh ErosMax two-pass start-picture clips, seed 44/45, 10 s 1344x768.
  Read by `tt-project/t1487/confirm1487.sh` (rows on the raw export: x264 veryfast crf 17 through task 1482's rule1449
  post). Outputs under `/home/smarton/fasth3/private/erosmax-colour/t1487/confirm/{fa,ex4s45,mo}/` (`read-<name>.txt`,
  `clips/<name>-prb-played-pair.mp4`, sheets, crops).
- F1 face `v1th-fas-10-f8-2p-s44` (g_8 0.9877): colour / own frame 0 at 2 4 8 24 48 120 as served
  1.010 1.009 1.008 1.009 1.005 1.007, trimmed 1.003 1.001 0.998 0.998 0.994 0.996; flicker wall -0.7 %, curtain -1.0 %;
  luma moved 0.002; near-copy frames [28, 33, 125] in both. G-a to G-d hold; played pair: no new artifact.
- F3 hedgehog seed 45 `v1th-ex4s-10-f8-2p-s45` (g_8 0.9510): as served 1.032 1.039 1.046 1.044 1.053 1.054, trimmed
  0.997 0.998 0.998 0.992 1.000 1.002; flicker sign +0.4 %, leaves +0.1 %; luma 0.006; no near-copy frame. G-a to G-d
  hold; played pair: 8x difference near black on sign, leaves and ground, nothing at 1x.
- F2 tracking shot `v1th-mos-10-f8-2p-s44` (g_8 0.9728, colour really changes in frames 1-8, so lines C-1 to C-4):
  C-2 frame flicker 22.2731 -> 22.2728; C-3 luma moved 0.005; C-4 colour at 24 48 120 = 0.973 of as served (bound 0.93);
  C-1 by eye on sheet0 (frames 0-7, 8x difference near black over the whole frame). Holds. Cost on this class: at frame 8
  as served is 0.971 of frame 0 and trimmed 0.947. The reader prints "G-a MISS" for this clip: not a line of its class.
  The 1x crops of head and jacket: `crops1487` failed (rc 127, relative path to fasth3-cpu); rerun as `crops1487b`.
- Picture-referenced measure (c), measure only: frame 0 sits 4.2 % (F1), 5.0 % (F3), 7.2 % (F2) above the start picture;
  gains 0.9477, 0.9064, 0.9055 (two of three next to the 0.90 bound); colour against the picture then 0.99-1.00 on F1/F3.
- Note "ROWS erosmax-colour ramp-confirm" posted in 3 parts (texts in `tmp/rows{1,2,3}.txt`).
- RULE.txt label slip: the addendum headed "00:47 PST" was written 00:43 PST, before the 00:44 PST submit (correction
  line appended 00:45 PST; told in the ROWS note).

Verdict: the build may start. No code is written yet.

Build design (one commit from origin/ltx-rt 9ef37adb150f, the cell is 10 s 1344x768 only):
- `models/tt_dit/pipelines/minimax_h3/policy.py`: `CHROMA_RAMP_TRIM_ENV = "MINIMAX_H3_CHROMA_RAMP_TRIM"`; cell table
  `{EROS_MAX_V1_TURBO: ((10, 1344, 768),)}`; gain bound 0.93 <= g_8 < 0.990; a policy function after the pattern of
  `vae_tile_overlap` (env "0" -> off; two passes; `sol_ref_job_kind(reference_kinds, keyframe_anchors) == "image"`;
  `(video_latent_num_frames(get_num_frames(s)), w, h)` equals the job). The math of `tt-project/t1487/ramp1487.py`
  (`bayer`, `mag`, `curve`, the 16x256 table per gain) goes there or in a small module beside it.
- `pipeline_minimax_h3.py`, `_denoise_and_decode` at the `_decode_video` call (~3257-3277): two passes means
  `refine is not None and os.environ.get(LOWRES_UPSCALE_ENV) == "learned"` (`refine` is set to None for warm-up and
  for a first pass that does not run, ~3176); weights from `self._tile_overlap_weights()`; height and width = latent
  dims x `self.vae_config.spatial_compression_ratio`. Wrap `on_video_frames`: the first hand-out holds frames 0-16
  (needs >= 9, else no trim with a log line); compute the curve and g_8 there; outside the bound one `self._log` line
  and nothing changes. Each hand-out is a read-only view of the one output buffer (`StreamingClipAssembly._hand_out`,
  `models/tt_dit/models/vae/minimax_h3/temporal_minimax_h3.py` 192-283) and handed-out frames are never read back
  (the cross-fade uses the saved tail), so the wrapper may set `frames.flags.writeable = True`, trim in place by the
  absolute frame index (frame 0 stays, frames 1-8 gain 1/m_k, later 1/m_8), set it read-only again and pass it on;
  the returned video is then the trimmed buffer too. With no callback: the same on the returned video. The frames
  the assembly never hands out (the padding tail) are cut off before the return: check where, so the returned video
  and the handed-out frames are equal.
- Tests that fail on base: the policy cells and the off key in `tests/models/minimax_h3/test_policy_minimax_h3.py`
  (pattern at line 714); in `test_decode_order_minimax_h3.py` a stub `decode_video` that returns a synthetic clip with a
  chroma ramp and calls `on_frames` (handed-out frames and returned video trimmed and equal, frame 0 and luma
  untouched; key "0", a clip outside the bound, and a job outside the cell byte-identical).

Exact next step: write that commit; then the device on/off job on the exact head (pattern: `prep1487.sh` with
`HEAD.sha`, `blx04-submit.sh`, `chain1487.sh`, a spec like `spec-confirm.txt`; lines P3/P4 of RULE.txt), checks with
`--target origin/ltx-rt`, the ponytail review, the land branch and `ttp push --detach`, the landed note, the note to
sulphur. Ledger entries 8154 and 8155 on blx04 keep `/home/smarton/fasth3/data/t1487` (the job tree, dit_cache, jit).

## 01:09 PST 12-08 (run 5524): handed off `waiting` on crops1487b; what the next run does

A `done` hand-off with open cells is refused, so run 5524 ends `waiting` on its own detached read `crops1487b`
(rc file `tt-project/state/runs/5524/crops1487b.rc`). The next run, in order:
1. View `/home/smarton/fasth3/private/erosmax-colour/t1487/confirm/mo/clips/v1th-mos-10-f8-2p-s44-prb-played-pair-crops.png`
   (head and jacket of the tracking shot at 1x): completes line C-1 for F2. A new artifact there: no code, rows to the
   coordinator. (If the file is missing: `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu bash
   tt-project/t1487/confirm1487.sh head=480,150,192,192 jacket=400,500,192,192`, absolute path to fasth3-cpu.)
2. The build of the section above, the CPU tests that fail on base, the device on/off job (P3/P4), checks, ponytail
   review, land branch, push, landed note, note to sulphur, `ttp obligation receipt o569`.
The user's chat got the state of 01:10 PST through result.json `message` of run 5524 (rows of the three clips, the two
small misses, the 10 s 1344x768 limit, frame 0 above the picture, the label slip).
Follow-ups to name in the final hand-off: the default-on change (cell ErosMax v1t two-pass start-picture requests at
10 s 1344x768; setting MINIMAX_H3_CHROMA_RAMP_TRIM default on with the bound 0.93-0.990; off switch
MINIMAX_H3_CHROMA_RAMP_TRIM=0); other lengths and shapes (5 s, 15 s, portrait, square) with their own pass lines on
three seeds; the picture-referenced form (frame 0 sits 4.2 %, 5.0 %, 7.2 % above the start picture; gains 0.906 on two
of three clips next to the 0.90 bound, so it needs its own bound first).
Ledger 8154 (ends 06:27 PST) and 8155 (about 12:50 PST) on blx04 keep `/home/smarton/fasth3/data/t1487`: extend one if
the work runs longer; remove the folder and close both at the end.

## 01:35 PST 12-08 (run 5537): the build is committed (a2e43888e430), CPU tests done; next the device on/off job

- Code commit: a2e43888e430393cce722967cad5f6270ae569fb on this branch, from origin/ltx-rt 9ef37adb150f (local ref;
  GitHub fetch from blx04 is refused, publickey). 321 added lines under models/ (under the 400 line).
  Files: `policy.py` (`CHROMA_RAMP_TRIM_ENV`, table `CHROMA_RAMP_TRIM`, band `CHROMA_RAMP_TRIM_GAINS`, `chroma_ramp_trim`),
  new `chroma_ramp.py` (`ChromaRampTrim`, the decode's `on_frames` ahead of the request's own, in place on a writable
  view of the handed-out frames), `pipeline_minimax_h3.py` (`_decode_on_frames`, used at the `_decode_video` call in
  `_denoise_and_decode`), tests in `test_decode_order_minimax_h3.py` and `test_policy_minimax_h3.py`.
  Cell: weights `EROS_MAX_V1_TURBO` (header digest, `_tile_overlap_weights()`), job kind "image", both passes ran as
  (8 forwards at 896x512, 3 refines), `MINIMAX_H3_LOWRES_UPSCALE=learned`, 10 s 1344x768, yuv420 output. Anything else
  gets the request's own `on_frames` object. Off: `MINIMAX_H3_CHROMA_RAMP_TRIM=0`.
  Reused: `sol_ref_job_kind`, `_tile_overlap_weights`, `refine_steps`, the cell pattern of `vae_tile_overlap`.
- The commit was made with `SKIP=check-models-do-not-import-tests`: that pre-commit hook fails on
  `models/tt_dit/tools/diffvae_bench.py:756`, a file of ltx-rt itself (978935ae2fce), not of this change (LTX stop: not
  mine to fix). Every other hook passed.
- CPU tests: `scratch/pytest1487.sh <tree> <pytest args>` (python_env against the build of
  `tt-project/worktrees/t1140-land`; plain python_env lacks `ttnn.comparison`). Head: both files, 190 passed in 46 s.
  Base 9ef37adb150f with the head's two test files (temp worktree, removed): `scratch/pytest1487.sh <base>
  test_decode_order...::test_a_listed_two_pass_start_picture_clip_is_held_at_the_colour_of_its_first_frame
  test_policy...::test_chroma_ramp_trim_is_only_for_the_listed_two_pass_start_picture_job` -> `ImportError: cannot
  import name 'CHROMA_RAMP_TRIM_ENV' from 'models.tt_dit.pipelines.minimax_h3.policy'`, 1 error in 0.35 s.
- Byte check (`scratch/eq1487.py`, one-off, not in the tree): `ChromaRampTrim` fed (0-17), (17-81), (81-243) of each
  stored raw clip of the confirm job (`/home/smarton/fasth3/data/t1487/out/v1th/*.yuv`, 243 frames) equals
  `ramp1487.py` `ramp_trim` byte for byte: ex4s s45 g8 0.9510, fas s44 g8 0.9877, mos s44 g8 0.9728, all changed.
- Exact next step: the device on/off job on head a2e43888e430 (RULE.txt P3/P4): one 600 s preemptable blx04 broker job,
  hedgehog ex4 seed 44, key on and off from the same noise, off == base bytes, one ErosMax fast stream clip and one
  served 8-step HyperFlow clip == base bytes; then `ttp checks --target origin/ltx-rt`, ponytail review (opus), land
  branch, `ttp push --detach` (GitHub refused: wait on a `git ls-remote` probe), landed note, sulphur note, receipt o569.

## 01:45 PST 12-08 (run 5537, after the 4th compaction): device plan

- No base render of the P3/P4 clips exists: task 1482's stored clips are on fa1194d1e2ca, which is not the base
  (9ef37adb150f). So base twins are rendered too.
- One 600 s job cannot hold four pipeline loads (head and base, ErosMax and HyperFlow; a load is 56-94 s, a cold
  clip 32 s). The chain is four jobs in a row, one in blx04's line at a time, each `TIMEOUT=600`:
  1. head ErosMax, label `v1tl` (`job/LAND.sha` = a2e43888e430): `ex4s-10-f8-2p-s44` (key on), the same with the
     new off arm `2o` (`MINIMAX_H3_CHROMA_RAMP_TRIM=0`), a warm on repeat for seconds, `ex4fl-10-f3r1-2e-s44`.
  2. base ErosMax, label `v1th` (`job/HEAD.sha` = 9ef37adb150f): `ex4s-10-f8-2p-s44`, `ex4fl-10-f3r1-2e-s44`.
  3., 4. HyperFlow 8 steps head and base: task 1482's `runhf1482.sh` + `tt-project/t1429/drive_t1429.py`
     (branch `ttp/t1482-erosmax-two-passes-colour-gain-over-the-`), case `mos-n243-S-t-s44`; load 94 s there.
- Reads after the jobs: off == base bytes; on == `ramp1487.ramp_trim(off)` bytes; fast clip and HyperFlow clip
  head == base bytes; P3 b-d rows from the raw exports.
- In parallel: `ttp checks --target origin/ltx-rt`, the opus ponytail lane, `ttp slop --diff 9ef37adb150f..a2e43888e430`.

## 01:52 PST 12-08 (run 5537): device chain launched, checks and review done; waiting on the chain and its read

Done in this run:
- Land head: branch `ttp/t1487-land`, worktree `tt-project/worktrees/t1487-land`, commit
  15bb9b9ec9601964cb74102a7e5b4be672dc876e = origin/ltx-rt 9ef37adb150f + cherry-pick of a2e43888e430 (same files
  under models/; 321 added lines).
- `ttp checks --target origin/ltx-rt --worktree .../t1487-land`: 4 checks passed on 15bb9b9ec960, the 2 added tests
  rerun 5 times each all passed (`state/runs/5537/checks.log`).
- Ponytail lane (fresh opus subagent, spec + commit message + diff only): verdict pass, no block
  (`state/runs/5537/ponytail.json`). Notes, not blocking: the dither matrix is built the long way (3 lines could go);
  the in-place edit leans on the assembly never rewriting a handed-out frame, with no test pinning that; six
  other-job cases in the decode-order test repeat the policy test; a trimmed clip writes no log line.
- `ttp slop --diff 9ef37adb150f..15bb9b9ec960`: rc 0, advisory line `models: magic +26, long functions +1`.
- Device chain `dev1487` (drivers commit 0aca3f84e20c; `tt-project/t1487/chain1487d.sh`, specs `spec-j1..j4.txt`,
  `prepland1487.sh`, `armenv1487.py`, `runhf1487.sh`), launched 01:47 PST, first broker job 034:
  j1 head `v1tl`: `ex4s-10-f8-2p-s44-w` (cold), `...2p-s44` (key on), `...2o-s44` (key off, new arm),
  `...2p-s44-w2`, `...2o-s44-w2`, `ex4fl-10-f3r1-2e-s44` -> `data/t1487/out/v1tl/`;
  j2 base `v1th`: `...2p-s44-w`, `...2p-s44`, `ex4fl-10-f3r1-2e-s44` -> `data/t1487/out/v1th/`;
  j3 head `hffml`, j4 base `hffmh`: `mos-n243-S-t-s44` -> `data/t1487/hf/out/<label>/`.
  One rc line per job in `tt-project/t1487/dev1487.results`; a job that exits 7 is submitted once more.
- Read `read1487d` (detached, waits for the chain's rc file, then `fasth3-cpu bash tt-project/t1487/read1487d.sh`):
  lines in `/home/smarton/fasth3/private/erosmax-colour/t1487/device/read.txt` and in
  `state/runs/5537/read1487d.log`: P3a bytes (key off against base), key on against `ramp_trim` of key off, luma
  planes, frame 1, seconds on and off, P4 bytes (fast stream clip, HyperFlow clip), then rule1449's table and
  motion lines for key off = as served against key on (C0 chroma / own frame 0, C2 luma, C3 fur, C4 flicker,
  C5 head dip, C6 background kept, C7 seconds, near-copy frames).
- GitHub from blx04 at 01:51 PST: still refused (`git ls-remote origin` rc 128).

Exact next step (next run):
1. `cat /home/smarton/fasth3/private/erosmax-colour/t1487/device/read.txt` and `tt-project/t1487/dev1487.results`;
   a failed job: its last 20 log lines and first error line before any cause. Judge RULE.txt P3 a-d and P4.
2. All pass: from `tt-project/worktrees/t1487-land`: `ttp push --detach` (add `--land` if refused for no landing
   step). GitHub refused: hand off `waiting`, wake tier light, probe
   `cd /home/smarton/fasth3/tt-metal && timeout 25 git ls-remote origin refs/heads/ltx-rt >/dev/null 2>&1`
   (exit 1 when refused), `on_pass_cmd` the push script.
   A miss on P3 a-c or P4: no landing; the rows go to the coordinator with my pick. A miss on P3 d only: report
   the seconds, the coordinator decides.
3. After the push: `ttp note "landed: <sha> ..."`, the note to sulphur (commit, key `MINIMAX_H3_CHROMA_RAMP_TRIM`,
   off value 0, the cell, the rows), `ttp obligation receipt o569 "<evidence>"`, `ttp push --own --detach` for this
   branch, remove `/home/smarton/fasth3/data/t1487` and close ledger entries 8154 and 8155, remove the land
   worktree, `tp-commit --check`, result.json with `message`, `cells`, `self_check`, `followups`.

### For the final hand-off (so the next run need not re-derive it)
- self_check: on base 9ef37adb150f with the head's two test files copied in, `scratch/pytest1487.sh <base tree>
  models/tt_dit/tests/models/minimax_h3/test_decode_order_minimax_h3.py::test_a_listed_two_pass_start_picture_clip_is_held_at_the_colour_of_its_first_frame
  models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py::test_chroma_ramp_trim_is_only_for_the_listed_two_pass_start_picture_job`
  fails (ImportError of `CHROMA_RAMP_TRIM_ENV`, 1 error in 0.35 s); on the head both files pass (190 passed, 46.4 s).
  The code commit was made with `SKIP=check-models-do-not-import-tests`: that hook fails on ltx-rt's own
  `models/tt_dit/tools/diffvae_bench.py:756` (an LTX tool, under the LTX stop), every other hook passed.
- Reused: `sol_ref_job_kind`, `_tile_overlap_weights`, `refine_steps`, the cell pattern of `vae_tile_overlap`.
- Deviation to name: four device jobs in a row instead of the spec's one 600 s job (four pipeline loads; no base
  renders of these clips existed, task 1482's are on fa1194d1e2ca; the 600 s rule asks for one config per job).
- cells: ramp-guard, frame0-read, rule-addendum, ramp-confirm, picture-ref-read (run 5524), build, cpu-tests,
  checks (this run), device-on-off, unchanged-cells (chain dev1487), push, sulphur-note (open).
- followups to name: (1) the default-on change: cell ErosMax v1t two-pass start-picture requests at 10 s 1344x768,
  setting MINIMAX_H3_CHROMA_RAMP_TRIM default on with the bound 0.93-0.990, off switch MINIMAX_H3_CHROMA_RAMP_TRIM=0;
  (2) other lengths and shapes (5 s, 15 s, portrait, square) with their own pass lines on three seeds; (3) the
  picture-referenced form (frame 0 sits 4.2 %, 5.0 %, 7.2 % above the start picture; gains 0.906 on two of three
  clips next to the 0.90 bound; needs its own bound first); (4) from the review: one log line with the gain when a
  clip is trimmed, and a test pinning that the assembly never rewrites a handed-out frame.
- The hand-off's `message` is the chat answer for the user: PST times, clickable links, no AI tag.

## Run 5547 (02:10-02:35 PST 12-08): form p0c built as the second commit

Order: the spec's `## Update` of 02:10 PST (coordinator): build p0c now on land head 15bb9b9ec960, on its own
branch; each commit lands alone; first commit pushed when its device rows pass and GitHub answers; p0c pushed only
after the first is on origin/ltx-rt and after its own CPU tests, `ttp checks` and one 600 s blx04 job on its head.

- Branch `ttp/t1487-p0c`, worktree `tt-project/worktrees/t1487-p0c`, head **422d7503bfd1** = 15bb9b9ec960 + one
  commit, 141 added lines (442 against origin/ltx-rt until the first commit is there; the spec has the
  `why this size:` line). Committed with `SKIP=check-models-do-not-import-tests` (ltx-rt's own
  `models/tt_dit/tools/diffvae_bench.py:756` fails that hook).
- What it does: `policy.CHROMA_PICTURE_REF_ENV` (`MINIMAX_H3_CHROMA_PICTURE_REF`, off at 0),
  `CHROMA_PICTURE_REF_GAINS = (0.90, 0.990)`, `chroma_picture_ref(env)`. The fl2va path passes `keyframes[0]`
  (PIL RGB at clip size) as `start_picture` through `_denoise_and_decode` to `_decode_on_frames`, which gives it to
  `ChromaRampTrim` only for a listed job with the key not 0. `chroma_ramp._picture_magnitude` reads the picture's
  chroma as the decode writes it (BT.601 limited, 2x2 block means, 8 px chroma border). Gain of frame k = g_0 x g_k,
  frame 0 too, in the one table per frame (one rounding, same dither). Outside 0.90 <= g_0 < 0.990: as the first
  commit, log `chroma ramp trim: picture gain X is outside 0.9 to 0.99; left out`. The ramp's band-miss log now
  ends `; ramp kept` (was `; as decoded`).
- CPU tests on 422d7503bfd1 (same files before the hook's isort move): `scratch/pytest1487.sh <p0c tree>` both
  files: 191 passed in 35.8 s. The colour test covers: picture gain on a ramp clip (held at 0.95 within 0.005 on
  every frame), the gain alone on a flat clip (bytes equal an independent scale), identity at 1.0 and 0.85 with the
  log line, the off key (bytes equal the first commit's), and jobs outside the cell with the picture passed while
  `chroma_picture_ref` and `ChromaRampTrim` are replaced by a raise (never reached).
- Stored-clip check (`scratch/eqp0c1487.py`, needs `git show fasth3-opt:tt-project/t1494/p0c1494.py >
  scratch/p0c1494.py`): key-off clip of j1 (`v1tl-ex4s-10-f8-2o-s44.yuv`) + `ex4-first.png`: bytes equal
  p0c1494.py's `apply` for the same gains, luma equal, no log; g_8 0.9561, g_0 in-tree 0.9487 against p0c1494's
  0.9519 (ffmpeg maps the picture with a sharper chroma filter than the decode's 2x2 mean). On/picture (in-tree
  measure) at frames 0,1,2,4,8,24,120: 1.0004 0.9974 1.0019 0.9992 0.9999 0.9986 1.0165.
- Picture measure on the five start pictures (`scratch/picmag1487.py`), in-tree over the rule's ffmpeg one:
  ex4 0.9966, fa 0.9989, mo 1.0006, ex1 0.9971, ex2 0.9982. So rule rows read with task 1494's tools will show
  frame 0 up to 0.35 % under 1.000.
- `ttp slop --diff 15bb9b9ec960..422d7503bfd1`: advisory `models: magic +15`.
- Running at 02:35 PST: `ttp checks --target origin/ltx-rt --worktree .../t1487-p0c` detached
  (`state/runs/5547/checks1487p.log|.rc`); ponytail review of the p0c commit (`state/runs/5547/ponytail.json`).
- Device chain dev1487: j1 (job 034) rc 0 02:01 PST, j2 (job 039) rc 0 02:19 PST, j3 (job 044) in line, j4 after.

### Exact next step
1. When `dev1487` ends: read `/home/smarton/fasth3/private/erosmax-colour/t1487/device/read.txt`, judge P3 a-d, P4.
   Pass: `ttp push --detach` from `tt-project/worktrees/t1487-land` (GitHub refused at 01:51 PST: then wait on
   `timeout 25 git ls-remote origin refs/heads/ltx-rt`). Miss: no landing, stop p0c too, rows to the coordinator.
2. p0c device job (one, 600 s, preemptable, after the chain): head 422d7503bfd1, hedgehog ex4 seed 44, 10 s
   1344x768, two passes, key on and off, same noise. Off == j1's key-on clip (`v1tl-ex4s-10-f8-2p-s44.yuv`) byte
   for byte. On: rows P-1..P-6 on the raw export and on an export with frame 0 replaced by the picture (emulation of
   serving's pin). Then the `ROWS erosmax-colour picture-ref build` note, VBench through fasth3-score if a route is
   up, rebase onto origin/ltx-rt after the first landing, push, landed note, sulphur note with both keys.

## Run 5547, state at 02:36 PST 12-08 (supersedes the "Exact next step" above)

- Second commit (form p0c) head is now **1e107b01c3ec** (`ttp/t1487-p0c`, worktree `tt-project/worktrees/t1487-p0c`,
  parent 15bb9b9ec960): 422d7503bfd1 amended with three comment/docstring lines the review named. 191 CPU tests of the
  two test files pass on it (45 s). Ponytail review: pass, no findings, `state/runs/5547/ponytail.json` names
  1e107b01c3ec (a later run needs its own ponytail.json only while the head is over 400 added lines against
  origin/ltx-rt, i.e. until the first commit is there).
- `ttp checks --target origin/ltx-rt --worktree .../t1487-p0c` on 1e107b01c3ec: detached as `checks1487q`
  (`state/runs/5547/checks1487q.rc`, `.log`); it waited on the host's load when last read.
- First chain `dev1487`: j1 (034), j2 (039), j3 (044) exit 0; j4 in line at 02:32 PST. `read1487d`
  (`state/runs/5537/read1487d.rc`) then writes `/home/smarton/fasth3/private/erosmax-colour/t1487/device/read.txt`.
- Second commit's device job: staged by `tt-project/t1487/prepp0c1487.sh` (tree
  `/home/smarton/fasth3/data/t1487/tree-1e107b01c3ec`, `job/run1487p.sh`, `job/drive_t1487p.py`: label `v1tp`, arm
  `2q` = arm 2p with `MINIMAX_H3_CHROMA_PICTURE_REF=0`); `run1487p.sh v1tp check <plan>` passed on CPU. Chain
  `p0c1487` (`tt-project/t1487/chain1487p.sh`, `spec-p1.txt`, detached, `state/runs/5547/p0c1487.rc`) waits for
  `tt-project/t1487/dev1487.done`, then submits the one 600 s preemptable job. Outputs:
  `/home/smarton/fasth3/data/t1487/out/v1tp/v1tp-ex4s-10-f8-2p-s44.yuv` (picture gain on), `...-2q-s44.yuv` (off),
  `-w`, `-w2` twins, `run.log`, `renders.jsonl` (field `chroma_log`).

### Exact next step
1. First commit: when `read1487d.rc` exists, read `.../t1487/device/read.txt` (capped) and
   `tt-project/t1487/dev1487.results`; judge RULE.txt P3 a-d and P4 (addendum at line 214). Pass:
   `ttp push --detach` from `tt-project/worktrees/t1487-land` (head 15bb9b9ec960); GitHub was refused at 01:51 PST:
   then wait on `timeout 25 git ls-remote origin refs/heads/ltx-rt`. Then `ttp note "landed: ..."`, note to sulphur,
   `ttp obligation receipt o569`. Miss: no landing, stop p0c too (stop chain `p0c1487` by its pid if its job has not
   run), rows to the coordinator.
2. Second commit, when `tt-project/t1487/p0c1487.done` exists (0 = job exit 0): failed job: last 20 log lines and
   first error line first. Then, on CPU through `fasth3-cpu`:
   - off: `cmp out/v1tp/v1tp-ex4s-10-f8-2q-s44.yuv out/v1tl/v1tl-ex4s-10-f8-2p-s44.yuv` (must be equal bytes);
     determinism: the `-w2` twins against their clips.
   - on: rows P-1..P-6 of RULE.txt's 2026-12-08 addendum (line 312) with task 1494's tools
     (`git show fasth3-opt:tt-project/t1494/p0c1494.py`, copy in `scratch/p0c1494.py`): colour against the picture
     `/home/smarton/fasth3/data/t1487/frames/ex4-first.png` at frames 0, 2, 4, 8 (0.99-1.01) and 24, 48, 120
     (0.98-1.02), flicker (sign, leaves, fur windows, whole frame) and luma against the off clip, near-copy frames,
     PSNR luma / PCC chroma, fur window at 8, 24, 120, U and V apart at frame 0; on the raw export and on an export
     with frame 0 replaced by the picture (`pinned`, an emulation of serving's pin: say so). Expect frame 0 at about
     0.9966 by the rule's ffmpeg measure (the in-tree picture measure reads 0.03-0.35 % under ffmpeg's).
   - `ttp note` "ROWS erosmax-colour picture-ref build" (at most 3 parts under 1,100 characters each).
   - VBench: the three pairs of `fasth3-opt:tt-project/t1494/score.list` through `fasth3-score` (never `--blx04`);
     no route: say VBench is owed in the landed note.
   - Push only after the first commit is on origin/ltx-rt: rebase `ttp/t1487-p0c` onto it if the sha differs from
     15bb9b9ec960 (then tests, checks and the device job count only if the head is unchanged), `ttp push --detach`
     from the p0c worktree, landed note, sulphur note with both keys (`MINIMAX_H3_CHROMA_RAMP_TRIM=0` turns both
     off, `MINIMAX_H3_CHROMA_PICTURE_REF=0` the picture gain only), and the cost: clips whose colour really changes
     are 2.3-6.9 % less saturated over the whole clip; on two pan clips frame 8 reads 0.981-0.983 of the picture
     against 1.006 as served.
3. End: remove `/home/smarton/fasth3/data/t1487`, close ledger entries 8154 and 8155, `tp-commit --check`,
   result.json with the "For the final hand-off" block above.

## Run 5547, hand-off at 02:45 PST 12-08 (waiting)
- `ttp checks --target origin/ltx-rt` passed on the second commit's head 1e107b01c3ec (4 checks, 3 added tests rerun 5 times; log `tt-project/state/runs/5547/checks.log`). Ponytail review pass on the same head (`state/runs/5547/ponytail.json`; a later run must copy or redo it in its own run folder before the push).
- First chain dev1487: j1, j2, j3 exit 0 (jobs 034, 039, 044); j4 and the read `read1487d` (rc `state/runs/5537/read1487d.rc`) not ended yet.
- Second chain `p0c1487` (detached in run 5547) waits for `tt-project/t1487/dev1487.done`, then submits `spec-p1.txt`; if it died with run 5547, relaunch `tt-project/t1487/chain1487p.sh` with `ttp detach p0c1487 --idle-ok "waits on the blx04 broker"` (chain_job adopts a submitted job).
- The read script for the second commit's clips is not written: use `scratch/p0c1494.py` (`load`, `encode`, `read`, `pinned`, `fur`, `STILL`, `picture_frame`) as the steps under "Run 5547, state at 02:36 PST" say.
- Next: steps 1 and 2 of that section, unchanged.

## Run 5558, hand-off at about 03:10 PST 12-08 (waiting; supersedes the "Exact next step" of run 5547)
### Done in this run
- First commit's device rows are judged (read `/home/smarton/fasth3/private/erosmax-colour/t1487/device/read.txt`,
  blx04 jobs 034, 039, 044, 049, head 15bb9b9ec960): P3a pass (key off = base byte for byte, twice, sound too; cold =
  warm; same request twice equal), P3b pass (colour / own frame 0 at 1, 2, 4, 8, 24, 48, 120: on 0.9972 1.0019 0.9994
  0.9995 0.9982 0.9996 1.0162; off 1.0277 1.0394 1.0439 1.0453 1.0439 1.0453 1.0627), P3c pass (luma identical;
  flicker sign 0.356 -> 0.359, leaves 0.290 -> 0.292; fur 1.400/2.140/2.700 against 1.400/2.150/2.690; head dip 15 =
  15 px; background 0.831 = 0.831; near-copy [23] = [23]), P4 pass (fast stream clip and HyperFlow 8-step clip equal
  to base). P3d: pairs +0.43 s and -0.13 s (line 0.3 s); stage split of pair 1: text encode +0.27 s, denoise +0.15 s,
  decode stage +0.004 s (pair 2 +0.009 s), host load 27-47: the trim itself costs about 0.01 s a clip. The first
  commit goes ahead. Colour against the start picture with it: 1.047-1.065 (frame 0 1.051): that is what p0c removes.
  ROWS notes posted in 2 parts (`tmp/rows1.txt`, `tmp/rows2.txt`), o569 progress sent 02:59 PST.
- Not pushed: GitHub from blx04 still refuses (`tt-project/t1487/gh1487.sh` rc 1 at 03:03 PST).
- No VBench: `fasth3-score-bean up` says no usable host (yyz2-d26u02, yyz2-d35u08 do not answer); nothing scored on
  blx04. VBench is owed.
- Second commit's device job is blx04 job 055 (queued 02:52 PST, behind 052-054), chain `p0c1487` alive, marker
  `tt-project/t1487/p0c1487.done`. Its read is written and dry-run on stand-in files (rc 0):
  `tt-project/t1487/readp1487.sh` (`readp1487.py` rows B1-B3, T, P-1..P-5 on the raw and the pinned export, crops,
  played pair; `readp1487e.py` B4 = the device clip against the tree's own trim on CPU). Launched detached in run 5558
  as `readp1487` (`readafter1487p.sh` waits for the marker; rc `tt-project/state/runs/5558/readp1487.rc`, log beside
  it; outputs `/home/smarton/fasth3/private/erosmax-colour/t1487/device-p0c/` with `read.txt`).
- Push tooling: `tt-project/t1487/push1487.sh 1|2` (run inside a worker run; `ttp push --detach` from the land
  worktree on its reviewed head, marker in `push<N>.marker`; 2 is refused until the first commit's subject is on
  origin/ltx-rt; it copies `ponytail-<head>.json` into `$TTP_RUN_DIR/ponytail.json`; exit 75 while GitHub refuses),
  `pushed1487.sh 1|2` (retry_when of the wait on that push), `gh1487.sh` (GitHub probe), `wake1487.sh` (this
  hand-off's retry_when: the read ended, or GitHub answers while push 1 is not started).
  Note texts for after each push: `tt-project/t1487/after-push.md`.

### Exact next step
1. `bash tt-project/t1487/gh1487.sh`. If it passes: `bash tt-project/t1487/push1487.sh 1` (if `ttp push` refuses
   for "no landing step", add `--land` by hand), then wait on `bash tt-project/t1487/pushed1487.sh 1` (light).
   After it lands: the landed note, the sulphur note (texts in `after-push.md`, sha from `ttp push --result`),
   `ttp obligation receipt o569`.
2. When `tt-project/state/runs/5558/readp1487.rc` exists: rc 4 = the device job failed (last 20 lines and first
   error line of `/var/log/tt-device-broker/2026-12-08_105251_055.log` first). Else look at
   `device-p0c/crops/v1tp-crops.png` and the played pair sheets first, then `device-p0c/read.txt` (capped):
   B1 (key off = the first commit's clip, byte for byte, twice, sound too), B2, B3 (luma identical), B4 (device =
   tree on CPU), P-1..P-5 on the raw export and on the pinned export (an emulation of serving's pin: say so), T lines
   for seconds. Post `ttp note` "ROWS erosmax-colour picture-ref build" (at most 3 parts under 1,100 characters).
   A miss: no push of the second commit; hand the rows over.
3. Second commit's push: only after push 1 is on origin/ltx-rt: `bash tt-project/t1487/push1487.sh 2`, wait on
   `pushed1487.sh 2`, landed note, sulphur note naming both keys (text in `after-push.md`).
4. VBench: the three pairs of `fasth3-opt:tt-project/t1494/score.list` through `fasth3-score` once
   `tt-project/harness/bin/fasth3-score-bean up` says usable; else say it is owed in the landed note.
5. End: `ttp push --own --detach` for the task branch, remove `/home/smarton/fasth3/data/t1487`, close ledger
   entries 8154 and 8155, remove the land worktrees, `tp-commit --check`, result.json with the "For the final
   hand-off" block (line 310) and a `message` for the chat.

## Run 5561, state at about 03:30 PST 12-08

Read of the second commit's device job (blx04 job 055, head 1e107b01c3ec, label v1tp), judged crops first
(`private/erosmax-colour/t1487/device-p0c/crops/v1tp-crops.png`, `clips/v1tp-p0c-played-pair-sheet0.png`: no seams, no
artifacts; the difference panels are chroma only). The read is saved as `device-p0c/read-job055.txt`.
- On arm (picture gain on), valid, all pass: B2 same request twice equal, cold against warm equal; B3 luma identical
  to as served; B4 the device clip equals the tree's trim on CPU over the as-served frames byte for byte (gain at
  frame 0 0.9487); P-1..P-5 ok on the raw export and on the pinned export (frame 0 replaced by the picture: an
  emulation of serving's pin).
  Raw export, colour / picture at frames 0 1 2 4 8 24 48 120: as served 1.049 1.066 1.082 1.086 1.091 1.093 1.095
  1.112; picture gain on 0.994 0.988 0.993 0.993 0.993 0.992 0.994 1.009. Pinned export: as served 0.998 1.019 1.055
  1.094 1.095 1.094 1.096 1.113; on 0.998 0.989 0.992 0.995 0.994 0.993 0.994 1.009.
  Device frames: as served 1.050 1.080 1.092 1.097 1.098 1.097 1.098 1.116; first commit 1.050 1.048 1.052 1.050
  1.050 1.049 1.050 1.068; picture gain on 0.997 0.994 0.998 0.996 0.996 0.995 0.996 1.013.
  Flicker as served | on: fur 3.912 | 3.914, sign 0.308 | 0.308, leaves 0.247 | 0.247; luma max diff 0.004.
  Seconds: on 14.381 and 13.889 s a clip (vae 1.133, 1.126), cold 30.753 s; host load1 46 to 34.
- Off arm of job 055: INVALID, my driver's fault, not the code's. B1 read DIFFER (352398771 of 376233984 bytes).
  The arm name 2q that prepp0c1487.sh added for "arm 2p with MINIMAX_H3_CHROMA_PICTURE_REF=0" is already the
  driver's bicubic two-pass arm (`UPSCALE["2q"] = "bicubic"`, in `USHOT`): the off clips were rendered with the
  bicubic upscaler (vae 2.3 s against 1.1 s). No CPU env check had been run for that arm.
- Fix in this run: prepp0c1487.sh names the arm `po` and asserts the name is new; `armenvp1487.py` proves on CPU that
  po's env is 2p's plus the key at 0, that po is in none of the per-arm groups, and that every other arm is unchanged
  (155 token checks; it also prints that 2q differs from 2p in MINIMAX_H3_LOWRES_UPSCALE learned/bicubic).
  Rerun: `spec-p2.txt` (po-w, po, po-w2), chain `p0d1487` (`chain1487q.sh`, detached in run 5561), blx04 job 070
  submitted 03:20 PST; the read `readq1487` (`readafter1487q.sh`, detached in run 5561) runs behind the chain marker
  `tt-project/t1487/p0d1487.done` and rewrites `device-p0c/read.txt` (readp1487.py now reads arm po for B1: warm,
  second and cold render against the first commit's head clip).
- GitHub from blx04 still refuses (03:20 PST): no push yet.
- Wake probe: `tt-project/t1487/wake1487.sh` (the rerun's read ended and `readq1487.judged` is absent, or GitHub
  answers while push 1 is not started).

Exact next step
1. Read `device-p0c/read.txt`: the three `B1 picture key off` lines must say equal. Then `touch
   tt-project/t1487/readq1487.judged`, post the `ROWS erosmax-colour picture-ref build` note, `ttp obligation
   progress o569`. If a line says DIFFER: stop p0c (no push 2), say so, keep the first commit.
2. When `bash tt-project/t1487/gh1487.sh` passes: `bash tt-project/t1487/push1487.sh 1`, wait on
   `bash tt-project/t1487/pushed1487.sh 1`, then the `landed:` note, the sulphur note (`after-push.md`), the receipt.
3. Then, with B1 equal: `bash tt-project/t1487/push1487.sh 2`, wait on `pushed1487.sh 2`, landed note, sulphur note
   with both keys.
4. VBench (three pairs of task 1494's list) when `tt-project/harness/bin/fasth3-score-bean up` passes; else owed.
5. The end steps of the section above (own branch push, data folder, ledger entries 8154 and 8155, land worktrees).

Hand-off of run 5561 at about 03:26 PST 12-08: `waiting` on `tt-project/t1487/wake1487.sh`. blx04 job 070 (the off arm
again, arm po) is 4th in blx04's line; chain `p0d1487` and read `readq1487` run detached (rc files in
`tt-project/state/runs/5561/`). On wake: read the three `B1 picture key off` lines of
`/home/smarton/fasth3/private/erosmax-colour/t1487/device-p0c/read.txt`, `touch tt-project/t1487/readq1487.judged`,
post ROWS part 3, then the exact next steps above.

## Run 5572 (03:53-04:10 PST 12-08): job 070 hung at load (no verdict), rerun as job 080; the review's cuts made

Woken by the probe with "read ended (rc 4)". rc 4 = the device job did not end 0, so no read ran:
`device-p0c/read.txt` is still job 055's read (same bytes as `read-job055.txt`); its `B1 ... DIFFER` lines are the
void arm-2q result and are NOT job 070's. Nothing was judged, `readq1487.judged` was not written.

### blx04 job 070 (arm po, tree 1e107b01c3ec): reaped as hung, a retry inside grace, not a finding
- Log `/var/log/tt-device-broker/2026-12-08_112035_070.log`: started 03:45:30 PST, last job line
  `[11:45:43] ... building the video VAE`, then the first error line
  `[11:50:46] [broker] no output for 303s and no storage IO for 300s (limit 300s) — terminating this job as hung`;
  STATUS hung, EXIT CODE 130 (SIGINT), RUNTIME 325.9 s. The broker's own health gate then ran `tt-smi -glx_reset`
  (job 077, 34.8 s) and the fabric check (job 078); the device was released at 03:53 PST (hold job 079), 32/32 chips.
- Same tree, driver and load switches as job 055, which passed that point in 7 s (next line there: `pin staging:
  no free hugepages for a 1024 MiB ring ...` 1.5 s later; in 070 it never came). The commit's code does not run
  during load. Host load average at the time 51.5 / 43.4 / 49.3, HugePages_Free 0. Cause of the stall not known.
- Same spec (`spec-p2.txt`) resubmitted once: chain **p0e1487** (`chain1487q.sh p0e1487`, detached in run 5572),
  blx04 **job 080**, queued 03:57 PST, third in line at 04:03 PST. The read waits behind it:
  `readafter1487r.sh p0e1487`, detached as `readr1487` (`state/runs/5572/readr1487.rc`, rc 4 = job not 0).
  A second hang would be a finding: then add `-o faulthandler_timeout=240` to the pytest call of
  `/home/smarton/fasth3/data/t1487/job/run1487p.sh` for the stack, and tell the coordinator.

### The review's three cuts (update of 03:35 PST), tests and comments only: p0c head is now **e1004b93bcb6**
- Dropped `test_the_picture_gain_of_a_chroma_ramp_trim_job_is_on_unless_its_key_says_0` (test_policy).
- `CHROMA_PICTURE_REF_GAINS` comment: the measured figures are out, the why stays.
- `_scaled` oracle (9 lines) dropped; the flat-clip assertion now reads: handed == video, luma equal, one log line,
  chroma magnitude of every frame over the flat clip's within 0.005 of the picture gain.
- One more comment line from the lean review of 754196020901 (the head after the three cuts): the ramp band's comment
  said "Both stay as decoded." which the second commit makes untrue; now "Both keep their ramp."
- Heads: 1e107b01c3ec (device rows) -> 754196020901 (three cuts) -> **e1004b93bcb6** (that comment line). One commit
  on 15bb9b9ec960, 129 added lines against it. `P0C.sha` and `push1487.sh 2` name e1004b93bcb6.
- Proof that no executed product line changed (the device rows of jobs 055 and 080 stand for e1004b93bcb6):
  `cd tt-project/worktrees/t1487-p0c && bash ../t1487/tt-project/t1487/astproof1487.sh 1e107b01c3ec e1004b93bcb6`
  (python -I, ast.dump of both versions of every file under models/tt_dit/pipelines that differs), output:
  ```
  files that differ 1e107b01c3ec..e1004b93bcb6bb60cd945812fe8f9bcea51da18b:
    models/tt_dit/pipelines/minimax_h3/policy.py
    models/tt_dit/tests/models/minimax_h3/test_decode_order_minimax_h3.py
    models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py
  models/tt_dit/pipelines/minimax_h3/policy.py ast.dump equal (105776 characters)
  ```
  exit 0. So no extra device job is needed for the cut head.
- Focused CPU tests on e1004b93bcb6 (`scratch/pytest1487.sh <p0c tree>` both test files): 190 passed in 45.6 s
  (191 before, one test dropped).
- Lean review (opus, tt-ponytail-review lane): pass on 754196020901 with that one comment note, then pass with no
  findings on e1004b93bcb6: `tt-project/t1487/ponytail-e1004b93bcb6.json` (push1487.sh copies it for the gate).
- `ttp checks --target origin/ltx-rt --worktree .../t1487-p0c` on e1004b93bcb6: detached as `checks1487s`
  (`state/runs/5572/checks1487s.rc`, `.log`); waiting for a test slot (host load) at 04:03 PST.
- `after-push.md`: the second landed note now names the ast proof and says VBench is owed.
- GitHub from blx04 still refuses at 04:03 PST (`gh1487.sh` rc 1): no push yet.

### Exact next step (next run)
1. `cat tt-project/state/runs/5572/readr1487.rc`. 0: read `/home/smarton/fasth3/private/erosmax-colour/t1487/
   device-p0c/read.txt` (check its date is after 04:10 PST) and judge the three `B1 picture key off` lines (arm po:
   warm, second, cold against the first commit's head clip). All equal: `touch tt-project/t1487/readr1487.judged`,
   post the `ROWS erosmax-colour picture-ref build` note (on-arm rows of job 055 + the off lines of job 080),
   `ttp obligation progress o569`. DIFFER with the arm named right (`armenvp1487.py` proved po = 2p + key 0): stop
   the second commit, hand the rows to the coordinator. rc 4: read `tt-project/t1487/p0e1487.results` and the job's
   broker log; a second hang at load is a finding (see above).
2. `cat tt-project/state/runs/5572/checks1487s.rc` (0 = checks passed on e1004b93bcb6; else read `.log`).
3. `bash tt-project/t1487/gh1487.sh`: when it passes, `bash tt-project/t1487/push1487.sh 1`, wait on
   `pushed1487.sh 1`, then the notes of `after-push.md`; then push 2 the same way (its gate: first commit on
   origin/ltx-rt, off lines equal, checks passed).
4. The wake probe is `tt-project/t1487/wake1487.sh` (run 5572's rc path, marker `readr1487.judged`).

## Run 5583 (04:16-04:35 PST 12-08): the off-arm rerun judged (equal), both commits ready, waiting on GitHub

- blx04 job 080 (chain p0e1487, arm po = the second commit with `MINIMAX_H3_CHROMA_PICTURE_REF=0`) completed, exit 0
  (`tt-project/t1487/p0e1487.results`); its read ended rc 0 (`state/runs/5572/readr1487.rc`), read.txt dated
  04:17 PST. Judged: the three `B1 picture key off` lines (warm, second render, cold) all read `equal (376233984
  bytes)` against the first commit's head clip. `tt-project/t1487/readr1487.judged` written. The second commit may
  land (after the first).
- Rows of the second commit (raw export, colour against the picture at 0 1 2 4 8 24 48 120): as served 1.049 1.066
  1.082 1.086 1.091 1.093 1.095 1.112; picture gain on 0.994 0.988 0.993 0.993 0.993 0.992 0.994 1.009. P-1..P-5 ok,
  luma max diff 0.004, flicker sign 0.308 | 0.308, leaves 0.247 | 0.247, fur 3.912 | 3.914, near-copy none.
  The `T ... 2q ...` lines of read.txt are the bicubic arm (void): never quote them as the off arm.
- Posted: `ROWS erosmax-colour picture-ref build` (3 parts), `ttp obligation progress o569`.
- `ttp checks` on e1004b93bcb6: 4 checks passed (`state/runs/5572/checks1487s.rc` 0, `.log`).
- GitHub from blx04 still refuses at 04:22 PST (`gh1487.sh` rc 1): no push. Scoring routes at 04:20 PST: both
  Beanfield hosts do not answer (`fasth3-score-bean up`: usable false), the exabox connection is down. VBench owed.
- New scripts (tt-project/t1487/): `step1487.sh` (the one command of each later run: push 1 -> its notes -> push 2
  -> its notes; idempotent; last line WAIT or LANDED), `notes1487.sh 1|2 [--dry]` (landed note, sulphur note from
  `sulphur<N>.txt` with the commit ids filled in, obligation progress after 1 and receipt after 2; records what was
  sent in `notes<N>.sent`), `wake1487.sh` rewritten (passes when step1487.sh has a step to do). `after-push.md` is
  kept as the record of the texts; the scripts send them.

### Exact next step (next run, light)
1. `bash tt-project/t1487/step1487.sh`. Last line `WAIT ...`: commit the new marker and `.sent` files on this
   branch (notes commit), hand off `waiting`, `retry_when` `bash <worktree>/tt-project/t1487/wake1487.sh`, wake tier
   light, next step this command. Exit 75: GitHub refuses again, same hand-off. Exit 3: a push ended without
   landing: ask for standard tier and judge its log; never go around the checks.
2. Last line `LANDED ...`: both commits are on ltx-rt and sulphur is told. Then: `fasth3-score-bean up`; usable:
   `ttp detach vb1487 --idle-ok "waits on the scoring host" -- tt-project/harness/bin/fasth3-score --list <list>`
   for task 1494's three pairs (fasth3-opt:tt-project/t1494/score.list) if their clips still exist, else VBench
   stays owed as a follow-up. End steps of "For the final hand-off" above (`ttp push --own --detach`, remove
   `/home/smarton/fasth3/data/t1487`, close ledger entries 8154 and 8155, remove the land worktrees,
   `tp-commit --check`), the `done` hand-off with the chat message (PST, links to both commits, both keys, the rows,
   the 2.3-6.9 % and 0.981-0.983 against 1.006 lines, VBench owed) and the follow-ups listed there.

## Run 5601 (05:22 PST 12-08 on): GitHub answers, push 1 started, VBench scoring started

- Spec's latest Update (about 04:55 PST): review task 1504 passed, nothing new is owed before the push; the six lean
  cuts are task 1505's, after the landing. So the heads stay 15bb9b9ec960 and e1004b93bcb6.
- 05:23 PST: `step1487.sh` started push 1 (15bb9b9ec960, 321 added lines, origin/ltx-rt was 9ef37adb150f).
  Marker: `tt-project/t1487/push1.marker` -> `tt-project/state/pushes/t1487-20261208-132259-2317947.json` (log beside
  it). It first waited on the host's load guard (load about 37-43 on 32 cores): not to be worked around.
- 05:24 PST: the Beanfield scoring route is up (`fasth3-score-bean up`), so the owed VBench started, detached as
  `vb1487` (run folder 5601: `vb1487.log`, `.rc`), list `tt-project/t1487/score.list` (10 clips, the three fast
  dimensions), logs `/home/smarton/fasth3/data/t1487/vb/*.log`. Nothing is scored on blx04.
- 05:26 PST: pass lines written before any score was read: RULE.txt addendum (V-1: an arm is not below its as-served
  twin by more than 0.005 on the 0-1 scale; V-2: a miss blocks nothing by itself, one over 0.02 is told to the
  coordinator before the second push).
- Reader: `python3 -I tt-project/t1487/vb1487.py` (exit 1 names missing rows).
- The notes no longer say "no scoring route was up": `notes1487.sh` takes its VBench sentence from
  `tt-project/t1487/vbench.line` (one line, no `|` or `&`); without that file it says the scoring started at 05:24 PST.

- 05:34 PST: second list `score2.list` (the other pan pairs and the owl, 8 clips of task 1494's CPU renders) and
  RULE.txt line V-3, written before its scores were read: the pan drop counts as a cost of the picture gain on pan
  clips when 2 or more of the 4 pan pairs are over 0.005 below the twin on background consistency; with 1 of 4 it is
  one clip's row. V-3 blocks nothing.
- 05:41 PST: push 1 landed: 15bb9b9ec9601964cb74102a7e5b4be672dc876e is the tip of origin/ltx-rt. Its notes went
  out once (`notes1.sent`): the `landed:` note, the note to sulphur (inbox id 9baca2e0861e9e48) and progress on o569.
- 05:42 PST: `push1487.sh 2` refused with rc 4 ("the first commit is not on origin/ltx-rt yet") although it was the
  tip. Cause: the script's own check, `git log | grep -q` under `set -o pipefail`: grep -q ends at the first match,
  git log dies of SIGPIPE and the pipe counts as a miss. Fixed in the driver (grep without -q). The same fix makes
  each push copy its own head's review verdict to the run folder (push 1's file was still there).
- 05:44 PST: push 2 started (e1004b93bcb6, 129 added lines). Marker `tt-project/t1487/push2.marker` ->
  `tt-project/state/pushes/t1487-20261208-134424-203322.json`. It first waits on the push lock (task 1457 held it).

### VBench rows (Beanfield host; arm | as-served twin; kept here because the data folder is removed at the end)

| pair | subject consistency | background consistency | imaging quality | V-1 |
|---|---|---|---|---|
| ramp trim on blx04 (first commit) | 0.9814 \| 0.9814 | 0.9881 \| 0.9875 | 0.7889 \| 0.7891 | pass |
| picture gain on blx04 (second commit) | 0.9813 \| 0.9814 | 0.9887 \| 0.9875 | 0.7891 \| 0.7891 | pass |
| picture gain on CPU, hedgehog seed 44 | 0.9814 \| 0.9816 | 0.9885 \| 0.9858 | 0.7891 \| 0.7891 | pass |
| picture gain on CPU, face | 0.9805 \| 0.9807 | 0.9689 \| 0.9660 | 0.7091 \| 0.7066 | pass |
| picture gain on CPU, pan seed 44 | 0.8715 \| 0.8714 | 0.9082 \| 0.9180 | 0.7326 \| 0.7324 | MISS (0.0098) |
| picture gain on CPU, pan seed 42 | 0.8844 \| 0.8849 | 0.9157 \| 0.9202 | 0.7311 \| 0.7310 | pass (0.0045) |
| picture gain on CPU, pan seed 43 | 0.9018 \| 0.9014 | 0.9339 \| 0.9367 | 0.7320 \| 0.7318 | pass (0.0028) |
| picture gain on CPU, pan render of 12-04 | 0.8635 \| 0.8635 | 0.9202 \| 0.9189 | 0.7205 \| 0.7200 | pass |
| picture gain on CPU, owl | 0.9462 \| 0.9461 | 0.9286 \| 0.9300 | 0.7979 \| 0.7981 | pass |

Verdict by the lines written first: V-1 8 of 9 pairs pass; V-2 not reached (largest drop 0.0098, line 0.02), so push 2
was not held; V-3 1 of 4 pan pairs is over the line, so it is one clip's row. Said plainly in the notes: 3 of the 4
pan pairs read lower on background consistency with the picture gain (0.003 to 0.010), none higher than +0.001.

### Housekeeping done in run 5601 (about 05:49-05:55 PST 12-08)
- `/home/smarton/fasth3/data/t1487` (38 G) is removed (no process used it); ledger entries 8154 and 8155 are closed.
  The VBench rows are kept in `tt-project/t1487/vbench-rows.jsonl` (`vb1487.py`'s logs went with the folder).
- Obligation o599 (the chat's "neither trim is on ltx-rt yet", this task owns it): progress recorded 05:53 PST;
  `final1487.sh` records its receipt once both are on ltx-rt.
- Push 2 (pid 206042) still waited on the push lock at 05:51 PST (held by task 1457's push, run 5602).

### Exact next step
1. `bash tt-project/t1487/wake1487.sh` exits 0 (push 2 ended): `export TTP_RUN_DIR=<this run's folder>;
   bash tt-project/t1487/step1487.sh`. LANDED: it sent the second commit's notes (landed note, sulphur note, receipt
   on o569). Exit 3: read the push log (`push2.marker` names it), never go around the checks; a lost turn on the
   push lock is a retry (`bash tt-project/t1487/push1487.sh 2` after removing `push2.marker`).
2. After LANDED: `bash tt-project/t1487/final1487.sh` (commits `notes2.sent`, receipt on o599, removes the two land
   worktrees, prints `tp-commit --check`), then `python3 -I tt-project/t1487/done1487.py` writes the `done`
   result.json with the chat `message` (read the printed message once; `--dry` shows it now).

## Run 5627, 09:03-09:20 EST 12-08 (times in EST from here on: the project's home zone is America/Toronto)
- Push 2 (e1004b93bcb6) did not land: it lost its 900 s turn on the push lock (`ttp push: not pushed (exit 75)`).
  Task 1457's push has held the lock since 08:40 EST and waits for the host load (73-90 on 32 cores) to drop before
  its checks start. origin/ltx-rt is still at 15bb9b9ec960.
- `step1487.sh` now sets a lost-turn marker aside (`push2.marker.lost-turn.<t>`) and starts the push again;
  `wake1487.sh` treats a lost turn as "not started" and passes only when the push lock is free and GitHub answers.
  Its not-yet line is the same in both cases.
- Push 2 started again at 09:06 EST (marker `tt-project/state/pushes/t1487-20261208-140636-2194558.json`).
- Update of 08:50 EST acknowledged; `ROWS erosmax-colour vbench` posted (text `tmp/rows-vb.txt`, 1,193 characters).
- `done1487.py` writes its times in EST.

### Exact next step
1. `bash tt-project/t1487/wake1487.sh` exits 0: `bash tt-project/t1487/step1487.sh` (TTP_RUN_DIR exported).
   Last line WAIT: the push was started again after a lost turn; hand off waiting with the same probe.
   Last line LANDED: `bash tt-project/t1487/final1487.sh`, then `python3 -I tt-project/t1487/done1487.py`
   (writes the done result.json with the chat message). Exit 3: read the push log, never go around the checks.

## Run 5651, 09:54-10:10 EST 12-08: the parked push stopped, push 2 started again, 3-minute rule model-free
- Update of 09:54 EST (06:54 PST), steps 1-2 done: the push started at 09:06 EST had held the push lock at
  blx04's load gate for 49 min; stopped with `ttp push --stop` at 09:56 EST and push 2 of e1004b93bcb6 started
  again at once (marker `tt-project/state/pushes/t1487-20261208-145614-2627602.json`, pid 2632269). origin/ltx-rt
  is still at 15bb9b9ec960 plus task 1457's pending push.
- State at 10:05 EST: it waits on the push lock behind task 1457's push (lock since 09:55 EST). That push spilled
  two check scripts to yyz2-d26u02, then the route dropped (ssh exit 255) and `h3-host-tests.sh` came back to
  blx04, where it waits at `checks.load_guard` (load 60-83 on 32 cores; the largest users are FastH3 pytest runs
  at nice 0 on 13-16 cores from `data/t1437` and `data/t1509`). The spill host flaps: refused at 09:58 EST,
  answering at 10:00 and 10:05 EST. Ours loses its 900 s turn at about 10:11 EST unless task 1457's push ends.
  FINDING note sent to the coordinator at 10:05 EST.
- Step 3 of the update without a model run: `tt-project/t1487/watch1487.sh <N>` (detached, started by
  `step1487.sh` after each push start; this run started `watch1487-2` by hand) stops our own push when it has the
  lock and its last log line has been the load-gate or no-spill-host line for over 180 s: `ttp push --stop`,
  the note `FINDING: fresh push does not spill` with the log lines, `push<N>.nospill`, marker set aside as
  `push<N>.marker.nospill.<t>`.
- `wake1487.sh`: a withdrawn push (`no detached push marker`) and a lost turn both count as "not started"; it
  passes for a start only when the push would run its checks: blx04's 1-minute load under 26, or no other task's
  push holds the ltx-rt lock and `fasth3-checks-spill-pre yyz2-d26u02` exits 0; and GitHub answers. So a wake is
  not spent on a push that would park. `ttp push --free` exits 0 even while task 1457's push holds the lock, so
  the lock file is read instead (read-only).
- Measured exit codes: `ttp push --result` on a running push 1 ("still running"), on a withdrawn marker 2;
  `ttp detach` wants its options before the name (`ttp detach --step none --idle-ok "<why>" <name> -- <cmd>`).

### Exact next step
1. `bash tt-project/t1487/wake1487.sh` exits 0 ("push 2 ended" or "push 2 is not started"):
   `cd tt-project/worktrees/t1487 && bash tt-project/t1487/step1487.sh` (TTP_RUN_DIR exported).
   Last line WAIT: the push was started again (and its watcher); hand off waiting with the same probe, light.
   Last line LANDED: `bash tt-project/t1487/final1487.sh`, then `python3 -I tt-project/t1487/done1487.py`.
   Exit 3: a check failed or the push ended otherwise: read the log; on a failed test change no code and
   `ttp notify` with the failing test id and the host it ran on.

## Run 5651, 10:09-10:20 EST 12-08: the second commit landed, task done

- Push 2 took the push lock at about 10:06 EST (the coordinator had cancelled task 1457's parked push), needed no
  rebase, ran its checks on yyz2-d26u02 and pushed e1004b93bcb6bb60cd945812fe8f9bcea51da18b to origin/ltx-rt at
  10:09 EST 12-08 (`git ls-remote origin ltx-rt` read the same sha). The watcher ended with rc 0 without a stop.
- `step1487.sh` sent the landed note, the note to sulphur (d3843a29416191df: `MINIMAX_H3_CHROMA_PICTURE_REF`, off
  value 0) and the o569 receipt; `final1487.sh` recorded o599, removed the two land worktrees and committed the sent
  records; `done1487.py` wrote the done hand-off in run 5651's folder.
- Nothing is left to do in this task. Open follow-ups are in result.json (other lengths and shapes; pan clips).
- Hand-off check (new-test check), 10:25 EST 12-08: the two new tests run again on base 9ef37adb150f (temporary
  worktree with the test files of 15bb9b9ec960, removed): the colour test ends `ImportError: cannot import name
  'CHROMA_RAMP_TRIM_ENV'` (1 error in 0.49 s, exit 4), the policy test `AttributeError: ... no attribute
  'CHROMA_RAMP_TRIM_ENV'` (1 failed in 0.54 s, exit 1). Both lines and the answers to the de-slop scan are in the
  self_check of run 5651's result.json.
