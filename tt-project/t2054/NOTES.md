# Task 2054: ErosMax web default (two passes), decode tile overlap 32 and decoder `attn` precision off

Times are PST. Cell: ErosMax v1t, web default (8 small 896x512 + 3 full 1344x768 forwards, LCM, learned upscaler), 10 s
(243 frames), task 2040's clip (first + last pictures from home.png, its prompt), seeds 42-44. Base on record: 13.45 s
single clip (task 1998: decode 1.196 s of it), target 8.0 s (message id 3131).

## Step 0, from code and records (22:15 PST 12-16, before any job)

1. Tile overlap 32 in the tree: on by default only for the one-pass first+last jobs that `policy.VAE_TILE_OVERLAP_32`
   lists (commit 91179de6a19a, task 1316: decode 1.287 -> 1.114 s). A two-pass job never matches (`forwards` is None for
   it): it was never judged, not left out for a defect. The table's comment warns: ErosMax 10 s 768x768 decodes the same
   at both, and its 15 s 1344x768 clip failed the head row on one seed.
2. Tile overlap 32 in serving: ALREADY ON for this cell. Serving sets `H3_VAE_TILE_OVERLAP=32` in the worker env of every
   10Eros-Max V1 worker (`/home/sulphur/ltx-server/ltx_server/h3.py:273` `EROS_V1_VAE_ENV`, `config.py:2483-2488`; serving
   commit cf35b886990 of 12-06), and the env key wins for every decode (`policy.vae_tile_overlap`). The jobs behind the
   13.45 s base ran with it too (`t1998/run1998-box.sh:45`, `t2021/run2021-box.sh:36`, `t2040/run2040-box.sh`). So the
   spec's arm 'overlap 32' IS 'as served', its saving against as served is 0 s by construction, and row 1 of task 2053's
   table (0.17 s) is not an open cut. By the stop rule (under 0.05 s lands nothing) nothing lands for it.
3. Decoder `attn` precision: it WAS set to fix a defect users saw, the fine-text flicker (the sign text). Commits
   ba296b215de6 (HiFi4 on every decoder matmul), 2b2e9aef9905 (narrowed to `attn`), a13bd8d408b1 (stream jobs too), all
   12-09, task 1549 on the rule clip of task 1546 (Mystic, hedgehog ex4, seed 44, 4 s): text flicker off 0.4205, attn
   0.3924, rule <= 0.4038; decode off 1.142 s, attn 1.242 s. Serving does not set `H3_VAE_DECODER_MM_FIDELITY`, so this
   arm is open (estimate 0.10 s). By the spec's Step 0 rule the arm stays in the job, this is said beside its rows, and
   its pass line gets the defect's own line (fine text, below).

## Arms of the one job (one model load, serving's worker env as task 2040's job set it)

- `srv`: as served: `H3_VAE_TILE_OVERLAP=32`, decoder precision unset (= `attn`). This is the spec's arm 'overlap 32'.
- `off`: `srv` + `H3_VAE_DECODER_MM_FIDELITY=off`. This is the spec's arm 'overlap 32 + attn off'.
- `ov64`: `srv` with the overlap key taken away for the clip (the tree's own 64 px, 4x7 tiles): what the spec took for
  'as served'. It gives the measured worth of the key serving already sets and the seam line of 32 against 64.
- Fine-text cell `x`: the hedgehog ex4 start picture (the picture of the defect) with its prompt, same recipe, 10 s,
  start picture only, seeds 42-44, `srv` against `off`, plus one repeat of `srv` on seed 44 for the noise. Not timed.
Order: untimed clips first (srv, srv, ov64, off), then per seed srv, off, ov64 alternated (exported), then a second
round of srv, off per seed (seconds only), then the fine-text cell.

## PASSLINE (written 22:15 PST 12-16, before any clip of this task exists; never rewritten)

Seconds: saving of `off` = mean of `srv` minus mean of `off` over the timed clips of the same job, for decode seconds
and for whole-clip seconds; worth of overlap 32 = `ov64` minus `srv`. A seconds row counts as clean only with the QUIET
row `clean: yes`; else it is posted as not clean with both loads. Stop rule (spec): a saving under 0.05 s a clip lands
nothing whatever the lines say.

Lines for `off` against `srv` (arm minus as served of the SAME job, same seed, same noise and pictures; as served's own
seed spread over seeds 42-44 is the yardstick). These are task 2040's written bars for this clip
(`tt-project/t2040/NOTES.md` lines 8-41), unchanged:
- VBench subject, background and motion: the arm's mean of each dimension not below as served's mean by more than as
  served's seed SD. Scored on the scorer's device backend; a line within 0.002 of its bar is rescored on CPU.
- Dynamic degree: the arm's mean not below as served's mean by more than as served's seed SD.
- Background stability (bg.left.swim_mean): ratio arm / as served per seed inside 1 +- twice as served's seed spread
  (SD / mean), never over 1.25. A cell that swims does not land (message id 1532).
- Still-pixel flicker with its own mask, and still-quarter flicker on the common mask: arm per seed not above as served
  by more than as served's seed SD.
- Detail (Laplacian) and hair band at frames 0 / 8 / 24 / 120 against the start picture: arm not below as served by
  more than as served's seed spread.
- Luma at frames 0 / 8 / 24 / 120 against the start picture and the last frame against the last picture (raw clips):
  the arm's offset not larger than as served's by more than as served's seed SD; last-frame PSNR against the last
  picture not below as served's by more than 0.5 dB a seed.
- Head shift in frames 1-8: the arm's largest luma shift against frame 0 not above as served's by more than 1.0 grey
  level.
- Sound, by its own quality: loudness within 1 LU of as served per seed, no new clipping.
- Look: worst frame of each pair (lowest frame PSNR) and the 2x crops of a still background region and of the subject:
  no seam, tile edge, banding, smear, shimmer or artifact that as served lacks; visibly softer texture at 2x is a miss.
- PSNR / PCC against as served, audio cosine: a first pass only; a miss is a row, never a drop.
Added for `off`, the defect its precision was set for (task 1546's rule, its measure and its factors, with `srv` of the
same seed as control and reference): on the fine-text cell `x`, frames 24-106 (the rule's frames; 24-242 is reported
beside it), windows text (1150, 300, 192) and leaves (0, 270, 192):
- text flicker of `off` <= 1.03 x `srv`'s, or `srv` + the noise (|srv repeat - srv| on seed 44) where that is larger;
- leaves flicker of `off` <= 1.005 x `srv`'s, or `srv` + the noise where that is larger;
- sharpness (Laplacian variance of the text window) of `off` >= 0.97 x `srv`'s;
- mean luma of `off` not more than 0.5 grey level under `srv`'s.

Seam line for overlap 32 (`srv`) against 64 (`ov64`), same seed and noise: task 1066's step measure (`seamcols.py`:
luma of srv minus ov64 on every 4th frame, step across each edge between the means of the 4 columns on either side,
time mean, in 64-row pieces; the same along rows). At the 32 px decode's own tile borders (columns 208-256, 416-464,
640-672, 864-896, 1088-1120; rows 160-256, 336-416, 512-592):
- the widest time-mean step of a piece not above 2.0 grey levels on any seed (the one-pass record that passed read
  1.74), and the border bands' mean step not above 2 x the median of all edges (the floor);
- look at 2x at the three widest places: no visible seam; luma PSNR of srv against ov64 is a row (first pass only).
A miss of the seam line cannot un-land anything here (32 is serving's own env key): it is reported to the serving
project and the coordinator as a finding on what is served.

Verdict and landing (spec): an arm passes only when every line holds on every seed (the look and the background on
every seed without exception); it then is timed 10 at once against as served in one job and lands alone, on by default
for exactly this cell, with an off key. A miss lands nothing. The counting rule of message id 6722 (a single-seed miss
under 1.5 x its bar is a letter miss) is reported beside each miss with its bar and ratio but does not make a landing.
Luma lines are read on raw clips; the serving host corrects them for users.

## State (append only)

- 22:15 PST 12-16: Step 0 done, pass line written, no clip exists, no job sent. yyz2-c21u08: the broker reset the mesh
  at 21:59 after another project's bench job hung a chip (coordinator update 22:05); submit only when the broker shows
  no hold and 32 chips, else blx04's broker behind the fast-recipes job of message id 7046.
- 22:36 PST 12-16: kit and readers committed (ced0db58b53c). Coordinator steer 22:35: ONE job only (srv against off, ov64
  rides in it, no job of its own); `off` is judged by the fine-text line and the background line, a miss on either closes
  it with its rows (no second try, nothing lands); budget $50; hand off as soon as the rows are read. Row 1 of task 2053's
  record corrected in the project root (tp-commit 6193848030ce on fasth3-opt).
- 22:36:42 PST: job sent, broker job 408 on yyz2-c21u08 (tag j1-1; box read before: no hold, 32 chips, load1 2.68; the
  broker had reset the mesh twice, 21:59 and 22:10, after another project's failed jobs). Chain: `ttp detach t2054-j1`,
  log `tt-project/state/runs/8314/t2054-j1.log`, rc file beside it; records in `tt-project/t2054/broker/`; staged folder
  on the box in change ledger #11366. Plan: 26 clips, about 492 s of 540; a cut job (code 7) is re-sent by the chain
  (up to 3 tries), finished groups (done-d, done-x) are skipped.
- NEXT (after the chain's rc file exists; results in /home/smarton/fasth3/data/t2054/out/j1*/, QUIET rows in
  /home/smarton/fasth3/data/t2054/box/quiet-rows.txt). K = tt-project/t2054, C = harness/bin/fasth3-cpu
  /home/smarton/fasth3/tt-metal/python_env/bin/python:
  1. `C K/secs2054.py` (seconds per arm, savings, reconcile) -> post `ROWS` notes (each with chip clock, host load, QUIET
     row, and srv against its earlier value on this box: 13.415-13.446 s clip, decode 1.197 s).
  2. `C K/text2054.py` (fine-text lines of off, group x), `C K/seam2054.py` (srv against ov64).
  3. `bash K/after2054.sh off` (about 7 min; pairs, VBench on the device backend, pic, flk, bgstab, crops, judge ->
     /home/smarton/fasth3/data/t2054/read/off/judge-off.txt), then `bash K/after2054.sh ov64` (rows only).
  4. Verdict by the PASSLINE. `off` passes every line on every seed and saves >= 0.05 s: one 10-at-once job (off and srv),
     then the landing (policy entry for the cell + off key + CPU test). Else nothing lands; hand off with the rows.
- 22:41 PST 12-16: job 408 half way (round 1, seed 44), rows.jsonl on the box shows every arm's setting took effect:
  `srv` tile_overlap 32 with decoder sdpa / to_qkv HiFi4, `off` 32 with HiFi2, `ov64` 64 with HiFi4.
- 22:43 PST 12-16: the reads of NEXT 1-3 are folded into the wait: `ttp detach t2054-read` runs
  `tt-project/t2054/read-all2054.sh` (waits for the chain's rc file, then secs, text, seam, after off, after ov64).
  Outputs: /home/smarton/fasth3/data/t2054/read/{secs,text,seam,after-off,after-ov64}.txt, the judge in
  read/off/judge-off.txt; its log and rc: tt-project/state/runs/8314/t2054-read.log / .rc. Hand-off `waiting` on that rc.
- NEXT (the wake): read `t2054-read.log` (each step's rc), then secs.txt -> post the `ROWS` notes (chip clock, host
  load, QUIET row from /home/smarton/fasth3/data/t2054/box/quiet-rows.txt, srv against 13.415-13.446 s clip and
  1.197 s decode of task 2040 on this box); text.txt and judge-off.txt (background line) decide `off` (steer 22:35: a
  miss on either closes it, nothing lands, no second job); seam.txt is the finding on what is served. If after-off.txt
  says 'CPU rescore due', run its printed `ttp detach` command, then `bash tt-project/t2054/after2054.sh off` again.
  A failed step: run it alone (NEXT list above). Then step 4 above, and the hand-off (result.json `message`: per arm
  seconds beside lines, verdict, nothing landed or the commit; row 1 of task 2053's table is in the base, no open cut).
- 23:20 PST 12-16 (run 8331), RESULTS READ. Job 408 (tag j1-1, yyz2-c21u08 broker, 423 s, rc 0); reads all rc 0 (23:00 PST).
  Label of every seconds row: NOT CLEAN as a whole (QUIET row `load_start=4.16 load_end=6.30 aiclk=1350-1350MHz/x32
  wait_s=33 clips=15 clean_clips=6`; host load1 6.0-11.1 over the clips; 0 program-cache misses on timed clips).
  As served here 13.500 s clip (n 6, 13.453-13.564) against 13.415-13.446 s of task 2040 on this box (+0.05-0.09 s);
  decode 1.198 s against 1.197 s.
  - `off`: decode 1.107 s, saving 0.092 s a clip (per pair 0.076-0.099; decode device part 0.528 -> 0.535, the rest is
    host side). Whole clip 13.236 s, but that 0.264 s is not the lever: `srv` ran first for each picture and paid the
    picture encode (vae_encode 0.292 s against 0.041 s) because the pipeline keeps picture rows and prompt encodes
    (`_keyframe_reuse`, `_prompt_reuse`, pipeline_minimax_h3.py:2079-2092, 2783-2790) and the driver's `_forget` clears
    them only before untimed clips. Denoise equal on all arms (11.54-11.62 s). The honest number is the decode section.
    Reconcile: srv 0.353+0.292+5.355+6.200+0.013+0.064+1.198+0.024 = 13.500; off 0.415+0.041+5.360+6.208+0.013+0.065+
    1.107+0.028 = 13.236.
  - `off` fine-text line (frames 24-106, seeds 42 / 43 / 44): text flicker x1.027 / x1.030 / x1.012 (bar 1.03) held;
    LEAVES FLICKER x1.023 / x1.023 / x1.023 (bar 1.005) MISSED on all three seeds (srv 1.1167 / 1.0010 / 0.8596 ->
    off 1.1427 / 1.0238 / 0.8792; repeat noise 0.0000); sharpness x1.024 / x1.023 / x1.027 held; luma +0.12 / +0.12 /
    +0.10 held. Frames 24-242: the same (leaves x1.036 / x1.025 / x1.014).
  - `off` lines 1-8 (judge-off.txt): all held, not final (VBench background_consistency 0.9756 against bar 0.9741 and
    motion_smoothness 0.9936 against 0.9933 are within 0.002, CPU rescore due; NOT run: the verdict cannot change).
    Background off/srv 0.998 / 0.988 / 1.005; flicker +0.009 / +0.010 / +0.010; head shift +0.07 / +0.08 / +0.08;
    last frame +0.05 / +0.10 / +0.12 dB; loudness 0.00 LU; first pass 43.2-43.4 dB.
  - VERDICT `off`: closed by the fine-text line (leaves flicker, 3 of 3 seeds), steer 22:35: no second try, no 10-at-once
    job, NOTHING LANDS. No code changed on this branch (notes and drivers only -> no_push).
  - `ov64` (rows only): decode 1.397 s -> overlap 32 is worth 0.199 s a clip, already in the 13.45 s base (row 1 of
    task 2053's table is no open cut). Seam line on what is served (32 against 64): widest border step 2.255 / 1.611 /
    1.940 grey levels (bar 2.0: seed 42 over, column edge 207|208); column bands' mean over median 2.12 / 2.01 / 2.23
    (bar 2.0: over on 3 seeds); row bands 1.09-1.10 held; 32 against 64 43.3-43.6 dB. LOOK at 2x and 8x contrast at the
    three widest places (read/seam/seam-s42-1.png, seam-s42-2.png, seam-s44-1.png): no seam line visible in either arm
    (the step at seed 42's edge 207 sits on the wall / window edge of the scene, the same in both arms).
    judge-ov64: 64 has slightly lower detail than 32 at frames 0-24 (rows only, no verdict).
  - Housekeeping: staged folder on yyz2-c21u08 removed (23 M), ledger 11366 closed; box hours booked (408: 423 s,
    411: 194 s, 412: 121 s). Outputs stay in /home/smarton/fasth3/data/t2054/{out/j1,read,box}.
- 23:50 PST 12-16 (run 8331), ADDED AFTER THE REVIEW LANE (the block above stays as written; where the two differ,
  this one holds). Luma lines are read on raw clips; the serving host corrects them for users.
  - gap: the web default is 13.500 s a clip here (13.45 s on record) against the target of 8.0 s: about 5.5 s left
    (5.45 s on record). Open cuts from this task: none. Decode `attn` off: 0.09 s measured, closed by the leaves
    flicker line. Overlap 32: 0.20 s measured, already in the 13.45 s base.
  - reconcile, the per-step terms named: srv = text 0.353 + picture encode 0.292 + 8 small forwards x 0.669 s (5.355)
    + 3 full forwards x 2.067 s with the upscale in them (6.200) + rest of the denoise section 0.013 + sound 0.064 +
    decode 1.198 + residue 0.024 = 13.500 s. off: 0.415 + 0.041 + 5.360 + 6.208 + 0.013 + 0.065 + 1.107 + 0.028 =
    13.236 s. ov64: 0.026 + 0.041 + 5.381 + 6.193 + 0.014 + 0.067 + 1.397 + 0.052 = 13.171 s. The residue (0.024 /
    0.028 / 0.052 s) is host time between the timed sections. The export (0.22-0.26 s) is outside the clip time.
  - secs.txt lines 9 and 11 (whole-clip savings, the label "UNDER the stop rule" on them) are biased by arm order and
    are NOT to be used: `srv` opened every round and seed and paid the picture encode and the prompt encode that the
    later arms reused. A reuse of this kit must call `_forget(pipeline)` before every clip, timed ones too.
  - where `off` saves: not in the profile's `decode device` phase (0.528 -> 0.535 s) nor in the join (0.010 s) but
    in the rest of the decode section (0.660 -> 0.562 s). It is the lever and not arm order: in group x `xsrv` ran
    after `xoff` and still read 1.209-1.240 s against 1.110-1.111 s.
  - the seam look, corrected: the 8x view of the seam crops saturates, so "no seam line at 8x" above does not stand.
    What stands is the 2x view (no seam line in either arm's clip at the three widest places). Added check,
    `seamdiff2054.py` (CPU, `fasth3-cpu`), on the time mean of srv - ov64 per seed: median edge step 0.093 / 0.094 /
    0.087 grey levels; the column bands' means are 0.11-0.29 grey levels (1.3-3.4x that median); the widest steps
    are on 1-3 of the 12 pieces of 64 rows, not a tile's height; the five widest edges move with the seed and two
    lie outside the bands (709|710 on seed 42, 703|704 on seed 43). The difference picture
    (read/seam/meandiff-s4{2,3,4}-x8.png, seeds 42 and 44 looked at) shows faint tile-shaped blocks beside the scene's
    outlines: straight borders near rows 160 and 340 and near columns 180, 370 and 880 on seed 42, weaker on seed 44.
    So 32 and 64 do blend the tiles differently, by up to about 2.3 grey levels on single patches with detail and
    0.1-0.3 grey levels on average along a border. The difference cannot say which arm carries it. Reading: the seam
    line as written first is MISSED on what is served (widest step over on seed 42, column bands over on 3 seeds),
    the effect is small and not seen at 2x. By the pass line this lands and un-lands nothing: a finding on what is
    served, sent to sulphur (note acbf9c818d5987aa, its "8x" clause corrected by a second note) and to the
    coordinator (ROWS note).
  - judge-ov64 in numbers (rows only): 64 against 32 at frame 0 detail -5.5 / -3.3 / -1.6 (bar 1.0), hair at frame 8
    -0.070 (bar 0.009), up to 7.8x the bar at frames 0-24: 64 is the softer arm there, not "slightly".
  - disclosed: read-all2054.sh ran the two VBench device scoring jobs 411 (194 s) and 412 (121 s, ov64 alone) through
    the broker after text.txt already said MISS: 315 s of device time on yyz2-c21u08 that changed no verdict.
  - Data folder on blx04 /home/smarton/fasth3/data/t2054: ledger 11387 (expires in 7 days).
- DONE. Nothing left to run.
