# Task #1123 notes (10Eros-Max and Mystic on LightX2V at 4 forwards, then on HyperFlow at 8)

Times are PST. Output folder: `/home/smarton/fasth3/private/lightx2v-10eros/` (RULE.txt written 22:45 PST 12-01, before any
clip; never rewritten). Working data: `/home/smarton/fasth3/data/t1123/` (ledger #6925), deliverable ledger #6924.
Tree: ltx-rt `2c54fa19e0ee180289df918657bcdc39161b0286` (copy `data/t1123/tree-2c54fa19e0ee`), build
`637749d9365e50e6d6606036abca19e6577b39b5`.

# RUN 4368 (written 20:45 PST 12-02): ARM v1nhf read, the page, the add-on answer; the task ends here

**State: done. Nothing of this task runs (`ttp detach --list`: every job ended). Two rows are not rendered and go to
a follow-up task (below).**

- **ARM v1nhf (ErosMax full file v1n + HyperFlow v1.0, 8 forwards, all dense, four speed defaults off): not clean by
  RULE.txt, on the hedgehog cell's blur only.** Clips written 20:13 PST 12-02, blx04 job 329 (device files job
  320; the notify's "20:10 PST" is 3 minutes early). The reading is in TABLE.txt, ARM v1nhf (lines 302-380); TABLE.txt wins over this note.
  - Hedgehog (ex4, seed 44): region A change / detail 2.60 / 150 (clean end 6.48 / 412; shimmer end 2.09 / 156; the
    same stack at 49 forwards 0.56 / 147; v1nlx 1.26 / 200). Region B 0.27 / 113 (clean end 0.18 / 208; shimmer end
    0.53 / 115; full steps 0.18 / 115; v1nlx 0.25 / 164). The fur is as soft as ErosMax at full steps: the adapter
    does not add the softness. No shimmer seen on the still sign; no flicker in the crop frames. The start scene and
    the readable sign hold all 243 frames. Mean luma -4.7 at frame 120 (full steps -2.9; v1nlx -6.0); the highlights
    are 7.8 grey levels darker at frame 120 (with LightX2V it was the shadows). Device: 28.6 s of denoise,
    3.50-3.74 s a forward.
  - Alley (text, seed 6): not blurry (A 6.89 / 398, B 4.65 / 149; full steps A 5.94 / 232, B 3.44 / 125). Shimmer
    unclear: the camera moves; the blue door's planks show thin lines in |f121 - f120| (the place to watch in the
    pair, with the balcony). It is the plain white alley of full steps, without v1nlx's pale relief-textured walls.
    Mean luma -4.6 at frame 120 (full steps +2.2). Device: 30.5 s of denoise.
  - The numbers picked no verdict; the verdict is from the crops (`crops/adapters/v1n-*.png`, `chains/look-v1nhf.log`).
    An AI read stills and crops; nobody watched the clips in motion.
- **All four adapter arms are now read and none is clean** (s3m025lx, s3m025hf, v1nlx, v1nhf). So no note went to
  sulphur in this run or any earlier one: an arm is told to sulphur only on the verdict `clean`.
- Files changed in the output folder: TABLE.txt (ARM v1nhf added, NOT RENDERED YET rewritten; the copy from before is
  `/home/smarton/fasth3/data/t1123/TABLE.before-run4368.txt`; sha256 now e14923dab1da447b...), README.txt (lists the
  page, the add-on answer and the `beside` copies; ae9a05f7df93fdbd...), SPEED-DEFAULTS.txt (the v1n rows, by
  `speed1123.py --write`; 245ec8b7378145dc...), numbers-adapters-v1n.json.
- **The page [cell `page`]:** `/home/smarton/fasth3/private/lightx2v-10eros/pages/index.html` (770266a35e78f051...),
  built by `tt-project/t1123/page1123.py`: 34 cards, 0 missing files; per scene every stack at full steps, with
  LightX2V at 4 and with HyperFlow at 8; each clip has its difference video directly below it and its render date,
  box, release and source (the model accuracy method). It judges nothing. Clips of tasks #1140 and #1143 and the chat
  agent's front-door clips are copies under `clips/beside/` (135 M) and `diff/beside/` (400 M); they were not rendered
  or judged here. Rebuild: `cd <a scratch dir> && tt-project/harness/bin/fasth3-cpu python3 -I
  /home/smarton/fasth3/tt-metal/tt-project/t1123/page1123.py`.
- **ErosMax as an add-on to Sulphur 3 [cell `erosmax-on-s3`]:** `ADDON-EROSMAX.txt` (f96ea94416824954...), from
  `tt-project/t1123/addon1123.py` (record `/home/smarton/fasth3/data/t1123/check/addon-erosmax.json`): headers of
  `s3.safetensors` (532 tensors) and `v1n.safetensors` (534) and 4 blocks of up to 262144 values a shared tensor.
  All 532 shared tensors differ; sampled |ErosMax - Sulphur 3| / |Sulphur 3| is 2.2 % outside the AdaLN linear
  weights (MLP 2.5 %, attention 2.4 %); the AdaLN columns as stored are 1.9 times their own size apart while their
  answers differ 3.3 % in the median (`check/adaln1123.json`); ErosMax alone has `adaln_basis` and `adaln_mean`.
  So ErosMax is a second whole model, not a small add-on like Mystic: a checkbox "ErosMax" means loading its file.
  **No difference file was built and no partial strength was rendered**; low rank was not measured.
- Told: `ttp note` at 20:39 PST, `ttp notify` (normal) at 20:39 PST (queued; it goes out when the run ends),
  obligation progress on o408, o379, o426, o425, o423 at 20:40 PST. No receipt on any: no arm is clean, so the
  orders they track are not met. The stamps written inside those texts (20:42, 20:45 PST) and TABLE.txt's "20:25 PST"
  run up to 5 minutes ahead of the host clock; the times in this line are the clock's.
- Clean-up: `progress1123` stopped by `ttp detach --stop` about 20:27 PST (it was mine). The sequence itself removed
  at 20:14 PST the v1n HyperFlow weight-cache leaf (63 G), `h3-layout/v1n` (62 G) and `dit_cache-v1n` (see
  `chains/seq.log`). `/home` had 557 G free after. The scratch dir `/tmp/t1123-r4368.7sHvNw` is removed at hand-off.
- Device jobs: 13 of the cap of 14, all on blx04's broker, each `--preemptable`, 600 s: 160, 183, 228 (Mystic 1.0 on
  Sulphur 3), 172, 194 (Mystic 0.25 on Sulphur 3), 242, 268 (s3m025lx), 257, 287 (s3m025hf), 299, 314 (v1nlx), 320,
  329 (v1nhf).
- **Cells of the spec's last `cells:` line.** Finished: erosmax-8-ex4, erosmax-4-ex4, erosmax-8-text, erosmax-4-text
  (rows v1nhf, v1nlx; the low-step file's front-door clips are shown beside, not rendered again), h3-lx4-ex4,
  h3-hf8-ex4, h3-lx4-text, h3-hf8-text (front-door clips shown beside on the page, not rendered again, per the
  03:10 PST update), mystic-on-s3 (s3m025lx, s3m025hf), mystic-full-on-s3-ex4, mystic-full-on-s3-alley, page,
  erosmax-on-s3. Not run: erosmax-mystic-8-ex4, erosmax-mystic-4-ex4, erosmax-mystic-8-text, erosmax-mystic-4-text,
  both-on-s3 (rows v1nm025hf, v1nm025lx: they need 4 device jobs and 1 was left under the cap), sulphur-note (no arm
  is clean).
- **Left for the follow-up task** (its spec is in FINAL-DRAFT.md and in this run's result.json): rows v1nm025lx and
  v1nm025hf, ErosMax full + Mystic 0.25 (`/home/sulphur/models/v1/v1nm025.safetensors`) with LightX2V at 4 and
  HyperFlow at 8. `chains/hybrid-v1nm025.rc` is 1 on purpose: the base for that row must be built first.

# RUN 4356 (written 19:45 PST 12-02): a second wake with nothing new to read; then RUN 4351 and RUN 4340 below

- Woken at 19:37 PST while the probe still said not yet (no `chains/look-v1nhf.rc`). **Nothing was read or judged in
  this run and no verdict changed.** TABLE.txt, RULE.txt and the clips are untouched. No notify, no note to sulphur.
- Why the two wakes (4351, 4356): `state/logs/daemon.log` says the daemon's wake gate asked a model whether to wake,
  the model gave no answer within a minute and the gate then wakes ("fallback: Haiku gave no answer within a
  minute", 19:28:49 and 19:37:33 PST for this task). Reported as an `upstream:` follow-up in this run's hand-off.
- The way around it, new: `waitjob1123.sh` (this folder) runs `waitlook1123.sh` once a minute and prints a line every
  10 minutes. Detached as `waitjob1123` (run 4356, pid 3927309; log and rc
  `tt-project/state/runs/4356/waitjob1123.{log,rc}`); it ends the minute the look of row v1nhf is made or skipped, the
  follower ended or the sequence went silent 30 min, and at 22:30 PST 12-02 at the latest. The hand-off's `retry_when`
  is now `ttp detach --check <that rc>`: the gate holds a wake without a model while such a job runs and its log moves.
- Row v1nhf at 19:42 PST: render job **329** is first in blx04's queue behind running job 324 (another project, 25 min
  limit, started 19:41 PST). Likely start by 20:06 PST, the look by about 20:30 PST; conservative 21:30 PST.
- Still running, none restarted: sequence `seq1123w` (run 4287), follower `lookfollow1123b` and the timed progress
  step `progress1123` (run 4340; it records progress at 20:30 PST if the look is not there).
- Next step: unchanged, "At the wake for v1nhf" in RUN 4340 below, with FINAL-DRAFT.md. If `waitjob1123` ended at its
  deadline with no look: read `chains/seq.log`, `chains/v1nhf.results` and the broker's row of job 329 first.

# RUN 4351 (written 19:35 PST 12-02): a wake with nothing new to read; then RUN 4340 below

- Woken while the probe still said not yet (`waitlook1123.sh` exit 1; no `chains/look-v1nhf.rc`). **Nothing was read
  or judged in this run and no verdict changed.** TABLE.txt, RULE.txt and the clips are untouched.
- Row v1nhf at 19:32 PST: job 320 (the leaf job) ended `failed exit 7` at 19:13 PST as the leaf job does (job 299
  the same); the chain's second check says `transformer leaf converted`. The broker refused two submits at
  19:15-19:16 PST (`blx04-broker-gate`, its hold) and took the render job **329** at 19:18 PST: 3rd in blx04's line at
  19:32 PST behind jobs 323 (task #1186) and 324 (another project). 13 of 14 jobs are submitted with it.
- Still running, none restarted: sequence `seq1123w` (run 4287), follower `lookfollow1123b` and the timed progress
  step `progress1123` (run 4340). The `retry_when` is unchanged.
- `FINAL-DRAFT.md` (new, this folder): the draft of the last chat message and of the follow-up for rows v1nm025lx and
  v1nm025hf, with the three read arms filled in from TABLE.txt, so the next wake only adds ARM v1nhf. Check each
  line of it against TABLE.txt before sending; TABLE.txt wins.
- Next wake: as written under RUN 4340 ("At the wake for v1nhf"). Likely 20:10-20:30 PST, conservative 21:30 PST.

# RUN 4340 (written 18:50 PST 12-02): read this first, then the sections below

**ARM v1nlx is read** (ErosMax full file + LightX2V, 4 forwards; blx04 job 314, 18:32 PST; its leaf: job 299).
Verdict by RULE.txt: **not clean** (hedgehog cell: blur against the clean end; ErosMax at full steps is softer still,
so the adapter does not add it). Shimmer: none seen on the hedgehog's still sign, unclear on the alley (the camera
moves). Flicker: none in the crop frames. Outside the rule: keeps the start scene and the readable sign all 243
frames; darkens about 6 grey levels by frame 120 (reference 3); the alley is pale with warped, relief-textured walls
(the same kind of look as ARM s3m025lx's alley). Entry in TABLE.txt's ADAPTER ROWS (copy before the edit:
`/home/smarton/fasth3/data/t1123/TABLE.before-run4340.txt`); NOT RENDERED YET re-stamped 18:43 PST. Notified
(normal); nothing to sulphur (no `clean` verdict). Obligation progress on o408, o379, o426, o425, o423 at 18:45 PST
(next by 20:45 PST).

- **The follower's first v1nlx look ended 127** (`taskset: failed to execute python: No such file or directory`: no
  `python` on PATH in a detached job). Fixed: `lookfollow1123.sh` now calls
  `/home/smarton/fasth3/tt-metal/python_env/bin/python -I`; the old follower (run 4319's, my own, pid 1868316) was
  stopped with `ttp detach --stop lookfollow1123`, the failed markers moved to `chains/look-v1nlx.rc.run4319-127` and
  `.log.run4319-127`, and the follower started again as **`lookfollow1123b`** (pid 633037, rc
  `state/runs/4340/lookfollow1123b.rc`) for rows v1nlx and v1nhf. Its v1nlx look ended 0.
- **Job 299 shows `failed exit 7` in the broker: not a failed arm.** It is the row's leaf-writing job reaching its
  time limit after the leaf was written. First error line: `FAILED ...drive_t1123s_v1nlx.d_job.py::test_t1123s[blackhole-4x8]
  - Failed: Timeout (>554.0s) from pytest-timeout.`; before it `T1123S transformer state read and converted in
  226.2 s: 638 tensors`, and setup.jsonl says `"cache": "written"`. Job 314 then rendered both clips (exit 0).
- **Jobs:** 12 of 14 submitted (160, 172, 183, 194, 228, 242, 257, 268, 287, 299, 314, 320). Row v1nhf started 18:35
  PST: job **320** (leaf writer) first in blx04's line at 18:42 PST behind another tenant's job 318; its render job
  will be the 13th. `seq1123w` (pid 3036261, rc `state/runs/4287/seq1123w.rc`) drives it: never stop it.
- **A timed, model-free progress step** runs detached: `progress1123.sh 1796272200` (`ttp detach progress1123`, pid
  1071102, rc `state/runs/4340/progress1123.rc`): at 20:30 PST, if `chains/look-v1nhf.rc` is not there, it records
  obligation progress on the five obligations with the row's state and the sequence's last log line. Nothing else.
- **The wait:** `waitlook1123.sh v1nhf <state/runs/4287/seq1123w.rc> <state/runs/4340/lookfollow1123b.rc>`.
- **At the wake for v1nhf** (`chains/look-v1nhf.rc` = 0): read `chains/look-v1nhf.log` and the sheets
  `crops/adapters/v1n-<case>-{A,B,own,frames}.png` (the look writes them again with ARM v1nhf's row; ARM v1nlx's
  numbers stay in TABLE.txt), judge by RULE.txt beside the two ends, beside ErosMax at full steps and beside ARM
  v1nlx, add ARM v1nhf to TABLE.txt (copy the table first), re-stamp NOT RENDERED YET, `ttp notify`, obligation
  progress, a note to sulphur only for verdict `clean`. Then the task is done with a follow-up for the two ErosMax +
  Mystic 0.25 rows (v1nm025lx, v1nm025hf: 4 more jobs, 17 against the cap of 14). If `look-v1nhf.rc` is not 0 or
  says `skipped`: read `chains/v1nhf.results` and `chains/seq.log`, quote the job log's last 20 lines and first
  error line before naming a cause.

# RUN 4319 (written 17:30 PST 12-02)

Woken with nothing new to read: 8 rows in clips/index.jsonl, all 8 read (run 4306); `seq1123w` alive (last log line
17:13 PST); blx04 job 299 (row v1nlx, ErosMax full file + LightX2V 4) is first in the broker's line at 17:27 PST
behind another tenant's job 297 (22 of its 25 min used). No clip was opened and no verdict changed in this run.

- **New, so a wake finds the look made:** `lookfollow1123.sh <seq rc> v1nlx v1nhf` runs detached (`ttp detach
  lookfollow1123`, pid 1868316, rc `state/runs/4319/lookfollow1123.rc`, log beside it). Model-free: when a row's
  chain ended 0 with its clips exported (`chains/<row>.done` = 0 and `chains/<row>.exported`), it runs
  `look1123a.py v1n` through fasth3-cpu from a scratch folder (about 8 min) and writes `chains/look-<row>.rc` (the
  look's exit code, or `skipped: <why>`) and `chains/look-<row>.log`. Do not start the look by hand when that file
  is there with 0.
- **The wait:** `waitlook1123.sh <row> <seq rc> <follower rc>`: wakes on `chains/look-<row>.rc`, on the follower's
  end, or on a silent `chains/seq.log` (30 min) while the sequence has not ended.
- **At the wake for v1nlx** (`chains/look-v1nlx.rc` = 0): read `chains/look-v1nlx.log` (its `LOOKA v1n <case>` lines
  name the sheets), open the sheets `crops/adapters/v1n-<case>-{A,B,own,frames}.png`, judge by RULE.txt beside the two
  ends and beside ErosMax at full steps (task #1143's clips), add ARM v1nlx to TABLE.txt's ADAPTER ROWS (copy the
  table to `/home/smarton/fasth3/data/t1123/TABLE.before-run<N>.txt` first), re-stamp NOT RENDERED YET, `ttp notify`,
  obligation progress, a note to sulphur only for verdict `clean`. Then wait again with
  `waitlook1123.sh v1nhf ...` (same two rc files). `skipped`: read `chains/v1nlx.results` and `chains/seq.log`,
  quote the job log's last 20 lines and first error line before naming a cause.
- **At the wake for v1nhf:** the same for ARM v1nhf; then the task is done with a follow-up for the two ErosMax +
  Mystic 0.25 rows (v1nm025lx, v1nm025hf: 4 more jobs, 17 against the cap of 14).
- Obligation progress on o408, o379, o426, o425, o423 at 17:3x PST (next by 19:30 PST).

# RUN 4306 (written 16:44 PST 12-02)

Woken by the probe: 8 rows in clips/index.jsonl, 6 read. All 8 are read now. Jobs: 10 of 14 submitted (160, 172, 183,
194, 228, 242, 257, 268, 287, 299).

- **Arm read: Sulphur 3 + Mystic 0.25 + HyperFlow v1.0, 8 forwards, full attention, four speed defaults off (blx04
  job 287, completed exit 0, clips exported 16:28 PST, tree b6a097564b9a, the LightX2V row's start noise).** Verdict
  by RULE.txt: **not clean** on the hedgehog cell (blur: no single hairs in region A, 2.54 / 201 against the clean
  end's 6.48 / 412; the same stack at full steps is as soft, 5.23 / 169, so the adapter does not add it), shimmer
  **unclear** on both cells (hedgehog: the clip cuts to a closer shot at frame 114, 6 frames before the crop frames;
  alley: the camera moves in every frame; no boiling grain seen in any difference panel), no flicker in the crop
  frames. Outside the rule's words: this arm is closer to the same stack at full steps than the LightX2V arm on both
  cells (the hedgehog keeps the start scene with a readable sign and cuts as the reference does at frame 102; still
  windows before the cut 0.228 / 0.195 against the reference's 0.131 / 0.152 and the LightX2V arm's 1.839 / 2.092;
  the alley is the reference's plain white alley, a little darker: f0 mean luma 143.1 against 156.5). Hedgehog
  highlights sit 4.6-4.8 grey levels under the start picture's (reference 1.8-2.9), first-second sharpness 0.77-0.84
  of the picture's (reference 0.83-0.89). An AI read stills and crops; nobody watched motion or heard audio. Written
  to `/home/smarton/fasth3/private/lightx2v-10eros/TABLE.txt`, part ADAPTER ROWS, entry ARM s3m025hf (the NOT
  RENDERED YET part is re-stamped 16:41 PST); files: `clips/s3m025hf-*.mp4`, `pairs/s3m025hf-*-vs-full.mp4`,
  `diff/s3m025hf-*-diff.mp4`, `strips/s3m025hf-*.jpg`, `stills/s3m025hf-*.jpg`, `crops/adapters/s3m025-*.png` (the
  sheets now hold both adapter rows), `numbers-adapters-s3m025.json`. The record's `weights` field
  (9297f4505bfd...) is the sha256 of the HyperFlow adapter file, not of the merged model.
- **How the look ran:** `look1123a.py s3m025` in the foreground ran out of the tool's time after the alley case, so
  it ran again detached: `ttp detach look1123hf --cores 4 -- bash -c "cd <scratch> && fasth3-cpu python -I
  .../look1123a.py s3m025"` (rc 0 after about 8 min; log `state/runs/4306/look1123hf.log`). Start the next look
  detached from the beginning. The table as it was before this run's edit:
  `/home/smarton/fasth3/data/t1123/TABLE.before-run4306.txt`.
- **No arm is `clean`: no note went to sulphur.** `ttp notify` (normal) with the result at 16:42 PST; obligation
  progress on o408, o379, o426, o425, o423 at 16:43 PST (next by 18:43 PST; its text says 16:50, a slip of this run).
- **The sequence:** the old one ended code 0 at 16:29 PST and `seq1123w` (pid 3036261, rc
  `state/runs/4287/seq1123w.rc`) started the fresh one: bases v1n=ok, v1nm025=failed (held on purpose), s3m025=none.
  Row **v1nlx** (ErosMax full file + LightX2V 4) started 16:29 PST; its first job is **299**, submitted 16:30 PST, at
  16:41 PST 8th in blx04's line (291-297 ahead). Row **v1nhf** (ErosMax + HyperFlow 8) waits for it (one leaf at a
  time). 2 jobs a row: 14 of 14 when both are through. Never `ttp detach --stop seq1123w`.
- **Deletes (PST), by the sequence (`chains/deletes.log`), 12-02 16:29:** 63 G
  `/home/smarton/fasth3/data/t1123/dit_cache-s3m025/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0`
  (m025hf's leaf, clips exported); 62 G `/home/smarton/fasth3/data/t1123/h3-layout/s3m025` (both rows exported;
  `hybrid1140.py` builds it again); 1 G `/home/smarton/fasth3/data/t1123/dit_cache-s3m025`. None by this run's own
  hand (only its empty `mktemp -d` folder, removed with `rmdir`). /home: 530 G free at 16:29 PST, 626 G at 16:43 PST.
- **Next wake** (`wait1123.sh 8 <state/runs/4287/seq1123w.rc>`: a 9th index row, the sequence's end, or a silent
  log): read the new rows (v1nlx, then v1nhf) with `look1123a.py`, detached; judge by RULE.txt beside the two ends and
  beside ErosMax at full steps (`look1123a.py`'s reference for base v1n:
  `/home/smarton/fasth3/private/full-steps/clips/v1n-<case>-10-f49-d-s<seed>.mp4`, task #1143's clips, read only;
  both cases are there: `v1n-alley-10-f49-d-s6.mp4`, `v1n-ex4s-10-f49-d-s44.mp4`); add each as an ARM entry in TABLE.txt's ADAPTER ROWS and re-stamp NOT
  RENDERED YET; `ttp notify`; obligation progress; a note to sulphur only for an arm with verdict `clean`. When both
  rows are read the task is done with a follow-up for the two ErosMax + Mystic 0.25 rows (v1nm025lx, v1nm025hf: 4
  more jobs, 17 against the cap of 14).

# RUN 4287 (written 15:44 PST 12-02)

Woken by the probe: 6 rows in clips/index.jsonl, 4 read. All 6 are read now. Jobs: 9 of 14 submitted (160, 172, 183,
194, 228, 242, 257, 268, 287).

- **Arm read: Sulphur 3 + Mystic 0.25 + LightX2V, 4 forwards, full attention, four speed defaults off (blx04 job
  268, ended 15:23:34 PST, tree b6a097564b9a).** Verdict by RULE.txt: **not clean** on the hedgehog cell (blur: no
  single hairs in region A, 1.81 / 183 against the clean end's 6.48 / 412; the same stack at full steps is as soft,
  5.23 / 169, so the adapter does not add it), shimmer **unclear** on both cells, no flicker in the crop frames.
  Outside the rule's words: the hedgehog slides out of the start scene between frames 60 and 121, the sign's text is
  garbled by frame 60, the first frame is about 6 grey levels darker in the shadows; the alley is not blurry but pale
  and over-textured with warped walls where full steps gives a plain white alley. An AI read stills and crops; nobody
  watched motion or heard audio. Written to `/home/smarton/fasth3/private/lightx2v-10eros/TABLE.txt`, part ADAPTER
  ROWS (and a new NOT RENDERED YET part); files: `clips/s3m025lx-*.mp4`, `pairs/s3m025lx-*-vs-full.mp4`,
  `diff/s3m025lx-*-diff.mp4`, `strips/s3m025lx-*.jpg`, `crops/adapters/s3m025-*.png`, `numbers-adapters-s3m025.json`,
  `regions-adapters.json`. The look's output: `state/runs/4287/look-s3m025.log`.
- **No arm is `clean`: no note went to sulphur.** `ttp notify` (normal) with the result at 15:40 PST; obligation
  progress on o408, o379, o426, o425, o423 at 15:41 PST (next by 17:40 PST; the sequence's own report also records).
- **The ErosMax folders stopped at 15:26 and 15:28 PST (v1n, v1nm025), rc 1, on `hybrid1123.py`'s dtype check.** Cause:
  base H3 stores 12 tensors of shard 1 in F32 (8 of them come from the file: `proj_in`, `proj_out`, `audio_proj_in`,
  `audio_proj_out`, weight and bias), the ErosMax files are BF16 throughout. Fix (commit 356558975210): the builder
  casts such a tensor to base H3's dtype and stops if the cast changes a value; SOURCE.json lists them per shard
  (`recast_to_base_dtype`). The rebuilt shard 1 passed ("8 of the file's tensors cast to base H3's dtype, values
  unchanged").
- **A running sequence never builds a failed base again, so `follow1123.sh` does it** (same commit):
  `follow1123.sh <base> <rc file of the running sequence>` builds the folder with the sequence's own record files
  (`chains/hybrid-<base>.log/.rc`; memory and disk gates first), waits for the running sequence's rc file and then
  `exec`s `seq1123s.sh` (no arguments, so v1nm025 stays held). Never two sequences at once. Started 15:38 PST as
  detached job **`seq1123w`** (pid 3036261; log and rc `state/runs/4287/seq1123w.log` / `.rc`); it follows
  `seq1123v` (run 4272; rc `state/runs/4272/seq1123v.rc`), which still runs row m025hf (job 287, submitted 15:22
  PST). At 15:42 PST the v1n build was on shard 4 of 14 (about 80 s a shard). Its exits: 1 build failed, 3 under
  120 G of memory, 4 no room on disk, 5 the old sequence did not end in 6 hours; else the fresh sequence's own code.
  Never `ttp detach --stop seq1123w` once the fresh sequence runs (it would stop chains and their broker jobs).
- **Rows left and the cap:** m025hf (job 287, the 9th) -> v1nlx and v1nhf (2 jobs each: 13 of 14). The two ErosMax +
  Mystic 0.25 rows (v1nm025lx, v1nm025hf) need 4 more: 17 against the cap of 14, so they are a follow-up with its own
  job plan, not this sequence's. `chains/hybrid-v1nm025.rc` stays 1 on purpose: that holds the base.
- **What each row writes on /home (all under `/home/smarton/fasth3/data/t1123/`):** a base folder
  `h3-layout/<base>` of 62-63 G (once per base, CPU), a leaf of 63 G under `dit_cache-<base>/minimax-h3/` (one per
  row, one at a time), `jit/` about 8 G in all (shared kernel caches, loaded by every job: stays while rows are
  left), and the clips, record and logs under `out/` (under 1 G). Now there: `dit_cache-s3m025` 63 G (the HyperFlow
  leaf job 287 loads), `h3-layout/s3m025` 62 G (the same row's weights), `h3-layout/v1n.building` (growing to 63 G),
  `jit` 8 G; every other folder is under 1 G. The old sequence removes the leaf, `h3-layout/s3m025` and
  `dit_cache-s3m025` itself when m025hf's clips are exported (about 125 G).
- **Deletes (PST):**
  - 12-02 15:24, 63 G, by the sequence (`chains/deletes.log`):
    `/home/smarton/fasth3/data/t1123/dit_cache-s3m025/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0`
    (m025lx: clips exported, its leaf).
  - 12-02 15:43, 4.6 G, by this run: `/home/smarton/fasth3/data/t1123/h3-layout/v1nm025.building` (the stopped
    build's one shard, written before the fix with the wrong dtypes; its build pid 2332883 is gone; no script under
    tt-project/t1140, t1159, t1165, t1166 or t1168 names it; no clip, frame, page, pair, reference output or .npy
    in it). /home: 560 G free after it.
- **Next wake** (`wait1123.sh 6 <state/runs/4287/seq1123w.rc>`: a 7th index row, the follow-on's end, or a silent
  log): read the new rows with `look1123a.py` as before, judge by RULE.txt (the HyperFlow row beside the same
  stack's full-steps clip and beside this run's LightX2V row), add them to TABLE.txt's ADAPTER ROWS, `ttp notify`,
  obligation progress, a note to sulphur only for an arm with verdict `clean`; wait again with the first argument
  raised to the rows read. If `seq1123w.rc` is there with 1, 3, 4 or 5: read `seq1123w.log` and the last lines of
  `chains/hybrid-v1n.log`, fix, start `follow1123.sh` again the same way.

# RUN 4272 (written 14:45 PST 12-02): read this first, then the sections below

Woken by the coordinator's update of 14:15 PST (the stale disk gate). No new clip: 4 of 4 rows of clips/index.jsonl are
read. Jobs: 7 of 14 ran (160, 172, 183, 194, 228, 242, 257); job 268 waits and will be the 8th.

- **What jobs 242 and 257 left: the leaf only, no clip.** Job 242 (row m025lx, LightX2V, ended 12:11 PST) and job 257
  (row m025hf, HyperFlow, 13:23 to 13:32:32 PST) each ended `failed exit 7` on the driver's own guard,
  `Failed: Timeout (>555.0s) from pytest-timeout` (call 548.27 s and 548.16 s), inside the cold model load. Each
  `setup.jsonl` says `transformer cache miss: converting and writing our own leaf ... "cache": "written"`; at the
  timeout job 242 was reading the text encoder's cache, job 257 was in the audio decoder's set-up. The device closed
  cleanly, no preempt, no device fault. Logs: `/home/smarton/fasth3/data/t1123/out/s3m025lx.d/run.log` and
  `.../s3m025hf.d/run.log`. No arm failed: a job that writes a new leaf renders nothing (as job 160 did for m100), the
  next job of the row loads warm and renders both clips.
- **The gate (`seq1123s.sh`), changed in this run:** LEAF_G is 63 (was 39); the fixed floor of 513 G free and every
  text that named 1150 G are gone. `room()` asks `harness/bin/fasth3-blx04-disk` itself with stand-in numbers: free
  space minus (GB wanted + what running rows still write + 30 G for other tasks' jobs), folder size plus the same. No
  number of the check is copied. A row whose leaf is written gets no gate of its own. `seq1123s.sh --gate` prints what
  the gate says now (read only). At 14:37 PST: 390 G free, 1207 G in the data folder: no room for a new leaf (63 G
  more leaves 297 G free against the check's 300).
- **One leaf at a time:** a row that writes a new leaf waits while another open row of this task has or writes one. A
  row that writes a new leaf counts as 2 jobs, a warm row as 1; a row or a base is started only while the cap of 14
  leaves these beside what the rows before it need. The sequence writes a log line at least every 15 minutes.
- **Removing (`remove()` in `seq1123s.sh`):** only this task's leaves, `h3-layout/<base>` and `dit_cache-<base>`
  under `/home/smarton/fasth3/data/t1123/`, real folders, after the row's clips are exported; not when a script under
  tt-project/t1140, t1159, t1165, t1166 or t1168 names `t1123/dit_cache` or `t1123/h3-layout`; not when the folder
  holds an .mp4, .npy, .png, .jpg or .html. Each removal is written with its GB and PST time to
  **`chains/deletes.log`** (copy its new lines here at each wake).
- **Deletes by this run: none.** Nothing of mine was free at 14:39 PST: the two s3m025 leaves (63 G each) and
  `h3-layout/s3m025` (62 G) serve the two queued rows, `jit` (8 G) is the kernel cache their jobs load. The rows
  already judged (Mystic 1.0 and 0.25 on Sulphur 3 at full steps) lost their leaves and merged files earlier, by the
  sequence: leaf s3m025 at 09:17 PST, leaf s3m100 and its merged file at 10:18 PST, merged file s3m025 at 10:22 PST
  (`chains/seq.log`). After rows m025lx and m025hf export, the sequence removes both leaves, `h3-layout/s3m025` and
  `dit_cache-s3m025` (about 188 G), which makes room for base v1n (63 G) and one leaf (63 G).
- **Restart at 14:38 PST:** checks first (`ttp occupancy blx04 --step test` free, `fasth3-box-health blx04` exit 0).
  The old sequence shell (pid 1142139 of `seq1123u`, run 4217) was ended alone with
  `ttp detach --stop-pids $TTP_RUN_DIR/seq-old.pids` (rc 143). Never `ttp detach --stop seq1123u`: it also stops the
  chains and their broker jobs. A plain `kill` of an earlier run's pid is refused by the hook. Both chains lived on
  (m025lx pid 2133457 with job 268, m025hf pid 2174940). The new script was started as **`seq1123v`** (run 4272):
  `ttp detach seq1123v --idle-ok "waits on the blx04 broker" -- bash .../t1123/seq1123s.sh`; it adopted both chains
  (`chains/seq.log`, 14:38 PST). The script before this run: `/home/smarton/fasth3/data/t1123/tmp/seq1123s.sh.before-4272`.
- The sequence's lines of 13:24 and 14:11 PST ("refuses FastH3 jobs for the data folder's size") were wrong: the
  submits were refused by FastH3's own submit hold (`state/holds/blx04-brokerfix-1202.hold`, ended by itself at
  14:30 PST), not for disk. The script now quotes the refusal in the submit path's own words.
- The submit path lets one job of a task wait at a time: m025hf.2 is refused each minute while job 268 waits, and
  submits by itself after it. Rows in parallel gain no place in the line.
- **Rows left and the jobs each needs (7 of the 14 are left, 10 are needed):**
  - m025lx (Sulphur 3 + Mystic 0.25, LightX2V, 4 forwards): 1 job, job 268, submitted 14:31 PST, warm load.
  - m025hf (the same stack, HyperFlow, 8 forwards): 1 job, warm load, submits after job 268.
  - v1nlx, v1nhf (ErosMax non-Turbo, cells erosmax-*): 2 jobs each (one writes the leaf, one renders); base v1n is
    built on the CPU first (`hybrid1123.sh v1n`), once the s3m025 files are removed.
  - v1nm025lx, v1nm025hf (ErosMax + Mystic 0.25, cells erosmax-mystic-*): 2 jobs each. They do not fit: after the
    rows above 13 of 14 jobs ran. The sequence does not build base v1nm025 and ends; these two rows need 3 jobs over
    the cap (17 in all) or a follow-up task with its own job plan (named in the hand-off of run 4272).
  - If a warm job keeps only one of its two clips, that row's chain ends at its 2 jobs (code 16): name the row again
    (`seq1123s.sh <row>`), it costs one more job.
- **Wait probe:** `tt-project/t1123/wait1123.sh 4 <tt-project/state/runs/4272/seq1123v.rc>`: exit 0 on more than 4
  rows in clips/index.jsonl, on the sequence's end, or when `chains/seq.log` got no line for 30 minutes.
- **Next step at a wake:** as the run 4227 section says (speed1123.py --write; `look1123a.py s3m025`; read the sheets;
  judge by RULE.txt; ADAPTER ROWS part of TABLE.txt; notify; obligation progress; a note to sulphur only for a clean
  arm), then wait again with the first argument of `wait1123.sh` raised to the rows read. If the sequence ended
  (`seq1123v.rc`), read `chains/seq.log` and start it again only for a row that can still run.

# RUN 4227 (written 10:35 PST 12-02)

- Read: 4 of 4 rows of clips/index.jsonl. Jobs used: 5 of 14 (160, 172, 183, 194, 228). The four full-steps clips of
  Mystic on Sulphur 3 are done: TABLE.txt (state of 10:25 PST) holds all four verdicts.
- New in this run: Mystic 1.0 on Sulphur 3, hedgehog seed 44 (job 228): DOES NOT HOLD, wrong picture (by frame 8 a
  closer washed-out shot with a mesh pattern, the hedgehog's face melted; scene detector: no cut, flags at frames 4, 9,
  11 inside its first-30-frames guard; the reference cuts at 4.75 s). `ttp notify` sent, obligation progress recorded
  on o426, o425, o423, o408, o379 at 10:27 PST (next due by 12:25 PST). No note to sulphur: no arm is clean yet.
- The sequence `seq1123u` (run 4217) runs by itself: rows m025lx (LightX2V, 4 forwards) and m025hf (HyperFlow, 8
  forwards) on Sulphur 3 + Mystic 0.25 started 10:22-10:23 PST; their jobs wait behind 8 queued jobs of tasks #1143,
  #1150, #1151. Then the v1n and v1nm025 rows when the disk allows.
- Prepared for the adapter rows (RULE.txt):
  - `regions-adapters.json` in the output folder: regions A and B picked by `crop1123.py pick` from the clean end's
    clips (alley: /home/smarton/chat-run/hf/alley/lightx2v-alley-s6.mp4, cell `alley-t-s6`, A 640,0, B 640,256;
    hedgehog: /home/smarton/chat-run/hf/live/lx-ex4-i2v-10s-s44.mp4, cell `ex4-i-s44`, A 256,320, B 1088,320) at
    10:30 PST, before any adapter clip existed. Never re-pick these two cells.
  - `look1123a.py <stack>` (stack s3m025, v1n or v1nm025): one sheet a case and region under crops/adapters/ with the
    rows clean end / shimmer end / the same stack at full steps / each arm that exists, the frames strip, the pair
    (full steps left, arm right), the difference video, the scene detector line, the method's lines,
    numbers-adapters-<stack>.json. On the alley (text) it adds each arm's own pick (`own:<name>`). It ran clean with
    the three rows that exist (sheets crops/adapters/s3m025-*.png). Note for the reading: at frames 120-127 the
    full-steps hedgehog reference is past its cut (frame 102), so its crop shows the closer view.
- How to run a look script: from a scratch folder,
  `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I tt-project/t1123/<script>`
  (the system python3 has no numpy). `ttp obligation list` is refused inside a run: record `progress` only.
- Next step at a wake (wait: `--after 4`): `python3 tt-project/t1123/speed1123.py --write`; `look1123a.py s3m025`;
  read crops/adapters/s3m025-<case>-A.png, -B.png, -own.png (alley), -frames.png and judge each new arm by RULE.txt
  (shimmer, flicker, blur; clean / not clean / unclear; the reference is the same stack at full steps); add an
  ADAPTER ROWS part to TABLE.txt; `ttp notify`; obligation progress; a note to sulphur (files, sha256, merge order,
  strengths, settings) only for an arm with verdict `clean`; wait again with `--after` raised to the rows read.


# AFTER THE REBOOT (run 4217, written 10:05 PST 12-02): read this first, then the run 4204 section below

- blx04 rebooted at 09:51 PST: chip 18 left the PCIe bus after another task's job 200 ended (broker jobs 212-218:
  fabric check killed, two bridge resets failed, the broker's own power cycle). No job of this task was running.
  Job 210 (m100.3, queued 09:42 PST) expired in the queue: the chain counts that as no try.
- The old sequence `seq1123t` (run 4149) and chain m100 died with the host. Read-only checks at 09:59 PST passed
  (`fasth3-box-health blx04` exit 0, `ttp occupancy blx04 --step test` free, disk check 0, 565 G free, no process of
  ours left), and the same script was relaunched at 10:00 PST as **`seq1123u`** from run 4217:
  `ttp detach seq1123u --idle-ok "waits on the blx04 broker" -- bash .../t1123/seq1123s.sh`. It took the state from
  `chains/` (m100 todo, m025 ended, six adapter rows todo); m100 adopted job 210 as expired and submits m100.4,
  its third and last job (the Mystic 1.0 hedgehog clip; the leaf and the kernel cache are on disk, so the load is warm).
- Wait probe now: `ttp detach --check .../state/runs/4217/seq1123u.rc --rows .../lightx2v-10eros/clips/index.jsonl
  --after 3`. Nothing else changed: 3 rows read, 4 of 14 jobs ran, the verdicts of the run 4204 section stand.
- Run 4210 (09:55 PST, a wake with nothing new): job 183's exit 7 was the driver's own time guard after the alley
  clip, job 194 was the Mystic 0.25 row's own job. Lowering the sequence's 513 G floor (gone since run 4272) to build the next base early
  was weighed and dropped: cleanup task #1147 is open, so one model at a time stays.

# STATE (run 4204, written 09:40 PST 12-02)

**Read so far: 3 rows of `clips/index.jsonl`** (4 of 14 jobs ran: 160, 172, 183, 194). The next wait uses `--after 3`.
- Result file: `/home/smarton/fasth3/private/lightx2v-10eros/TABLE.txt` (and `README.txt`). Verdicts by
  `RULE-MYSTIC-ON-S3.txt` as written:
  - `s3m100` (Mystic 1.0 on Sulphur 3), alley seed 6, job 183: **does not hold**, wrong picture (all five strip frames
    are a texture pattern; no person, no plants). Its hedgehog clip is not rendered: job m100.3 waits to submit (FastH3's
    8 waiting places on blx04 were full from 09:10 PST on; this chain is next).
  - `s3m025` (Mystic 0.25 on Sulphur 3), job 194: alley **holds**; hedgehog **does not hold** on two small counts: the
    cut at 4.25 s (frame 102) against the reference's 4.75 s (frame 114), and mild blur on the hedgehog (window
    220,330,256, frames 24 and 60). Sign text, leaves and rabbit windows equal the reference's.
  - So no Mystic stack is named a full-steps baseline. Mystic 0.25 on Sulphur 3 is the nearest and is sharper than
    task #1143's Mystic 0.25 on ErosMax full, whose blur comes with ErosMax full itself (`numbers-stacks.json`).
- All three clips: the four speed defaults off (`SPEED-DEFAULTS.txt`, by `speed1123.py --write`). Each clip's load
  record names its own merged file (`s3m100.safetensors`, `s3m025.safetensors`); the index's `weights` field is the
  low-res weights hash, the same for every row, not the transformer file.
- Scripts of this run: `look1123m.py` (`grid` places the alley windows on frame 150, `look` makes the pairs,
  difference videos, crop sheets and `numbers-mystic-s3.json`; windows in `windows-mystic-s3.json`), `same1123.py`
  (the four hedgehog stacks on one sharpness scale, `numbers-stacks.json`, `crops/mystic-s3/ex4s-hedgehog-stacks.png`).
  Both import task #1140's `method1140.py`; run with `python -I` from a scratch folder through `fasth3-cpu`.
  The look's first centre window missed the hedgehog; the `hedgehog` (220,330,256) and `rabbit` (850,250,256) sheets
  replaced it, after the first sheets were seen. The table says so.
- Task #1143's own table uses another sharpness scale (Sulphur 3 at 1.10 and 1.45): never put its figures beside
  `same1123.py`'s in one sentence.
- Not checked: Mystic 1.0 against ComfyUI's own LoRA loader (the merge is a plain `W + strength * B@A`; at 0.25 the same
  code gives a right picture). No V5 card could be read; an older card (V2/V4) recommends 0.5-0.9.
- No note went to sulphur: no stack is clean by the rule.

**Next step at a wake (more than 3 rows in `clips/index.jsonl`):** `python3 speed1123.py --write`; add the new clips
to `look1123m.py`'s cases (the Mystic 1.0 hedgehog clip: `look` already handles `s3m100` on ex4s once the clip is
exported); read by the rule; update TABLE.txt; `ttp notify`; obligation progress on o425, o426, o423, o408, o379; wait
again with `--after` raised to the rows read. The adapter rows (m025lx, m025hf, v1nlx, v1nhf, v1nm025lx, v1nm025hf)
need a rule of their own before their first clip is opened: RULE.txt (crops for shimmer, flicker, blur) covers them;
the reference of each is the same stack at full steps.

# State at run 4180 (written 07:35 PST 12-02); still valid where the section above does not differ

**Where the rows are:** 2 of 14 jobs ran, 0 clips exported.
- m100 (`s3m100.d`): job 160 converted the model (leaf written, load 244.3 s) and ended exit 7 by my own time guard
  (`needs about 281 s, 273 s left`): planned. Job 183 (m100.2, the alley clip) was submitted 06:53 PST, place 4 at 07:30.
- m025 (`s3m025.d`): job 172 ran 07:25-07:30 PST, converted the model (load 265.5 s) and ended exit 7 the same way
  (`run.log` line 148: `T1123S out of time: s3m025-alley-10-f49-d-s6: needs about 281 s, 250 s left before the job's
  limit (load took 265.5 s)`). m025.3 (its alley clip) is held by the new gate until job 183 leaves the queue.
- `seq1123t` (run 4149's detached job, pid 1773589) is alive and owns both chains. Probe:
  `ttp detach --check .../state/runs/4149/seq1123t.rc --rows .../lightx2v-10eros/clips/index.jsonl --after <rows seen>`.

**Update of 07:20 PST (the user's order of 06:13 PST, message id 2483: the four ComfyUI-layout speed defaults):**
- Both Mystic-on-Sulphur-3 rows build with the four off: `run1123s.sh` variant d sets `MINIMAX_H3_AGMM_MODE=accurate`
  and the three matmul fidelities (to_qkv, feed-forward-up, ring attention) to `hifi4`. The update names `hifi2` as
  the off value; `hifi4` is above it, valid for `math_fidelity_from_env`, and the same as task #1140's variant d,
  whose plain Sulphur 3 clips (`s3-<case>-10-f49-d-s<seed>`) are the reference, so a pair differs in the Mystic weights
  alone. Not changed, no re-render needed.
- Proof by script from the job record: `speed1123.py [--write]` reads `switches` of each job's load row in
  `data/t1123/out/<label>/setup.jsonl` and the job id of each clip row; output in the results folder's
  `SPEED-DEFAULTS.txt`. Jobs 160 and 172: `the four speed defaults are off`. Run it again after every export; a clip
  it does not print as off is labelled no clean baseline and gets no verdict.
- At most one job of this task waits on blx04: `blx04-submit.sh` refuses (exit 75, under a flock in
  `chains/.submit.lock`) while a job with `tt-project/t1123/` in its command is in the broker's QUEUED rows. The running
  chains call the script afresh for every submit, so they took the rule without a restart (first refusal: m025.3 at
  07:30:58 PST, `job 183 of this task already waits`). A chain retries every 60 s, up to 1000 times. Price: each job
  joins the queue only once the one before it starts.
- `hybrid1123.py` and `chain1123s.sh` were committed before this run (44f1041b5aa6, fa5c9cec84ea); this run's commits:
  c8cfb5328b9d (submit gate), 0169f5024ce8 (speed1123.py).

**The look's rule is written:** `/home/smarton/fasth3/private/lightx2v-10eros/RULE-MYSTIC-ON-S3.txt`, 07:31 PST, before
any Mystic-on-Sulphur-3 clip existed, sha256 d4baa73712e47c5e0ed2377538138c0d23bb504dd3640488c215beb14f581c07. Never
rewrite it. It fixes: the reference (task #1140's `s3-<case>-10-f49-d-s<seed>`), the scene detector first
(`t1140/cut1140.py`; still windows only before a cut), the windows, the words and the verdicts (holds / does not
hold / unclear).

**Disk (07:28 PST):** my data folder holds 158 G: the two merged files (75 G) and their two leaves (76 G), which the
coming jobs read, and 7 G of kernel caches the jobs read. Nothing was free to delete; 527 G free on `/home`.

**Next step at a wake (two or more rows in `clips/index.jsonl`):** `python3 speed1123.py --write`; then per clip, by
RULE-MYSTIC-ON-S3.txt: `cut1140.py` (python -I, from another folder, through `fasth3-cpu`), `post1123s.py --look`, the
method beside task #1140's clips, pairs and crops; `ttp notify` each result; TABLE.txt; obligation progress; then wait
for the next rows with `--after` raised to the rows read.

# State at run 4149 (attempt 2, written 05:10 PST 12-02); still valid where the section above does not differ

Scope (coordinator update 03:10 PST 12-02, orders message ids 2382 and 2385; older sections below are history):
Step 1 done, Step 2 running detached. Everything below this section predates the re-scope.

**Step 1 (done, CPU only):** `/home/smarton/fasth3/private/lightx2v-10eros/BESIDE-ARMS.txt` lists the 19 front-door
clips of the chat agent to read as the as-served column (made by `beside1123.py`); notify 'beside-arms: ready from the
front door' is queued. None of those arms is rendered again.

**Step 2 (device jobs, blx04 broker only):** the add-ons on plain Sulphur 3
(`/home/smarton/models/sulphur-3/s3.safetensors`, sha256 410bfffc...c0a64, pruned ComfyUI layout).

| row | label | what | clips (10 s, 1344x768) | jobs |
|---|---|---|---|---|
| m100 | `s3m100.d` | Sulphur 3 + Mystic V5 at 1.0, 50 steps (49 forwards), speed defaults disabled | alley seed 6, hedgehog seed 44 | 3 (convert, alley, hedgehog) |
| m025 | `s3m025.d` | the same at 0.25 | the same | 3 |
| m025lx / m025hf | `s3m025lx.d` / `s3m025hf.d` | Sulphur 3 + Mystic 0.25, rebuilt as a regular H3 folder, + LightX2V (4 forwards) / HyperFlow (8 forwards) | alley seed 6, hedgehog seed 44 | 2 each |
| v1nlx / v1nhf | `v1nlx.d` / `v1nhf.d` | ErosMax (`/home/sulphur/models/v1/v1n.safetensors`) the same way | the same | 2 each |
| v1nm025lx / v1nm025hf | ... | ErosMax + Mystic 0.25 (`v1nm025.safetensors`) the same way | the same | 2 each, only if jobs are left |

Cap: 14 jobs in all (unique ids in `chains/*.ran`), 600 s preemptable jobs, never 1200. A full-steps 10 s clip is
49 forwards x about 3.5 s = about 172 s, 309 s for a warm job with its 72 s load (task #1140's job 140); a label's
first job only converts the file and writes the leaf (#1140's job 139: 287 s load, nothing rendered).

Files made (CPU, `merge1123.py`, task #1109's add, 202 of 202 Mystic targets merged, 0 skipped, records in
`/home/smarton/fasth3/data/t1123/check/`):
- `weights/s3m100.safetensors` sha256 948edd88683abb279b2fbe4229d6f8ba8326631a0d5a0ee31ee34ffeca9c1528 (40225724328 B)
- `weights/s3m025.safetensors` sha256 003bcd2ce58da905b1f40d000e1a23d68dd2c84b54b359fedf747b5c3192d937; the file was
  removed for disk at 04:51 PST and the sequence merges it again and compares the sha256 before it is used.

Step-adapter route (`hybrid1123.sh <base>`; for s3m025 task #1140's `hybrid1140.py`, read only; for v1n and v1nm025
my `hybrid1123.py`, see below): the pruned file becomes a regular H3 folder with base H3's time embedder and, for
s3m025, base H3's AdaLN projections (106 tensors). Proven for s3m025 on the CPU side:
51 AdaLN linears, worst relative error 2.14e-04 against the builder's limit 2e-3 (`check/hybrid-s3m025.SOURCE.json`;
the folder was removed for disk and is built again when its rows start). On such a folder the tree merges HyperFlow's
4 time-embedder targets onto base H3's time embedder: they are rebuilt, not left out (verify `merged_targets` = 316 in
`setup.jsonl` of the hf labels).

**The disk limit (my fault, fixed):** my merged files and the s3m025 folder took `/home/smarton/fasth3/data` to
1166 G at 04:40 PST; `harness/bin/fasth3-blx04-disk` refused every FastH3 submit over 1150 G then (1300 G since; see the run 4272
section). I removed about 100 G at
04:51 PST (the s3m025 folder, its cache folder, `s3m025.safetensors`); submits passed the disk check again from 04:52.
(Replaced in run 4272: the check's limit is 1300 G now and the gate asks the check itself, see the top section.)
`seq1123s.sh` then worked one model at a time and started nothing that would leave `/home` under 513 G free
(1150 G in the folder was about 503 G free on `/home`); it removes each leaf after its clips are exported, each merged
file once nothing needs it, each rebuilt folder after both its rows. Ledger entry #6951.

**What runs (detached, survives this run):**
- `seq1123t` (run 4149; `bash t1123/seq1123s.sh`, log `chains/seq.log`): starts and adopts the chains
  (`chain1123s.sh <row> <label> <plan> <base> <jobs>` -> `run1123s.sh` -> `drive_t1123s.py`), posts each clip
  (`post1123s.py`: difference video, strip, notify), records obligation progress every 90 ticks.
- chain m100 (`chains/m100.log`, `.state`): its first job is blx04 job 160 (submitted 05:06 PST 12-02; converts the
  file and writes the leaf, renders nothing; the alley and the hedgehog clip come from the chain's jobs 2 and 3).
- Rows m025 and base s3m025 wait for disk room by themselves (`chains/seq.log`); the smaller row (m025, 77 G) starts
  first. Nothing of mine was free to delete at 05:21 PST (45 G: the s3m100 file and the JIT cache).

**ErosMax needs its own builder (`hybrid1123.py`; `hybrid1123.sh` picks it for v1n and v1nm025):**
- Pre-check (`adaln1123.py`, `check/adaln1123.json`), the same numbers for v1n and v1nm025: base H3's 51 AdaLN
  linears against the file's table form differ by 4.78e-02 at worst, 3.29e-02 in the median, 51 of 51 over the stock
  builder's 2e-3; against Sulphur 3's the same. ErosMax's training moved the AdaLN path, so `hybrid1140.py` stops
  on these files and base H3's linears do not stand for the file's (for Sulphur 3 and s3 + Mystic they do: 2.14e-04).
- `hybrid1123.py` writes the folder's 51 linears from the file itself. Form `refit+base`:
  `W = W8 @ Q.T @ B + W_base (I - P)`, `b = b8 + W8 @ c - W @ mean`, with B and mean the file's `adaln_basis` and
  `adaln_mean`, P the projector on B's rows, and Q (8x8), c a least-squares fit of the file's table from base H3's
  curve on the table's 1025 grid points. Why the fit: the table is not the curve's plain coordinates on the basis
  (2.0 % apart; the fit leaves 0.16 %; Q is near the identity on the 4 strong directions and flips the sign of the
  4 weak ones). Why base H3's linear outside the 8 directions: pruning dropped ErosMax's own, Sulphur 3 keeps base
  H3's there, and it lets HyperFlow's time-embedder change reach the AdaLN at full width.
- All-51 dry check on v1n (run 4149 `dry1123b.log`): worst relative error 8.01e-04, median 7.62e-04, worst grid
  point 1.03e-03 against the file's table form (the 8 directions alone: 1.63e-04; without the fit 2.82e-03).
  `LIMIT` is 2e-3, the stock builder's. Each built folder records its rows in `chains/hybrid-<base>.SOURCE.json`.
- Limits of this build, to write on every v1n / v1nm025 adapter clip: on the file's own timesteps it matches the file
  within the number above; where an adapter moves the time embedding (HyperFlow's 4 targets) the answer outside the
  8 directions is base H3's, not ErosMax's, which no file holds. For serving ErosMax with LightX2V (no time-embedder
  targets) the exact route is to merge the adapter's 312 targets into the pruned file and keep the table: not built
  here, goes into the note to sulphur.

**Next step at a wake:** `tail chains/seq.log`; for each exported clip (rows in
`/home/smarton/fasth3/private/lightx2v-10eros/clips/index.jsonl`): write that look's rule into the folder before opening
the clips, then `post1123s.py --look`, the model accuracy method (`/home/smarton/chat-run/method.py`, `first.py`,
`dark.py`) beside task #1140's `s3.d` clips (`/home/smarton/fasth3/private/sulphur3/`), task #1143's ErosMax full-steps
clips (`/home/smarton/fasth3/private/full-steps/`) and the front-door clips of BESIDE-ARMS.txt; TABLE.txt; say which
stack holds at full steps; `ttp note --to sulphur` with files, sha256, merge order, strengths, settings and counts;
obligation progress on o379 o408 o423 o425 o426 at least every 2 h, receipts once the deliverable is checked.

# HISTORY (attempt 1 and run 4125; superseded by the section above)


## Labels (run1123.sh)

| label | weights | adapter | forwards | attention | low-res first steps |
| --- | --- | --- | --- | --- | --- |
| a1 | v1n (10Eros-Max non-Turbo) | LightX2V fl2v v1.3, merged in memory by the driver's rig | 4 | every forward dense (`H3_SOL_ATTN=0`) | none (`MINIMAX_H3_LOWRES_STEPS=0`) |
| a1s | same | same | 4 | as served for a judged file: Sol, preset lightx2v | tree default |
| a2, a2s | v1nm025 (Mystic 0.25 fused) | same | 4 | as a1, a1s | as a1, a1s |
| lx | base H3 | LightX2V fl2v v1.3 (the tree's own Turbo pipeline) | 4 | every forward dense | none |
| t8 | v1t (10Eros-Max Turbo) | none | 8 | every forward dense | none |
| a3, a4 | v1n, v1nm025 | HyperFlow v1.0 | 8 | dense | none: not built yet (see below) |
| a5 | base H3 + LightX2V 0.75 + Mystic 1.0 | | 12 res_multistep | | not built: the tree has no res_multistep sampler |

Shifts: a1, a2, lx run 6/3 with 5 scheduler points (4 forwards); t8 runs 12/3 with 9 points (8 forwards). Euler, no CFG.

## Findings so far

- The tree's Turbo pipeline skips its adapter merge when `H3_TRANSFORMER_FILE` is set (`_read_transformer_state` calls
  `_read_safetensors(self.transformer_subfolder)` only when `transformer_file is None`). So a1 and a2 run through a rig in
  the driver (`AdapterOnFile` in drive_t1123.py). Serving needs either that merge in tt-metal or a file with the adapter
  fused in beforehand.
- CPU merge check (check1123.py, `data/t1123/check/a1.json`): v1n converts to 635 tensors; LightX2V fl2v v1.3 merges 312 of
  312 targets, none missing, no shape mismatch, no time keys. Three merged tensors' sha16 (the device rig prints the same
  three): `token_refiner.refiner_blocks.0.attn.to_k.weight` 0216c0851338726d, `transformer_blocks.30.attn.to_k.weight`
  de44c82040f4e155, `transformer_blocks.9.ff.net.2.weight` ed9e60d0697ba7a9.
- The pruned comfy files (v1n, v1t, v1nm025) carry only `adaln_t_table` [1025, 8], no `time_embedder`. HyperFlow's two-time
  blend and its `time_embedder` / `endpoint_time_embedder` adapter keys have no target on them. a3 and a4 need either a
  hybrid (base H3 layout with the file's non-time weights swapped in, valid only if the file's table equals base H3's time
  path) or a tt-metal change. Not decided yet.

# STATE at the stop (23:25 PST 12-01): PAUSED by the user's order of 22:50 PST 12-01 (message id 2334)

User's words (verbatim): "Stop using sulphur/eros/mystic!! Get the lightx2v and hyperflow to work correctly first before
worrying about sulphur and variants!" Nothing here continues until the user goes back to the variants
(`state/user-restart-variants`). No clip of any arm was rendered, read or measured: both broker jobs were cancelled while
still queued. No note went to sulphur.

What was stopped (23:21-23:23 PST 12-01):
- detached chains `chain1123-a1b` and `chain1123-lx` stopped with `ttp detach --stop` (rc 137 each);
- broker jobs 102 (a1) and 104 (lx) cancelled with `tt-device-mcp kill`, both still queued, 0 device seconds used;
- chain state files renamed to `chain1123-<label>.state.stopped-2334`, so a relaunch submits fresh jobs.

What exists (kept):
- Output folder `/home/smarton/fasth3/private/lightx2v-10eros/`: `RULE.txt` (sha256 75f31cd75a33591d..., written 22:45 PST
  12-01 before any clip; never rewrite) and empty `clips/ crops/ pairs/ strips/`. No clip, no TABLE.txt, no README.
- Working data `/home/smarton/fasth3/data/t1123/` (7.2 G, ledger #6925): `tree-2c54fa19e0ee` (ltx-rt tree copy),
  `cases.json` (ex1-ex4 prompts and start frames), `frames/`, `jit/`, `dit_cache*/`, `check/a1.json` (CPU merge check),
  `check/mod-v1n.json` (time-path check), `check/v1nm025.sha256`. `out/` is empty. No fused file was written: the adapter is
  merged in memory by the driver.
- Scripts here (committed): `drive_t1123.py` (the `AdapterOnFile` rig that merges an adapter onto a transformer file),
  `run1123.sh`, `chain1123.sh`, `post1123.py`, `crop1123.py`, `strip1123.py`, `pair1123.sh`, `check1123.py`, `mod1123.py`,
  `modb1123.py`, `meta1123.py`, `prep1123.sh`, `blx04-submit.sh`.
- Weights, read only (sha256):
  - `/home/sulphur/models/v1/v1n.safetensors` a4c8fcefca0628f717ddfc91cadbce7bbef6a7da1fd470d144d81ef3ca4de33f (10Eros-Max non-Turbo)
  - `/home/sulphur/models/v1/v1nm025.safetensors` 7215ea7012f317e646888da6ef4422fb51161505b03a5987120c60cc097811fc (Mystic 0.25 fused)
  - `/home/sulphur/models/v1/v1t.safetensors` 204b9a5de0284e15f9c539a67bb82cf8cd39a8050041d0c859aae7cfbbdb476b (Turbo)
  - `/home/sulphur/models/mystic-h3/MysticXXX_MMH3-V5.safetensors` 4168917daeb6e570a004bc6994f73d091b9f3e887f7e946bd00c0f2f7573e5f3
  - `/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors` 97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b
  - `.../minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors` e470d3043fb3b8b4f8f77be39e3498071d18f09fd8658150eeb5bc6bb9a32d43
  - `.../minimax_h3_hyperflow_8step_v1.0.safetensors` 9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447

What was next (when the user goes back to the variants): relaunch `chain1123.sh <commit> a1 <plan> <optional>` and `... lx ...`
with `ttp detach <name> --idle-ok "waits on the blx04 broker"` (plans in `chain1123-<label>.log`), then steps 1-4 of
"Next step" below. Check first that ltx-rt has not moved past 2c54fa19 in a way that changes LightX2V or HyperFlow on base
H3: the base-model work ordered by message id 2334 may change the clean end.

## More findings (CPU only, no clip)

- a3/a4 (HyperFlow on the pruned files) is feasible as a hybrid: `mod1123.py` on v1n (`check/mod-v1n.json`) shows the file's
  `adaln_mean + adaln_t_table @ adaln_basis` equals base H3's `silu(time_embedder(t))` within 0.6 % (1.9 % centred), and
  `modb1123.py` shows block 0's AdaLN output of the file against base H3 at t = 0, 0.068, 0.5, 0.93, 1.0 differs by 3.5, 2.9,
  2.9, 3.4, 3.8 %. The elementwise weight check (B) fails (rel 1.84-1.92) only because columns 4-7 of the file's 8-input
  AdaLN weights are sign-flipped against the stored basis, and those columns carry almost none of the curve (table column
  rms 0.223, 0.065, 0.024, 0.014, 0.001, 0.001, 0.000, 0.000). So 10Eros-Max kept base H3's time path nearly unchanged.
  Hybrid rig, not built: base layout with base H3's time embedder, the file's non-time weights swapped in before the
  HyperFlow merge, AdaLN linears unfolded to 2688 inputs (`W = W_base + (W_file[:, :4] - W_base @ B4.T) @ B4`,
  `b = b_file - W @ mean`, B4 = first 4 rows of `adaln_basis`). In the tree this is a tt-metal change: HyperFlow needs the
  full time path, which pruned files drop. Not run on v1nm025.
- a5 (Mystic author's recipe, 12 res_multistep steps): the tree has no res_multistep sampler. Not built.
- Reuse found: t1109's `s000-f8-d-s42` and `-s43` in `/home/smarton/fasth3/private/fine-noise/repaint-ltx-rt/clips/` are an
  exact match for "v1t Turbo, 8 forwards, every forward dense, no low-res first steps, ex4 start frame, seeds 42 and 43"
  (same tree, build, prompt, frame, shifts 12/3, export). Not opened by this task.

## Sources read (cards and repos, 23:15-23:30 PST 12-01), beside what we run

| item | vendor says (source) | this tree / this task |
| --- | --- | --- |
| LightX2V 4-step: forwards | 4 (github.com/ModelTC/Minimax-H3-Turbo README, "Recommended inference steps (NFE)"); the script passes `inference_steps + 1` scheduler points (inference_minimax_h3.py) | 4 forwards, 5 points |
| LightX2V sampler, CFG | pipeline's own `MiniMaxH3Scheduler`; ComfyUI doc: "Sampler defaults to `euler`"; no CFG input | Euler, no CFG |
| LightX2V shift video/audio | FL2VA 4-step v1.0 768p "6 / 3"; Ref2VA 4-step v0.1 "12 / 3"; script defaults 12 / 3 (README, inference_minimax_h3.py). The v1.3 fl2v file and the v1.0 768p ref2v file are in the HF file list but in no table: their shift is not stated | fl2v 6 / 3, ref2v 12 / 3 |
| LightX2V strength | multiplier `lora_scale * lora_alpha / rank`, `--lora-scale` 1.0, `--lora-alpha` default 8, 128 on the v1.0 768p command; the script takes alpha from the flag only (inference_minimax_h3.py, DIFFUSERS_SETUP_AND_INFERENCE.md) | `meta1123.py`: every file has rank 128; metadata alpha is 128 in fl2v v1.0 and 8 in fl2v v1.2, v1.3 and both ref2v files; `h3_adapter_loader.py` reads the metadata alpha, so v1.3 merges at 8/128 = 0.0625, the same as the official script's default |
| LightX2V's own repo (github.com/ModelTC/LightX2V scripts/minimax_h3/README.md and configs/minimax_h3/distill/4steps/) | fl2v 4-step v1.0 768p: `"infer_steps": 4`, `"video_flow_shift": 6.0`, `"audio_flow_shift": 3.0`, `"scheduler_type": "euler"`, `"strength": 1.0`, `"alpha": 128`; fl2v 8-step v1.2: "eight Euler steps, shifts 12/3 and strength=1"; ref2v 4-step v0.1: 12.0 / 3.0, alpha 8; alpha precedence: "per-layer alpha tensors first, file metadata alpha second, and `lora_configs[].alpha` only if neither is embedded". The fl2v 4-step v1.2 and v1.3 files and the ref2v 4-step v1.0 768p file are named nowhere | same alpha precedence in `h3_adapter_loader.py`. Open: no vendor page gives the shift of fl2v 4-step v1.3; our 6 / 3 is the v1.0 768p row carried over |
| LightX2V on fine-tuned H3 files | not stated | untested (the paused arms a1, a2) |
| HyperFlow forwards and grid | "8 forward passes on a fixed sigma grid stored in the file (video shift 12, audio shift 3)"; `DEFAULT_SIGMAS_8STEP = (1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0)`; "Do not pass `num_inference_steps`" (github.com/Video-Rebirth/hyperflow README, src/hyperflow_h3/schedule.py) | our file's header holds the same nine values, shifts 12.0 / 3.0, `hyperflow_gate` 0.25, rank and alpha 256, 316 targets, base revision 83db0c0efe6ef9824e0e194be110346c0a9542ed |
| HyperFlow loading | `TwoTimeEmbedder` wraps the base `time_embedder` and adds a LoRA'd copy for the endpoint r = 1 - sigma_next; LoRA on attention, feed-forward and both time embedders; "load it with `load_hyperflow_lora`, not diffusers' `load_lora_adapter`"; conditioning rows keep r = t (README, blocks.py) | the tree's `hyperflow_minimax_h3.py` contract; not compared line by line by this task (task #1124's R1 is the reference run) |
| HyperFlow sampler, CFG | official Euler block unchanged; one forward a step, no CFG | Euler, no CFG |
| HyperFlow on fine-tuned or pruned files, ComfyUI | not stated; "There is no official custom node for comfyUI currently." (HF VideoRebirthAI/hyperflow discussion 7) | not possible in the tree on pruned files (no time embedder) |
| 10Eros-Max (HF TenStrip/10Eros-Max) | Turbo files "have a hybrid turbo delta fusion baked in"; samplers listed for beta_5: "Euler/simple 4-8 steps", "res_multistep/simple 6-8 steps (my go-to for best motion quality)"; "12/3 shift, 8 step Euler/Simple or Er/SGM" for 8stepTurbo versions; beta_7 "prone to 'flickering' in the background"; Turbo "some more jagged noise"; non-Turbo steps and speed-adapter strength not stated | served Turbo: 8 forwards, Euler, 12/3 |
| Mystic V5 | no V5 card readable without a login (HF yufusoft/MysticXXX_MMH3-V5: "No model card"; civitai search: HTTP 403). A re-upload's V2/V4 card (HF lynaNSFW/mysticxxx_MM_H3): "Recommended strength: 0.5 - 0.9 (I usually run 0.75-0.8)", "Turbo LoRAs can change the look, adjust strength as needed." | the a5 recipe (LightX2V 0.75 + Mystic 1.0, 12 res_multistep) comes from the chat, not from a page I could read |

Adapter files against the authors' published files (23:35 PST 12-01; Hugging Face file lists read without a login, our
files hashed again on disk: `/home/smarton/fasth3/data/t1123/check/adapters.sha256`). sha256 and size are equal for:
- HyperFlow 8step v1.0 (`VideoRebirthAI/hyperflow`): 9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447, 2795328008 B.
- LightX2V fl2v 4step v1.3 768p bf16 (`lightx2v/Minimax-h3-Turbo`): 97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b, 1383677808 B.
- LightX2V ref2v 4step v1.0 768p bf16 (same repo): e470d3043fb3b8b4f8f77be39e3498071d18f09fd8658150eeb5bc6bb9a32d43, 1383677808 B.
- LightX2V fl2v 4step v1.0 768p (same repo): 1bdabc2e... as in the list (our copy's hash from the earlier check, not rehashed here).
This says the files are the authors'. It says nothing about how the tree applies them: no clip and no CPU comparison
by this task (task #1124 holds the CPU references).

## Jobs (blx04 broker)

- 102: a1, submitted 23:06 PST 12-01 by detached chain `chain1123-a1b`. Plan ex4 start frame and text, seeds 42 and 43;
  optional ex1-ex3. Cancelled while queued at 23:23 PST 12-01 (the stop).
- 104: lx (LightX2V on base H3, the clean end), submitted 23:10 PST 12-01 by detached chain `chain1123-lx`. Cancelled
  while queued at 23:23 PST 12-01 (the stop).

Each chain writes `chain1123-<label>.{log,jobs,results,ran,post.log}` here, and after each job exports what the job kept
(post1123.py: x264 veryfast crf 17 from the lossless frames, strip, index row in `clips/index.jsonl`, then the frames are
deleted).

## Next step (held by the stop; see STATE above)

1. When a job ends: `data/t1123/out/<label>/setup.jsonl` (rig: merged 312, the three shas above), `renders.jsonl`,
   `chain1123-<label>.results`, `chain1123-<label>.post.log`. A failed job: quote the last 20 log lines and first error line.
2. Regions: `crop1123.py pick <lx clip> <cell> regions.json` on the clean end's clip of each cell (cell = `ex<N>-<i|t>-s<seed>`),
   before the arm's clip is opened; then `crop1123.py cut` for lx, t8 and the arm; `pair1123.sh` for the side-by-side pairs.
3. First note to sulphur once a1's first clips exist; `ttp notify` each result.
4. Then a2, t8, a1s/a2s, a3/a4 decision, a5 (unrunnable unless a res_multistep sampler is a few lines).

## Run 4125 (attempt 2, 01:30-01:55 PST 12-02): the new order (message id 2377) is not in the rules yet, still held

The spec update re-scopes the task to the stack the user ordered in message id 2377 ("make eros and mystic checkbox
options on top of h3 sulphur, so they can be tried individually and stacked."): base H3 + one step adapter (LightX2V at 4
forwards or HyperFlow at 8) + Mystic and Eros as add-ons, alone or together.

Nothing was rendered, merged, read or sent in this run. Why:

- The binding Restrictions still carry "Base models first" (user msg #2334), `Until probe: test -e state/user-restart-variants`.
  At 01:50 PST: `tt-project/state/user-restart-variants` absent; `grep -c 2377 tt-project/harness/CHARTER.md` = 0 (file
  last written 23:17 PST 12-01); `tt-project/state/charter-approved/` holds only the #2312 and #2263 exceptions.
- In the record of message id 2377 (`ttp said`) the user's own words are the questions and the checkbox order; the
  sentence that the stop is lifted is the chat agent's. The coordinator's memory entries read the message as a scoped
  lift, but no exception reached the charter, and the Restrictions override the task text.
- Sibling task #1125 (run 4126) held on the same facts.
- Sent at about 01:45 PST: `ttp note "missing-entry: tt-project/harness/CHARTER.md Restrictions | an exception to the
  base-models-first item (user msg #2334) for the Mystic and Eros stack ... | order #2377"`.

The hold ends when either exists: the marker `tt-project/state/user-restart-variants`, or a Restrictions exception to
"Base models first" that names message id 2377.

First steps on a lift (the update's order; cells in brackets):

1. `tt-device-mcp status`, `ttp occupancy blx04 --step test`, `tt-project/harness/templates/device-lint.sh blx04 ...` on
   the job script. Jobs queue behind the base-model jobs of tasks #1122, #1124, #1131, #1136.
2. The tree copy `data/t1123/tree-2c54fa19e0ee` is behind ltx-rt (81d383b479ef at 01:49 PST: "HyperFlow runs full
   attention at full resolution unless a request asks", plus the first_hold and anchor commits). Make a fresh tree copy at
   the ltx-rt tip that holds the HyperFlow fix before any HyperFlow arm, and set `H3_SOL_ATTN=0`, `MINIMAX_H3_LOWRES_STEPS=0`.
3. LoRA merges only, on base H3 (no Eros file): Mystic V5 on LightX2V at 4 forwards [mystic-lx4-ex4, mystic-lx4-text] and
   on HyperFlow at 8 [mystic-hf8-ex4, mystic-hf8-text]; ex4 hedgehog start frame seed 44 and the 10 s text cell seed 42,
   1344x768; beside plain LightX2V, plain HyperFlow and today's served Mystic from the same start noise. Author's
   strengths first (LightX2V 0.75 + Mystic 1.0), then our served LightX2V strength if it differs. `drive_t1123.py`'s
   `AdapterOnFile` rig takes a second adapter with a few lines (it merges one today).
4. Eros alone on each adapter [eros-lx4-ex4, eros-hf8-ex4]: LightX2V on v1n merges 312 of 312 (on record above); the
   HyperFlow arm needs the hybrid (base layout + v1n's non-time weights), not built. Then both [both-lx4-ex4, both-hf8-ex4].
5. Note to sulphur [sulphur-note]: files, sha256, merge order, strengths, the merged and skipped counts on the pruned layout.
