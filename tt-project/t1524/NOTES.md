# Task 1524 notes: luma offset at frame 0 of clips with references or first + last frames

## Pass line (written 2026-12-08 11:12 EST, before any clip was opened; never rewritten)

an offset is left if frame 0 reads more than 2 grey levels from the TV-range copy of the picture on still pixels

## Step 1: the read from files (2026-12-08 11:20 EST)

Script `fit1524.py`, rows `ROWS-step1.txt` (LightX2V, HyperFlow) and `ROWS-step1-erosmax-artifact-check.txt` (one ErosMax
clip, artifact check of message id 3552 only). Clips: sulphur's, `/home/smarton/chat-run/rfl/`, case ex4, seed 44, 10 s,
1344x768, yuv420p, range tv, matrix smpte170m. Pictures: `/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/`.

Frame 0 against first.jpg. `tv` = mean of stored Y minus the TV-range copy (0.859 P + 16), divided by 0.859 (full-range
grey levels). `rgb` = sulphur's read (ffmpeg rgb24, BT.601 luma, every pixel): fit and mean difference.

| clip | still share | tv, still pixels | tv, all pixels | shadows / highlights (stored) | rgb fit | rgb mean |
|---|---|---|---|---|---|---|
| lightx2v rfl2v | 1% | -7.56 | -5.54 | -9.16 / -5.31 | 0.993 P - 5.9 | -6.75 |
| lightx2v rf2v | 1% | -6.32 | -5.62 | | 1.000 P - 6.8 | -6.83 |
| hyperflow rfl2v | 79% | -5.15 | -4.80 | -6.00 / -2.73 | 1.025 P - 9.2 | -6.02 |
| hyperflow rf2v | 70% | -4.87 | -4.48 | | 1.028 P - 9.2 | -5.68 |
| 10eros-max rfl2v (artifact check) | 83% | -7.97 | -8.06 | -7.18 / -6.02 | 1.006 P - 10.0 | -9.30 |

Last frame against last.jpg (rfl2v): lightx2v tv all -5.13, rgb 0.996 P - 5.8; hyperflow tv all -4.43, rgb 1.029 P - 9.4;
10eros-max tv all -6.84, rgb 1.014 P - 9.9. The two g15blx04-* clips read the same as their twins to the last digit.

Later frames on still pixels (tv, full range): hyperflow rfl2v f8 -7.11, f120 -7.94; hyperflow rf2v f8 -10.63, f120 -12.34;
lightx2v rfl2v f8 -13.20, f120 -14.51 (on 1% of the frame); 10eros-max rfl2v f8 -7.47, f120 -7.44.

Verdict by the pass line: MET, an offset is left. Frame 0 reads 4.5 to 5.6 grey levels (all pixels) and 4.9 to 7.6 (still
pixels) below the TV-range copy on LightX2V and HyperFlow with references. Step 2 runs.

Is it the TV range? No. Sulphur's lumafit.py decodes with ffmpeg's rgb24, which already undoes the TV range; the `rgb`
columns here reproduce their numbers to the digit (lightx2v rf2v 1.000 P - 6.8, hyperflow rf2v 1.028 P - 9.2, erosmax rfl2v
1.006 P - 10.0). A read with no mapping (stored Y minus picture) gives other numbers (-6.6, -5.6, -8.8 on all pixels,
where a faithful copy would itself read -1.9 to -1.2). What differs between their read and ours:
- their -9.2 for HyperFlow is the intercept of a fit with gain 1.028; the mean difference is -5.7 to -6.0 (shadows lose
  about 6, highlights 2 to 3: a contrast stretch around a smaller offset);
- their -13 to -16 (HyperFlow rf2v, frames 8 to 120) and -36 (LightX2V rf2v, frame 24 on) are over every pixel, moving
  ones too; on still pixels HyperFlow rf2v reads -10.6 to -12.3 and the LightX2V clip has 1% still pixels (scene moves).
- Their clips come from serving's references branch, which ships the raw device decode (no luma match, no frame-0 pin).

## Step 2 plan and facts gathered (2026-12-08 11:27 EST; no device job submitted yet)

- Sulphur's adapters (their `ltx_server/h3.py`, read only): LightX2V with references = `minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16`
  on `transformer_ref`, video shift 12, audio 3; HyperFlow with references = `minimax_h3_hyperflow_8step_v1.0`, 8 forwards,
  12 / 3, on `transformer_ref` (mode h3-hyperflow-r2v, DiT sharded with MINIMAX_H3_DIT_FSDP=1).
- In the tree (origin/ltx-rt) frame 0 is never the anchor's latent: with first + last (fl2va) the keyframes are extra
  condition rows, with references (`_call_ref2va`) anchored references are extra rows too; frame 0 is the model's
  prediction in both. No luma correction after the decode exists in the tree.
- Records for the split: task 1472 (ErosMax first + last, stored levels): export 0, keyframe encode 0, device decode
  -0.20, authors' VAE round trip of the still -0.85, model's latents -4.7 to -5.1. Base H3 start frame only: -1.4 to -2.5
  stored at frame 0 (t1494, t1224).
- Drivers to copy: `tt-project/t1124/drive_t1124.py` (fl2va, hooks at :338-371), `tt-project/t1306/drive_t1306.py`
  (ref2va, build :735, references :866, same noise :798), run1306.sh, chain1306b.sh, selftest1306.py.
- Jobs planned (blx04 broker, each at most 600 s, one in line at a time): 1 LightX2V first + last without a reference;
  2 LightX2V with a reference + first + last anchors; 3 HyperFlow with a reference. Per arm: anchor latent after encode,
  final rows before decode, raw device frames, export.
- Exact next step: write drive_t1524.py / run1524.sh / blx04-submit.sh / chain1524.sh, CPU start proof, device-lint,
  launch with `ttp detach chain1524 --idle-ok "waits on the blx04 broker"`.

## Step 2 launched (2026-12-08 12:07 EST), step 3 first note sent (12:09 EST)

- Drivers are in commit cefec318bd46 (drive_t1524.py, run1524.sh, chain1524.sh, prep1524.sh, read1524.py, spec-j1..j3.txt,
  blx04-submit.sh, selftest1524.*). CPU start proof passed for j1, j2, j3; device-lint (host g15blx04) passed; killscan clean.
- Chain: `ttp detach chain1524 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1524/chain1524.sh` (run 5697).
  Detach log `tt-project/state/runs/5697/chain1524.log`, rc file `tt-project/state/runs/5697/chain1524.rc`.
  Chain's own files: `tt-project/t1524/chain1524.{state,log,results}`, at its end `chain1524.done` (one line per job:
  `j1 id=.. rc=.. status=.. exit=..`), on a failed job `chain1524.failed` (job, id, rc, broker log, our log, arms kept).
- At 12:09 EST no device job had run: every submit is refused by the users-first gate (sulphur's hold
  `/home/smarton/sulphur/ltx-server/tt-project/state/holds/blx04-chat.test-hold`). The chain retries the submit every 60 s,
  up to 240 tries a job (4 h), then stops with rc 11. The hold is not worked around.
- Jobs (each one model load, 600 s limit, script budget 570 s, deadline 40 s before it), data in `/home/smarton/fasth3/data/t1524/`:
  - j1: LightX2V first + last adapter on `transformer`: arms `lx-fl` (first + last, no reference), `lx-f` (first only).
  - j2: LightX2V references adapter on `transformer_ref`: `lxr-rfl` (sheet + first + last anchors), `lxr-fl`, `lxr-rf`.
  - j3: HyperFlow 8 forwards on `transformer_ref`, sharded: `hfr-rfl`, `hfr-fl`.
  Per job `job-<j>/{run.last.log,run.log,arms.jsonl,done}`; per arm `<arm>/` with the clean anchor latents, the rows handed
  to the decode, the raw yuv420 device frames, a JSON side file and, if it fit, a second decode with latent 0 swapped for
  the anchor's (frames 0-24). Exit 7 = cut by the clock or a signal (kept arms stay), 6 = failed test, 3 = missing input
  (`T1524_INPUT` line), chain rc 13 = the input check failed, 11 = the box never opened.
- First note to sulphur (reply to ab375718822603d0) queued as 2109d1ed0157965d, text in `REPLY-sulphur.txt`: not the TV
  range, the offset is real (5 to 7 as a mean for LightX2V and HyperFlow), the fit, the bound from records, what to change
  in their read. The loss per stage is promised once the jobs are read.

### Next step at the wake
1. `cat tt-project/t1524/chain1524.done tt-project/t1524/chain1524.failed 2>/dev/null`; for a job with rc != 0 read
   `/home/smarton/fasth3/data/t1524/job-<j>/run.last.log` (last 20 lines, first error line) before naming a cause. No retry
   of a job that ran our script without that read; 3 device jobs in all.
2. Per arm: `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1524/read1524.py
   /home/smarton/fasth3/data/t1524/<arm> /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg`
   (latent 0 against the anchor's; raw device frames against 0.859 P + 16; the swap decode).
3. Export: encode the raw yuv of each arm on CPU as the tree does and read it with fit1524.py; export loss = that minus (2).
4. Table per arm in grey levels: anchor encode, after the last forward (latent 0 vs anchor, and the swap decode as its
   size in pixels), device decode, export. From records: device decode against the authors' -0.20, VAE round trip -0.85.
5. Second note to sulphur with the stage; hand off `done`. If the loss is in the model's latents: `continue:` follow-up for a
   CPU reference render of the authors' code with references + an anchored first frame (none on record).

## Step 2 results (2026-12-08 about 14:48 EST; device part done, CPU reads)

Job rows (blx04 broker, tree bb3645e89ac9, base H3, ex4, seed 44, 10 s 243 frames, 1344x768, same noise in a job):
- job 184 (j1, ended 13:22 EST, rc 0): LightX2V fl2v v1.3, arms lx-fl (first + last) and lx-f (first only)
- job 194 (j2, ended 13:57 EST, rc 0): LightX2V ref2v v1.0, arms lxr-rfl (sheet + first + last), lxr-fl, lxr-rf
- job 203 (j3, ended 14:42 EST, rc 0): HyperFlow 8 step v1.0 on transformer_ref, arms hfr-rfl, hfr-fl
No job failed. All 3 jobs of the spec's limit are used.

Frame 0 per arm, full-range grey levels under the TV-range copy of the picture (rows: ROWS-step2.txt from read1524.py,
ROWS-export.txt from export1524.sh + fit1524.py, host rows from host1524.py):

| arm | exported clip, all pixels | raw device frame (T) | device frame with the anchor's exact latent at 0 (S) | the model's latent 0 (T - S) | export (clip - T) |
|---|---|---|---|---|---|
| lx-fl   | -1.45 | -1.40 | -1.13 | -0.27 | -0.05 |
| lx-f    | -1.85 | -1.80 | -1.18 | -0.62 | -0.05 |
| lxr-rfl | -4.01 | -3.94 | -2.92 | -1.02 | -0.07 |
| lxr-fl  | -3.69 | -3.63 | -2.94 | -0.69 | -0.06 |
| lxr-rf  | -4.92 | -4.86 | -3.21 | -1.65 | -0.06 |
| hfr-rfl | -3.94 | -3.84 | -2.71 | -1.13 | -0.10 |
| hfr-fl  | -3.05 (raw) / -3.14 | -3.05 | -2.67 | -0.38 | -0.09 |
(The raw read leaves out a 16 px border, the clip read does not: export is 0.1 or less either way.)

Anchor encode: the first picture's condition rows handed to the decode equal its clean encoded rows (rms 0.0014, cosine
1.00000) in every arm: no loss there. Latent 0 after the last forward against those rows: mean -0.012 to +0.001, rms 0.05
to 0.09 of 1.02, cosine 0.996 to 0.999 (latent 1: 0.84 to 0.92). So the model holds latent 0 close to the anchor.

Sulphur's read on our exported clips (rgb fit, mean): lxr-rfl 0.994 P - 4.4, -5.20 (their LightX2V rfl2v 0.993 P - 5.9,
-6.75); lxr-rf 0.993 P - 5.2, -6.10 (their rf2v 1.000 P - 6.8, -6.83); hfr-rfl 1.018 P - 7.4, -5.14 (their HyperFlow rfl2v
1.025 P - 9.2, -6.02); lx-fl 1.014 P - 4.5, -2.67; lx-f 1.012 P - 4.6, -3.07; lxr-fl 0.992 P - 3.9, -4.89; hfr-fl 1.020 P -
6.8, -4.32. Last frame against last.jpg (tv, all pixels): lx-fl -0.89, lxr-rfl -3.18, lxr-fl -2.75, hfr-rfl -3.65, hfr-fl
-3.18. So our tree reproduces their offset to within 0.7 to 1.5 levels with references and reads only -1.4 to -1.8
without the references transformer.

The first frames (ramp rows of host1524.py, device frames 0-12 under the picture): on the fl2va path frame 0 is the low
point (-1.40, then -0.9, -0.8, -0.8, -0.4, 0.0 from frame 5); on the ref2va path frame 0 is the high point and the clip
falls from there: lxr-fl -3.6, -4.6, -5.7, -6.8, -7.9, -10.5 ... -21.9 at frame 12; lxr-rf -4.9, -5.0, -13.6, -16.0, -16.9
flat; hfr-rfl -3.8, -5.6, -6.2, -6.5 then flat at -6.6; hfr-fl -3.1, -4.3, -5.0, -5.7 then flat at -5.8. The swap changes
frame 0 by 0.3 to 1.65 and frames 5 on by 0.1 or less.

Why S is -2.7 to -3.2 on the ref2va path and -1.1 on the fl2va path (the same picture, the exact anchor latent at 0):
- not the picture preparation: the two paths prepare the picture with different resampling (35% of pixels differ, largest
  79) but the mean differs by 0.03; their clean rows differ by rms 0.074 (cosine 0.9974), mean -0.0002;
- on record (task 1472's answer-final.txt, the authors' decode on CPU): frame 0 of the decode also carries the latents
  that follow (there the first latent carried 3.30 and latents 1-6 carried 1.78 of 5.08). S falls with the darkness of
  the frames that follow: f8 -0.1 -> S -1.13, -0.75 -> -1.18, -5.8 -> -2.67, -6.6 -> -2.71, -12.3 -> -2.92, -14.5 ->
  -2.94, -16.9 -> -3.21.
- host1524.py checks it with the authors' VAE on CPU on our own latents (y:lxr-fl, hold:lxr-fl, y:lx-fl, m:lxr-fl);
  rows below once it has run.

Sulphur's read against the stored-Y read: the rgb mean sits a constant 1.2 below the tv read in every clip, theirs and
ours, at frame 0 and at the last frame. Measured about 14:57 EST on frame 0 of lxr-fl/frames.yuv (ffmpeg 4.4.2 on blx04):
ffmpeg's default yuv420p -> rgb24 conversion reads -1.26 levels against (Y - 16) / 0.859; `-sws_flags accurate_rnd`
-1.39; `-sws_flags accurate_rnd+full_chroma_int` +0.00. So 1.2 to 1.3 of every offset in their read is the conversion,
not the clip. This goes to sulphur as the change to their read.

Later frames, theirs against ours with their read (rgb mean, all pixels): LightX2V rfl2v f8 -14.5 / ours -13.6, f24
-22.3 / -32.0, f120 -25.5 / -35.3. Task 1313's record: LightX2V reference clips of 158 frames dim on 2 of 2 seeds and
on the CPU reference of the authors' code (there without an anchored first frame).

## Next step at the wake (2) (written 2026-12-08 14:59 EST)

Running detached: `host1524` (units y:lxr-fl hold:lxr-fl y:lx-fl m:lxr-fl; one 7-latent decode with the authors' VAE on
4 threads at nice 19 takes over 6 minutes; started 14:50 EST). Check:
`tt-project/harness/bin/ttp detach --check tt-project/state/runs/5792/host1524.rc`. Rows:
`grep -n "^(y)\|^(hold)\|^(m)\|decoded" /home/smarton/fasth3/data/t1524/host/host1524.txt | cut -c1-520`
(`host.done` in that folder is from the earlier ramp/anc call: do not use it as the marker.)
1. Copy the rows to `tt-project/t1524/ROWS-host.txt` (the whole host1524.txt), add them to this file.
2. Judge (frame 0, full-range levels under the picture; device S of lxr-fl is -2.94, of lx-fl -1.13):
   A. (y) lxr-fl authors' decode about -2.5 to -3.0, (hold) lxr-fl about -1, (y) lx-fl about -1: the authors' decoder
      itself carries the darker latents 1-6 into frame 0; the share of the following latents is (y) - (hold), the device
      decode's share is the 'device minus authors'' figure. No stage of ours loses it; the root is the darkening after
      frame 0 on the references path.
   B. (y) lxr-fl authors' about -1 and device minus authors' about -1.9: the device decode loses it on these latents;
      follow-up on the device VAE decode (`vae.decode` called from `_decode_video`, pipeline_minimax_h3.py).
   C. (hold) lxr-fl about -2.9: the ref2va path's own clean rows of the picture decode darker than the fl2va path's
      (the two paths prepare the picture differently, rows rms 0.074 apart); follow-up on the picture preparation and
      encode of `_call_ref2va`.
3. Put the sentence for the case in place of `{{HOST}}` in `REPLY2-sulphur.draft.txt`, save as `REPLY2-sulphur.txt`
   (under 4,000 characters), send with `ttp note --reply ab375718822603d0 "$(cat tt-project/t1524/REPLY2-sulphur.txt)"`,
   record the id it prints here, tp-commit.
4. result.json `done`: cells tv-range-read, offset-pair, sulphur-answer; no_push (notes, drivers, measurements only);
   follow-ups: `continue:` CPU reference render of the authors' code with references + an anchored first frame (ex4,
   seed 44; LightX2V ref2v and HyperFlow on the references transformer) to say whether the fall after frame 0 and the
   frame-0 offset are the adapters' own; and for case B or C the code follow-up named there.

### The wake's steps as commands (written 2026-12-08 15:02 EST; they replace steps 1-4 above where they differ)

Wait probe: `tt-project/t1524/wait1524.sh` (exit 0 once y:lxr-fl, hold:lxr-fl and y:lx-fl have their rows, or the job ended).
1. `python3 -I -B tt-project/t1524/finish1524.py | cut -c1-330`: copies the rows to ROWS-host.txt, prints the frame-0
   numbers, the split of the device's -2.94 and `CASE A|B|C|unclear|none yet`. For case A it writes REPLY2-sulphur.txt
   (the draft with its {{HOST}} sentence; must be under 4,000 characters) and result.caseA.json (from result.draft.json).
2. Case A: `tt-project/harness/bin/ttp note --reply ab375718822603d0 "$(cat tt-project/t1524/REPLY2-sulphur.txt)"`,
   note the id it prints here and in place of `{{ID}}` in result.caseA.json; `ttp note "t1524: second reply to sulphur
   sent (<id>): ..."`; tp-commit ROWS-host.txt, REPLY2-sulphur.txt, result.caseA.json, NOTES.md;
   `tt-project/harness/bin/tp-commit --check`; copy result.caseA.json to `$TTP_RUN_DIR/result.json`.
   If host1524 still runs its last unit (m:lxr-fl, not needed), leave it: it ends by itself.
3. Case B, C or unclear: not mechanical. Judge by the rule above, rewrite the reply's short answer and point 2, and
   name the code follow-up (B: the device VAE decode called from `_decode_video`; C: the picture preparation and
   encode of `_call_ref2va`; both in models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py). A light wake hands
   this back asking for the standard tier.
4. `none yet` with the job ended: read the last 20 lines of tt-project/state/runs/5792/host1524.log and its first
   error line before naming a cause; a unit can be run again with `ttp detach host1524b --cores 4 -- bash
   tt-project/t1524/host1524.sh <unit>` (finished units are read from their files).

## Run 5824 (12-08, 16:14 EST on): the authors' decoder rows, the swap units, the wake's one command

Read so far (authors' VAE decoder on CPU, /home/smarton/fasth3/data/t1524/host/host1524.txt, copy in ROWS-host.txt):
- (y) each clip's own latents, frame 0 under the picture: lxr-fl -2.68 (device frame -2.94, device minus authors'
  -0.26, 52.9 dB); lx-fl -0.77 (device -1.13, device minus authors' -0.36, 52.4 dB). So the device decode is not the
  stage (case B is out): the authors' decoder shows the same 1.9 levels between the two paths.
- (hold) 7 x the picture's rows is no still: -3.16 at frame 0, then -22 to -40. finish1524.py's case from it is void.
- (one) the picture's latent alone (`_decode_clip`, 1 latent -> 4 frames): -34.45 -35.20 -34.07 -32.70. No measure
  either: the decoder needs the latents behind it.
- (anc) ref2va minus fl2va rows of the same picture: rms 0.074 against 1.02 (cosine 0.9974).
- Why the rows differ (code, tree bb3645e89ac9): the fl2va path stretches the first keyframe
  (`prepare_keyframe_image(..., stretch=(i == 0))`) and encodes with `vae.encode_clips` (`_encode_keyframes`); the
  ref2va path cover-crops (references.py, `stretch=False`) and encodes with `vae.encode_clip` (`encode_references`,
  called in `_call_ref2va`). first.jpg is 1920x1088 (1.7647 against 1.75).
- The measure cover-crops the picture for every arm. Mean luma less the 16 px border: stretched picture minus
  cover-cropped -0.22 levels (per pixel they are misaligned, rms 18). So the fl2va arms (lx-fl, lx-f) read 0.22 too
  dark: against their own picture lx-fl is about -1.2 exported and -0.55 in the authors' decoder. A still-pixel read
  of an fl2va clip against the cropped picture is misaligned at the sides.

The rule for the swap units, written 16:27 EST before either row existed (it is the docstring of finish2_1524.py):
X1 = `x:lx-fl` frame 0 (ref2va rows of the picture in front of lx-fl's latents 1-6), X2 = `x:lxr-fl` frame 0 (fl2va
rows in front of lxr-fl's latents 1-6), yfl = -0.77 + 0.22, x2 = X2 + 0.22, YREF = -2.68.
rows share R = ((X1 - yfl) + (YREF - x2)) / 2, carry share K = ((x2 - yfl) + (YREF - X1)) / 2.
CASE C (the ref2va path's rows of the picture): R <= -1.0 and K > -0.6. CASE A (the decoder carries the darker frames
behind frame 0 into it): K <= -1.0 and R > -0.6. CASE M: anything else. Not mechanical: a row missing, X outside
-8..+2, or the two orders of R more than 1.0 apart. My guess before the rows: X1 -2.2 to -2.6, X2 -0.9 to -1.3 (C).

Running: detached job host1524c (run dir tt-project/state/runs/5824, log host1524c.log, rc file host1524c.rc), units
`one:lxr-fl one:lx-fl x:lx-fl x:lxr-fl`, about 27 min per x unit, ends about 17:20 EST.

The wake, once `ttp detach --check tt-project/state/runs/5824/host1524c.rc` passes (light tier is enough):
1. `bash tt-project/t1524/post2_1524.sh` : runs finish2_1524.py (case, REPLY2-sulphur.txt, result.final.json), sends
   the reply with `ttp note --reply ab375718822603d0`, puts its id in, commits. Tried with made-up rows for C, A and M.
2. Exit 0: `cp tt-project/t1524/result.final.json $TTP_RUN_DIR/result.json`, `tp-commit --check`, done.
3. Exit 3 (not mechanical, nothing sent): hand back `waiting` with `retry_after_s` 0 asking for the standard tier;
   quote the finisher's line and, for a missing row, the log's last 20 lines and first error line.
4. Exit 5: the reply went; read the id in tt-project/t1524/reply2.out, `python3 -I -B
   tt-project/t1524/finish2_1524.py --id ID`, tp-commit the files post2 names, then step 2. Exit 6: the send failed
   (reply2.failed); run post2 again once, then standard tier.

Second reply to sulphur sent: note a934c8e653185da5 (REPLY2-sulphur.txt), case A; result.final.json is the hand-off.
