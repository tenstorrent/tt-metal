# Task #1151 notes (float32 H3 VAE encoder on the landed ltx-rt head)

State at the first hand-off, 2026-12-02 about 08:55 PST. Nothing rendered yet: all device jobs wait in FastH3's
queue on blx04 behind the pairs of user msg 2483 (and blx04 is held by live streams on and off).

## What runs detached (run folder tt-project/state/runs/4224)

| chain (rc file) | what it submits | output |
| --- | --- | --- |
| t1151-lx.rc | landed head 07d96d4d2f21, LightX2V 4 forwards: arms a, b (required), then s, t, c, d, g, h, e while the 570 s last; at most 2 jobs | /home/smarton/fasth3/data/t1151/out/lx |
| t1151-hf.rc | same, HyperFlow 8 forwards: a, b, then s, t, c, d, g, h; 1 job | .../out/hf |
| t1151-gr.rc | tree 1d937cad3377 (my WIP guard commit): test_fl2va_conditioning_rows_proxy for bf16 and fp32, then one ref2va request (picture sheet + full-length reference video); at most 2 jobs | .../out/gr (guard.kept, guard.done, gr-ex4r-6-f4-pv-s44.*) |
| t1151-main.rc | tt-metal main ef845e9eb28a (worktree t1108-main): LightX2V clip (label mlx), then HyperFlow clip (mhf), one job each | .../out/mlx, .../out/mhf |
| t1151-after.rc | tt-project/t1151/after1151.sh: CPU reads as the chains end | /home/smarton/fasth3/private/darkening-proof |

Arms: a = start picture as is, b = chained second clip of a; c/d = +2 lift and its chained clip; g/h = +1; s/t =
shadow-weighted; e = start plus end frame. Six jobs at most for the task (chain1151.sh counts `*.ran`; a chain that
would be the seventh ends with FAIL=17: report what it left out).

Per chain: tt-project/t1151/<label>.{log,state,results,ran,done}. A job's record: `<label>.results`.

## What the reads write (after1151.sh, all under /home/smarton/fasth3/private/darkening-proof)

- device-lx.txt, device-hf.txt (+ .json): facts from the job records, fits by RULE.txt (M2 line, levels at 30 and
  220, mean, PSNR), drift at frames 8/24/120, the model accuracy method's forms; clips/ and sheets/ per clip.
- post.txt: pairs/ (PAIRS.txt lists them), TABLE.txt, the main comparison (tcrop.py and first.py rows, sheets/tcrop-*.jpg),
  the reference request's record lines and sheet.
- stage-e-lx.txt, enc-bias-lx.txt: the CPU report's steps (latent gain per channel, decoder part).
- tt-project/t1151/after1151.done when it has ended.

## Next steps for the wake (read and judge; nothing here is done yet)

1. `cat tt-project/t1151/*.results`, the chains' logs; a failed job: quote its last 20 log lines and first error line.
2. Guard: read .../out/gr/guard.kept for the two gains (bf16, fp32). Set FL2VA_FP32_MIN_GAIN between them (provisional
   0.990), fill BF16GAIN/FP32GAIN in the test's comment, make a clean commit in place of the WIP one
   (`SKIP=check-models-do-not-import-tests git commit`: that hook fails on ltx-rt's untouched LTX file
   models/tt_dit/tools/diffvae_bench.py:756). self_check: the bf16 value fails the bound. CPU tests by exact id,
   `ttp checks --target origin/ltx-rt`, ponytail lane (opus) on the code diff, `ttp slop --diff`, then
   `git switch -c ...-land origin/ltx-rt`, cherry-pick the code commit, count added lines, `ttp push --detach`,
   `ttp note "landed: <sha> ..."`, `ttp note --to sulphur "..."` ending `[Authored by AI]`.
3. Read TABLE.txt, the sheets (look at them) and post.txt; write REPORT.txt in the output folder: the fits beside
   jobs 132, 133, 153; whether ltx-rt is softer than main in window 1150,300,192; what each lift does (pick by
   RULE.txt); end-frame and reference requests (encoders, memory lines, sheet); the CPU report; what is not checked.
   The served-vs-dense `-d-s44` clips were rendered before the merge on the bfloat16 encoder with only sparse
   attention and low-res steps proven off: name the speed defaults still on from their records by script.
4. Trim /home/smarton/fasth3/data/t1151 (jit, jit-main, tmp, stage_e_lx tiles) and close or keep ledger entries #6965, #6966.
5. `ttp obligation progress o413 ...` and `o440 ...` every 2 h (last: see the hand-off), receipts when the report is checked.
6. `tt-project/harness/bin/tp-commit --check` lists none of t1151's files; remove tmp scratch.

## Run 4224 (2026-12-02, after the host reboot at 09:55 PST)
- Nothing had rendered before the reboot: no job of this task was ever submitted (queue gate, then the broker's recovery).
  All five detached jobs were relaunched with the same commands under run folder 4224; blx04 broker jobs 233 (lx) and
  234 (hf) were queued at 10:05 PST behind 8 jobs; gr, mlx and mhf submit when FastH3's queue gate has room.
- `t1151-prog` (tt-project/t1151/prog1151.sh, detached too) reports each finished job to o413 and o440; nothing to do for it.
- Spec update (coordinator, about 08:45 PST): the lift no longer waits for the user. Pass rule written BEFORE any lift
  clip existed: /home/smarton/fasth3/private/darkening-proof/RULE-LIFT.txt (sha256 def7a6481c2b...). Never rewrite it.
  At the judging wake, before any trim of out/: evaluate its 7 lines per form (g/h +1, c/d +2, s/t shadow) on both models.
  Lines 1, 3-6 come from device-lx.json / device-hf.json and TABLE.txt; line 2 (clipping) is not in the reads yet: count
  it from each arm's `<name>.start.png` (RGB values pushed to 255) and frame 0's stored luma outside 16-235.
  - A pass: the chosen form lands as its own small commit: in `pipeline_minimax_h3.py`, where the start picture (`image=`,
    not `last_image=`, not references) is prepared before the VAE encode; it must match `start_picture()` in
    tt-project/t1151/drive_t1151.py (full-range RGB add before the encode; shadow form `rint(3.1 - 0.0115*Y)`); on by
    default for start-frame requests, an env switch that turns it off, a CPU test by exact id, `ttp checks --target
    origin/ltx-rt` on the exact commit, one more broker job (600 s, preemptable) of the default path on the landing head
    (the update orders it; it is beyond the chain's cap of 6, so submit it with blx04-submit.sh after device lint),
    `ttp push --detach`, `ttp note "landed: ..."`, one note to sulphur with the switch name (`[Authored by AI]`).
  - A miss: nothing lands; REPORT.txt gives the forms as a proposal with the playable pairs and the fit table.
  Estimate from task 1136's numbers (not a result): +1 and +2 likely miss the 0.5 band at one end; shadow-weighted is close.
- Budget: the task had about $36 left at this hand-off. Do the guard landing and the lift verdict first, REPORT.txt next;
  keep reads narrow (TABLE.txt and post.txt before any per-clip file; one sheet per model).

## Run 4298 (2026-12-02, 13:50 to about 16:35 PST): everything read and reported except the guard

READ THIS SECTION FIRST: the sections above describe earlier runs and are done.

Done in this run:
- All five device jobs read (233 LightX2V, 234 HyperFlow, 236 reference request, 245 and 272 tt-metal main).
  `/home/smarton/fasth3/private/darkening-proof/REPORT.txt` is written: conclusion, sections 1 to 5, NOT CHECKED.
  Only its GUARD section (pointed to by section 6) is missing.
- Lift: MISS by RULE-LIFT.txt line 1 (shadow-weighted passes LightX2V, HyperFlow -0.7 at 220). Nothing lands.
  12 pairs in `pairs/`, fit table in TABLE.txt and REPORT.txt section 4.
- Step 7: `/home/smarton/fasth3/data/t1136/jit` and `.../tmp` did not exist any more (listed 16:25 PST).
- Job 236's guard half failed for the environment, not the code: python_env's diffusers 0.38.0 has no
  `autoencoder_kl_minimax_h3` (first error line: `ImportError: cannot import name 'autoencoder_kl_minimax_h3'`).
  Fix: `/home/smarton/fasth3/data/t1151/refshim/diffusers` (a link to task 1124's reference venv, diffusers
  0.40.0) first on PYTHONPATH, in the guard-only job script `tt-project/t1151/rungd1151.sh`.
- Sixth and LAST device job of this task: blx04 broker job 296 (chain `gd`, detached as gd1151 in run 4298),
  submitted 16:13 PST, 10th in the queue at 16:20 PST. It runs the test from the tree copy
  `/home/smarton/fasth3/data/t1151/tree-4ee76b186e1c` (commit 4ee76b186e1c: the gain is logged before the PCC
  check), float32 first, then bfloat16. No further device job may be submitted by this task.
- Data folder trimmed to 7.7 GB: kept `jit`, `dit_cache`, `tree-4ee76b186e1c`, `refshim`, `tmp`, `out/*/*.json`
  and logs. Scratch folder removed. `tt-project/t1151/dense_switches.py` committed in the root (74a2473ca849).
- o413 and o440: milestone receipt `report-1151` filed 16:22 PST (the report); the plain receipt is still owed,
  with the landed guard.

Next steps for the wake (once `gd1151.rc` exists):
1. Read `/home/smarton/fasth3/data/t1151/out/gd/guard.kept` (lines `job 296 fp32: ...` / `bf16: ...` with
   `fl2va conditioning rows gain: X`, the PCC and PASSED/FAILED). If the job failed: last 20 lines and first
   error line of `out/gd/guard.log` before naming a cause. No seventh job: if no device value came out, hand
   the guard back as a follow-up with the provisional bound and say so.
2. `git switch -c ttp/t1151-float32-h3-vae-encoder-on-the-landed-ltx-land origin/ltx-rt`; bring only the code:
   the comment reword in `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py` and the guard in
   `models/tt_dit/tests/models/minimax_h3/test_vae_minimax_h3.py` (`git checkout 4ee76b186e1c -- <the two files>`
   after checking origin/ltx-rt did not change them since 07d96d4d2f21). Set FL2VA_FP32_MIN_GAIN between the
   two device gains and put both values in the comment above it (BF16GAIN, FP32GAIN). One commit
   (`SKIP=check-models-do-not-import-tests git commit`).
3. CPU tests by exact id, `ttp checks --target origin/ltx-rt`, the ponytail lane, `ttp slop --diff`,
   `ttp push --detach`, `ttp note "landed: <sha> ..."`, the note to sulphur (ends `[Authored by AI]`).
   Say in the hand-off that the device values came from 4ee76b186e1c and the landed commit differs only in the
   bound's value and its comment.
4. Append the GUARD section to REPORT.txt; remove `refshim`, `jit`, `tree-4ee76b186e1c`, `dit_cache`, `tmp`
   from the data folder; plain receipts on o413 and o440; result.json `done` with the full message.

## Run 4314 (2026-12-02 about 17:05 to 17:35 PST): the guard read, the landing, the end

- blx04 job 296 (tree 4ee76b186e1c, ended 17:04 PST) on `test_fl2va_conditioning_rows_proxy`: float32 gain 0.9919,
  PCC 99.9897 %; bfloat16 gain 0.9959, PCC 99.9752 %; both passed. Kept lines: /home/smarton/fasth3/data/t1151/out/gd.
- The ordered guard cannot be built on this test's picture (uniform noise): bfloat16 reads above float32 there,
  the opposite of the hedgehog picture in the pipeline (0.9865 against 0.9928). No guard landed.
- Landed on ltx-rt: e3b106246098, the dtype comment reword only (checks passed, review lane pass, 2 lines).
  This branch's head drops the WIP guard (cb2e766b9a32) so it holds no bound that the device values contradict.
- REPORT.txt has its GUARD section; note to sulphur 8dcf54af2fd1164a; plain receipts filed on o413 and o440.
- Removed from /home/smarton/fasth3/data/t1151: jit, dit_cache, tree-4ee76b186e1c, tmp, refshim (all can be made
  again). Kept: out/, frames, cases.json, stage_e_lx (1.4 G); ledger entries #6965 and #6966 stay open for them.
- All six device jobs of the task are used. Left as a follow-up: the guard on a natural-like test picture.
