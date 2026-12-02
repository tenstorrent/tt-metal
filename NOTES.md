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
