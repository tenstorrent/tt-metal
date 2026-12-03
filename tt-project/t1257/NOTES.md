# t1257 notes (the one state file; after a compact read only this)

Task: ONE comparison. ex4, both pictures as plain references (ref2va), base H3 + LightX2V ref2v adapter
(sha256 e470d3043fb3), 4 forwards, shifts 12.0 / 3.0, seed 44, 1344x768, 158 frames, same start noise:
tt-metal main ef845e9eb28a against task 1227's clip from ltx-rt 51a4e808fa4c. No code change (no_push).
Limits: at most 2 blx04 jobs, 20 box-minutes, broker only, --preemptable, TIMEOUT 600 (never 1200).
Line: submit only when no job of tasks 1249, 1252 is queued; jobs of 1253 and 1260 go ahead of mine.

Rule: RULE.txt (written by run 4587 before any clip was opened; never rewrite). sha256 in RULE.sha256.
'same as main' = |ours - main| <= 10 grey levels of mean luma at frames 0, 40, 79, 120, 157 and in the clip mean,
measured on the x264 veryfast crf 17 export (no sharpen) of each clip's lossless frames.

## Arms and load lines
- ours: /home/smarton/fasth3/data/t1227/out/lxd/lxd-fp-d-s44.{yuv,json} (blx04 job 477, ltx-rt 51a4e808fa4c).
  MINIMAX_H3_DYNAMIC_LENGTH=0 (bucketed, 52206 rows padded to rung 55296); the four matmul switches
  (MINIMAX_H3_AGMM_MODE, MINIMAX_H3_QKV_MM_FIDELITY, MINIMAX_H3_FF_UP_MM_FIDELITY, MINIMAX_H3_SDPA_MM_FIDELITY)
  not set: tree defaults (fused agmm, ff1 HiFi2, qkv HiFi2, sdpa None); H3_SOL_ATTN=1 preset lightx2v-ref but
  the request ran dense (dddd); VAE encoder FLOAT32. NOT set like main.
  Noise sha (16 hex): condition bb5ae374fa281492, video 3a79a1344335e8ff, audio 8ec790e85d6999d8.
- main (job 1): main ef845e9eb28a as main's own adapter test builds ref2va: bucket_denoise=False,
  trace_audio=False, dit_fsdp=None; MINIMAX_H3_DYNAMIC_LENGTH unset (unbucketed, exact 52206 rows); the four
  matmul switches unset (main's built-in balanced / HiFi2); no sparse attention; bf16 VAE encoder.
  Weight leaf: the serving-built resident leaf of the same name and key, read through links (no build).
- deciding job (job 2, only if main differs from ours): ltx-rt 51a4e808fa4c set like main
  (MINIMAX_H3_AGMM_MODE=balanced, three fidelities hifi2, H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0,
  MINIMAX_H3_STEP_CACHE=0, MINIMAX_H3_ADALN_PRECOMPUTE=0, H3_VAE_ENCODER_BF16=1, unbucketed by kwargs).
  Only such an arm differing from main may be called 'our device path'; else 'not decided: the arm was not
  set like main'.

## Layout
- build (read only): tt-project/worktrees/t1205-main at ef845e9eb28a (t1205/build1205.done = 0).
- data: /home/smarton/fasth3/data/t1257 (tree-main-ef845e9eb28a = git archive of main; jit-main = copy of
  t1200's; dit_cache-main/minimax-h3 = links to leaves; frames/, cases.json, out/).
- scripts here: prep1257.sh, drive_main1257.py, runm1257.sh, blx04-submit.sh, chain1257.sh.

## Run 4587's outside actions (for the hand-off)
Reads only (t1227, t1186, t1205 scripts; t1200/t1205/t1108/t1060 dit_cache dirs; df /home) and it wrote
RULE.txt and RULE.sha256 here. No job, no ledger entry.

## Disclosures for the hand-off
(a) RULE.txt says main's "own converted weight leaf"; main read the serving-built leaf of the same name/key.
(b) main's default line for ref2va on a 4x8 (dynamic length + FSDP) not run: its FSDP leaf exists nowhere.
(c) model's own or shared device path stays open if both read dark (no CPU reference at this size allowed).
(d) main's 768p working point uses video shift 6.0; the comparison keeps the request's 12.0 on both sides.
Spec cells not run under the one-comparison bound: four-off, length, rung-pair, half-size-158, second-seed, fix.

## Log
- 12-03 12:50 PST: nothing submitted yet; writing prep and drivers.
- 12-03 13:20 PST: prep done (data folder /home/smarton/fasth3/data/t1257, 7.3 G, 5 leaves in dit_cache-main, transformer leaf = per-file links to the serving-built leaf of the same name and key); blx04 ledger entry 7217; 469 G free on /home.
- CPU noise check passed: main's own draw at seed 44 gives condition bb5ae374fa281492 / video 3a79a1344335e8ff / audio 8ec790e85d6999d8 = ours (t1227 fp-d). No noise injection.
- main's resolver: kwargs bucket_denoise=False, trace_audio=False, dit_fsdp=None and MINIMAX_H3_DYNAMIC_LENGTH unset -> eager, unbucketed (52206 rows), non-dynamic, resident leaf. Load path: pipelines/residency.py -> cache.load_model (patched by the driver); cache key has no suffix.
- drive_main1257.py and runm1257.sh written; killscan clean; collect check passed (1 test), `runm1257.sh <sha> check` says inputs ok.
- next: blx04-submit.sh, chain1257.sh, gates, tp-commit, submit job 1 (main ef845e9eb28a370e7f7c19f3cba6dd46803dddc5), LINE note, hand off waiting on chain .done.

## Run 4617 (after the 13:16 PST reboot), real PST stamps
- 13:16 PST: host rebooted (broker power cycle, 1 of 32 chips off the bus). Run 4600's chain died before any submit
  (m1.state had only refused tries). Inputs re-checked after the reboot: runm1257.sh check -> "inputs ok"; data folder intact.
- blx04-submit.sh: the line rule now also waits for RUNNING jobs of tasks 1249, 1252, 1253, 1260 (requeue Update).
- Chain m1 relaunched from run 4617 with ttp detach (pid 1262794; log and rc: tt-project/state/runs/4617/m1.log, m1.rc).
  Job 1 of 2 = blx04 job 514 (main arm, tt-metal main ef845e9eb28a, 600 s preemptable), submitted 13:30:46 PST,
  position 2 then; 13:35 PST: first in the queue, not started. LINE note sent 13:32 PST.
- post1257.sh + post1257.py written and dry-run (our clip against itself: 'same as main', differences 0.0; test folder removed).
  Run: tt-project/harness/bin/fasth3-cpu bash tt-project/t1257/post1257.sh
  Outputs: /home/smarton/fasth3/data/t1257/out/cmp/{TABLE.txt,rows.json,sheet.png,pair.mp4,ours-crf17.mp4,main-crf17.mp4}
  or NOCLIP.txt when the job left no clip (then: last 20 lines + first error line of out/main-fp-d/batch/run.log).
- Hand-off: waiting on tt-project/state/runs/4617/m1.rc (ttp detach --check), on_pass_cmd = the post script.
- NEXT WAKE: tail -n 5 m1.results; cat m1.done; read cmp/TABLE.txt (10 lines) and look at cmp/sheet.png; apply RULE.txt.
  same as main -> write up (M:/J:/P:/X:), add the row to /home/smarton/fasth3/private/lx-ref-dark/index.html, receipt o413, end.
  ours differs -> 'not decided: the arm was not set like main'; deciding job 2 = ltx-rt 51a4e808fa4c set like main
  (env in "Load lines" above; templates t1200/runo1200.sh, t1227/run1227.sh), only if a job and box-minutes are left; else X:.
  Job failed/cut (exit 7) -> a rerun is job 2 (kernel cache kept), then the deciding job goes to X:.
  Then tp-commit m1.* chain files + NOTES.md (chain ended), tp-commit --check.

## Card read (step 1, done 13:40 PST 12-03, web only, no device)
- Repo: https://huggingface.co/lightx2v/Minimax-h3-Turbo ; its file list has minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors (1.38 GB).
- The card and the ModelTC/MiniMax-H3-Turbo README give no row for this file: trained size and length are not stated.
  Nearest row, "Ref2VA Turbo 4-step v0.1": training resolution 544p, mixed aspect ratio, shifts 12 / 3, 4 steps.
  "768p / 1344x768" with shifts 6 / 3 appears only on the FL2VA 768p rows. Frame rule 17n+5 at 24 fps, default 5 s (124 frames).
  Nothing on darkening, brightness or long clips. Reference pictures: the authors trained with resize mode "match".
- So the card neither supports nor rules out "the model's own" at 1344x768 x 158; the main comparison (job 514) stays the test.

## Run 4623 (13:38 PST 12-03)
- The hand-off of run 4617 was not taken: an on_pass_cmd must itself write a done hand-off, and this wake has to judge
  (the look, the rule, the page row, maybe the deciding job). So: NO on_pass_cmd. The wake runs the post script itself:
  tt-project/harness/bin/fasth3-cpu bash tt-project/t1257/post1257.sh   (first step of NEXT WAKE above, before TABLE.txt)
- 13:38 PST: job 514 still first in the queue, not started. Chain m1 still runs detached (rc file: state/runs/4617/m1.rc).

## Run 4629 (14:04 PST 12-03): RESULT, same as main
- Job 514 (blx04, main ef845e9eb28a) ended completed, exit 0, 1 clip kept (1 passed); job 1 of 2, job 2 not needed and not run.
- RULE.sha256 checked before the post script: d375cfcd1007... = RULE.txt, unchanged.
- post1257.sh ran (fasth3-cpu). By RULE.txt, on the x264 veryfast crf 17 exports: SAME AS MAIN.
  mean luma at frames 0/40/79/120/157: ours 75.7/80.4/79.1/79.2/79.1; main 76.6/81.4/80.0/80.4/80.5 (largest difference 1.4);
  clip mean ours 79.2, main 80.4. Both low by the level line (more than 20 under 125.05); 0 frames under 0.85 x frame 0 on both.
  Start noise equal by hash on both sides; both 4 forwards (num_inference_steps 5), shifts 12 / 3.
- Support (not the verdict): PSNR-Y between the exports 23.6 dB mean (lowest 20.4), PCC-Y 0.913 mean (lowest 0.824): same scene,
  details differ. Our arm was not set like main, so this pixel difference is 'not decided', not 'our device path'.
  Main's frame 0 against the first picture: PSNR-Y 13.16 (ours 13.22); main lossless y0 76.6, last 80.38 (t1227's scripts).
- Look (sheet.png, ours top, main bottom): same framing and level on both, no seams or artifacts on either.
- Records: TABLE.txt and rows.json copied here; clips under /home/smarton/fasth3/data/t1257/out/{main-fp-d,cmp}.
- Page: /home/smarton/fasth3/private/lx-ref-dark/index.html has the section "Against tt-metal main", the table row
  main-fp-d and the arm section (clips/main-fp-d-s44.mp4, clips/pair-main-fp-d.mp4, look/sheet-main-fp-d.png).
- No code change. Open (X): model's own or the device path main and ltx-rt share (no CPU reference at this size);
  main's dynamic-length + FSDP line not run (no leaf); the pixel difference to main with our arm set like main (the job 2 template).
- Done: tp-commit of this file, TABLE.txt, rows.json; o413 progress; hand-off done, no_push.
