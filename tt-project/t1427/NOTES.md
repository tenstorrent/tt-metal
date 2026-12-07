# Task 1427: v1t 10 s text low-res cell, fresh look pairs (D, L, T), seeds 44/42/43, two scenes

Look-only: nothing lands on ltx-rt, no serving recipe changes (`no_push`). Obligation o569 (record progress with
`ttp obligation progress o569 "<evidence>"` at least every 2 h; `ttp obligation receipt o569 "<evidence>"` once the
pairs and ROWS notes of both scenes exist and were checked).

## State (03:45 PST 12-07, run 5164): both scenes rendered, measured, looked at and posted

- Jobs: blx04 job 487 = motion (ended 02:49 PST), job 488 = hedgehog (ended 02:55 PST); both rc 0, 9 clips each, no
  arm refused, warnings empty, first noise draw the same across the arms of a seed (T has its own second draw for
  the refine). No further device job is needed.
- Posted (03:41-03:44 PST): notes "ROWS cell-rerender motion 1/4..4/4", "ROWS cell-rerender hedgehog 1/4..4/4" and
  "PICK cell-rerender" (texts kept in `/home/smarton/fasth3/data/t1427/tmp/notes/`). `judged-mo`, `judged-hh`,
  `judged-all` exist.
- Look files (scratch, `/home/smarton/fasth3/data/t1427/tmp/look/`): sheets (frames 8/24/120/236, D | L | T), strips
  around each clip's biggest brightness step, hedgehog change maps, motion seed-43 strips (`mo-s43-<arm>-ghost.jpg`).
  Made by `look1427.sh` under `fasth3-cpu` (`look-<s>.done` = its rc).
- Reads:
  - Motion: from the same noise each arm paints a different street (PSNR 13.5-15.2 dB, PCC 0.36-0.50), so the diff
    videos and the fixed-window hair/edge ratios are not like for like; the whole-frame detail ratio is the sharpness
    row: L 0.97-1.54 of D, T 0.57-0.79 of D (T visibly softer in all 3 seeds). One-frame brightness jumps on frames
    52, 172, 196, 220 (4 + 24k) in every arm, D too, in s44 and s42: D +3.6 to +3.9, L +6.7 to +7.7, T +4.0 to +5.3
    grey levels (steps.py's read; the table's own maxima are 3.1-3.4, 5.8-6.6, 3.5-4.5). Sign text garbled in all
    arms. s43: see-through mannequins behind the glass in D and L alike. bgstab: no pair counts. T's audio 4-5 LU
    quieter than D.
  - Hedgehog: every arm sharp and clean. Still-region flicker D 0.340/0.335/0.325, L 0.381/0.382/0.368, T
    0.331/0.328/0.309. Brightness dips every 17 frames (68..187) in every arm: D -1.0 to -1.25, L -0.9 to -1.25,
    T -0.5 to -0.9. Fine dot grid of frame-to-frame change over the fur in every arm. bgstab not counted (camera
    still). L +3.4 to +4.9 and T +1.2 to +3.5 grey levels brighter than D.
  - Seconds, warm (motion / hedgehog): D 9.26 / 9.20, L 7.28 / 6.88, T 6.15 / 6.29.
- Rule: (c) no miss for L or T in either scene; (i) no pair counts; (b) not run; (w) no clip of its seeds here.
  (ii): VBench list `vb1427` (18 clips, imaging_quality, subject_consistency, background_consistency) started 03:35
  PST through `fasth3-score --list /home/smarton/fasth3/data/t1427/tmp/vb.list` (exabox Slurm); logs
  `<RES>/vb/<clip>-raw.log`; rc `tt-project/state/runs/5164/vb1427.rc`. Table: `python3 tt-project/t1427/vbrows1427.py`
  (prints it, writes `<RES>/table-vb.txt`, exit 3 while rows are missing). T is visibly softer in the motion scene, so a
  mean T minus D imaging_quality of -0.010 or lower there is a rule (ii) miss of T; L is not visibly softer anywhere.
- Pick (a proposal only): D for what users see now; of the fast arms L, not T.

## Hand-off (03:50 PST 12-07, run 5164): done, the VBench rows left to a follow-up

- The reply for the chat is `scratch/message.md` (result.json `message`). The look does not wait for VBench (spec), so
  the hand-off is `done` with rule (ii) "not scored yet".
- VBench: list vb1427 (started 03:35 PST): its copy of the 18 clips to exabox failed at about 03:49 PST (rsync rc 10,
  broken pipe; the driver's own fallback), so it scores on blx04's places one clip at a time (first clip running at
  03:51 PST, 0 of 18 rows, no rc file; about 3 min a clip, due about 04:45 PST). result.json `next_step` names
  `runs/5164/vb1427.rc`, so the daemon keeps the job.
- No arm is reported as passing its verdict (L flickers more than D, T is softer in motion, (ii) not scored): no
  default-on change is proposed; the cell stays off users until the user's own word after Steve's look.

## Next step (the follow-up: the VBench rows)

Wait on `tt-project/harness/bin/ttp detach --check tt-project/state/runs/5164/vb1427.rc`, then
`python3 tt-project/t1427/vbrows1427.py | tail -n 40`; if fewer than 18 clips are scored, start the list again (it
skips the scored clips): `ttp detach vb1427b --idle-ok "waits on exabox Slurm jobs" -- tt-project/harness/bin/fasth3-score
--list /home/smarton/fasth3/data/t1427/tmp/vb.list`. Post `ttp note "ROWS cell-rerender vbench ..."` (under 1,100
characters a part) with rule (ii) per arm and scene; a miss goes as rows with the pair paths. Nothing else is open.

## Earlier state (01:50 PST 12-07, before the jobs ran)

- Rule: `RULE.txt`, commit 27867518f4c2, before any clip. Never rewritten.
- Tree rendered: origin/ltx-rt 74d30a3909cd (copy at `/home/smarton/fasth3/data/t1427/tree-74d30a3909cd`, build
  e73131f2687c). Data folder `/home/smarton/fasth3/data/t1427`, blx04 ledger entry 7735 (expires in 14 d).
- Device jobs, blx04 broker, preemptable, 600 s, one scene each: job 487 = motion (`mo`), job 488 = hedgehog (`hh`).
  At 01:44 PST they were at places 7 and 8 behind other FastH3 jobs (first in, first out, up to 10 min a job):
  487 starts by about 02:47 PST, 488 by about 02:57 PST at the latest.
  02:06 PST wake (run 5148, probe not yet passed): both still queued, places 3 and 4, behind job 475 (running since
  02:01, 25 min cap) and jobs 485 and 486; chain pid 3354963 alive; no clip yet, nothing to judge. Same wait kept.
- Chain: `chains1427.sh`, detached as `chains1427`, pid 3354963, log and rc in `tt-project/state/runs/5140/`.
  After each scene's job it runs `post1427.sh <scene>` under `fasth3-cpu`: exports, pairs, rows, background, table,
  then a model-free `ttp note` "t1427 FILES cell-rerender <scene>" with the paths (for order o569: the page does not
  wait for my look). It writes `post-<s>.done` (the rc) and, at the end, `all.done`.
- Probe: `bash tt-project/t1427/probe1427.sh` passes when a scene's `post-<s>.done` exists and `judged-<s>` does not,
  when a chain failed, when both ended, or at the epoch in `wake-by`.
- Results: `/home/smarton/fasth3/private/lowres-first2-v1t-10s-look/2026-12-07/`
  (`pairs/<scene>-<L|T>-s<seed>.mp4`, `-diff.mp4`, `-stack.mp4`; `clips/`; `crops/`; `rows-<s>.jsonl`;
  `pairs-<s>.jsonl`; `bg/rows-<s>.jsonl`; `table-<s>.txt`; `ref-console.jsonl`). Nothing of 11-29 is touched.
- Records per clip: `/home/smarton/fasth3/data/t1427/out/<s>/<name>.json` (tree, box, date, noise sha256, seconds).
  `<s>-T-refused.txt` there if the tree refuses the 3 + 1 recipe on a text request.

## What I changed for order o569 (01:29 PST update)

No change of arms or rule. Each scene's pair files and its ROWS note go out as soon as its job ends: nothing waits
for the other scene or for VBench. The post step itself posts the paths, model-free. My pick is a proposal.

## Steps as planned before the jobs ran (done)

For each scene with `post-<s>.done` and no `judged-<s>`:
1. `tail -n 30 tt-project/t1427/post-<s>.log`; job log through the broker (`tt_device_job_logs`), first error line
   and last 20 lines if it failed. Check in the records: T ran or was refused (log line), L ran 2 of 4 forwards at
   latent 32x56, the first noise draw is the same across the arms of a seed.
2. Read `table-<s>.txt`; look at pair frames and the crop sheets; if the subject window is off, write `boxes.json`
   (keyed by the D clip's name) and rerun `rows` and `table` through `fasth3-cpu`.
3. Judge by RULE.txt; name per clip the known artifacts (blur of fine texture, shimmer on still regions, background
   repaint or drift, darkening after the first frames, a flicker step at decode joins, pulse).
4. `ttp note "ROWS cell-rerender <scene> ..."` in parts under 1,100 characters; `touch tt-project/t1427/judged-<s>`;
   `ttp obligation progress o569 "<paths>"`.
5. VBench only if `fasth3-score`'s line is free: a list of `<clip-raw.mp4> <tag> subject_consistency,background_consistency,imaging_quality <RES>/vb/<clip name>.log`,
   `ttp detach vb1427 --idle-ok "waits on exabox Slurm jobs" -- tt-project/harness/bin/fasth3-score --list <list>`.
After both: one line with the pick among D, L and T; `touch judged-all`; final `result.json` with `message`,
`cells`, `no_push`; `ttp obligation receipt o569 "<evidence>"`; remove `/tmp/t1427-*.py`.

## Model card (https://huggingface.co/TenStrip/10Eros-Max, read 12-07, not gated)

Card's words for v1.0: "Samples LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with
start at 0.2." Working setups it lists: "LCM/simple 6-8 steps (best turbo audio)", "Euler/simple 4-8 steps",
"res_multistep/simple 6-8 steps (my go-to for best motion quality)", "er_sde/beta 4 steps", "LCM/beta 4-6 steps".
Two passes: "Using an upscale pass like in the workflows is still optimal but single pass is better than the beta7
version."; "First pass MP resolution around 0.4-0.6 will produce better quality."
The card's workflow (`H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json`, read in `tt-project/t1342/ref1342.py`): shift 12/3;
pass 1 LCM, simple grid, 8 steps at 896x512; learned latent upscaler; pass 2 LCM, linear_quadratic grid, 3 steps at
denoise 0.3 at 1344x768; VSA 10%; video super resolution x1.3 and film grain after decode; quantized files.
Base model: https://huggingface.co/MiniMaxAI/MiniMax-H3 and https://github.com/MiniMax-AI/MiniMax-H3.

Differences of all three arms: dense attention (no VSA), no super resolution, no film grain, original files, Euler
instead of LCM, 4 forwards on a file the card runs at 8-12 steps (the card does list "Euler/simple 4-8 steps" as a
working setup), serving's low-fidelity matmul switches.
- D: one pass, 4 Euler forwards at full size.
- L: one pass, first 2 of 4 forwards at 2/3 size, no learned upscaler: not a card recipe.
- T: two passes like the card's workflow, but 3 small + 1 refine (card: 8 + 3), first pass at 896x512 (0.46 MP,
  inside the card's 0.4-0.6 MP), learned upscaler, Euler refine from sigma 0.719 (card: LCM, denoise 0.3).
Reasons on record: the card's 8 + 3 took 14.05 s against 9.27 s (`tt-project/t1249/TABLE-SPLIT.copy.txt:88`);
3 small + 1 refine took 7.10 s against 9.97 s (coordinator's decision of 08:22 PST 12-05).

## TT Console LightX2V row

No like-for-like clip (10 s text alone, same prompt) exists under `/home/smarton/chat-run/cb/b1` or `b4`.
Nearest: `/home/smarton/chat-run/cb/b4/ttc-s44.mp4`, `ttc-s42.mp4`, `ttc-s43.mp4`: Console model
`tenstorrent/minimax-h3-fl2va-lightx2v`, 10 s, 1344x768, the hedgehog prompt WITH a start picture, Console's own
encode, rendered 22:06 PST 12-06. NOT like for like (start picture, other model, other encode). Rows by this task's
measure, as delivered (`ref-console.jsonl`):

| seed | still flicker | join step (frame, x) | pulse | luma vs frame 0 at 8/24/120 | detail at 8/24/120 |
|---|---|---|---|---|---|
| 44 | 0.09 | 119, 8.8 | 9.4 | 1.2 / -0.2 / -2.4 | 79.0 / 78.9 / 74.9 |
| 42 | 0.083 | 34, 6.3 | 7.0 | 1.4 / 0.1 / -0.7 | 71.6 / 83.3 / 77.3 |
| 43 | 0.103 | 187, 8.8 | 10.2 | 1.2 / -0.2 / -1.1 | 71.1 / 78.3 / 76.4 |
