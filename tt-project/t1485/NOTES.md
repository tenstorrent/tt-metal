# Task 1485: head dip on ErosMax two passes, does the dip follow the LCM step noise

State at 23:10 PST 2026-12-07 (run 5496).

## Done
- Rule first: Addendum 15 appended to /home/smarton/fasth3/private/head-dip/RULE.txt at 22:58 PST 12-07, before any clip
  (RULE-DIP.txt is read-only and never rewritten; Addendum 14 of task 1480 went into RULE.txt the same way).
  sha256 of RULE.txt after the append: 64902a7475140deec7c7a8d470a1cfb32bfe232d02dbbd0100e95792c93ff5c0.
- Scripts here are task 1480's, renamed, with these changes only:
  - drive_t1485.py: tokens `<clip>-n2` / `<clip>-n3`; the driver replaces the class attribute
    `MiniMaxH3Scheduler.lcm_noise_generator` by a wrapper that seeds x + 1 + k (k = 1 for n2, 2 for n3) in both passes
    (small pass: seed + 2 / seed + 3; refine: seed + 1002 / seed + 1003). No served code is changed. The request's first
    draw (conditioning noise, picture and sound start noise) and the refine fresh noise (seed + 1000) are untouched.
    Each record carries `step_noise` (the seed each generator got), `redraw`, and the draw hashes; a mismatch is a warning.
    `plan_check1485()` proves the plan and the wrapper on CPU.
  - plan.txt: nine clips, seeds 44, 43, 42 x (base, n2, n3), label v1tp.
  - post1485.sh / look1485.py: nine cells, rows to /home/smarton/fasth3/private/head-dip/t1485/job/rows1485.json,
    sheet look-head-f0-8.jpg (open it before any number).
  - judge1485.py: Addendum 15's check and lines (tested on 9 synthetic cases).
- Data folder /home/smarton/fasth3/data/t1480 staged again (tree 1159a1ab1349), blx04 change ledger entry 8152
  (undo: rm -rf it; close 8152 when the rows are written).
- Dry start `run1485.sh v1tp check "$PLAN" -` passed.

## Next
1. CPU proofs with a numeric budget: `T1485_COLLECT=1 fasth3-cpu bash run1485.sh v1tp 570 "$PLAN" -` (must collect
   `test_t1485[...4x8]`) and `T1485_COLLECT=2 ...` (nine `plan` lines and `plan check ok`).
2. killscan, device-lint, box checks, then ONE chain job:
   `ttp detach chain1485 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1485/chain1485.sh ...`
3. While it waits: the ComfyUI LCM step-noise source read (file:line) beside ours, into this file.
4. After the job: open the sheet, `python3 -I judge1485.py <rows1485.json>`, the note "ROWS head-dip step-noise".
5. Name the fix or list the recipe rows as choices; result.json with `message`, cells, no_push; obligation o569.

## State at 23:33 PST 12-07 (run 5496, after compaction 6)

Done since 23:10 PST:
- Proofs before the submit: `T1485_COLLECT=1` collected `test_t1485[NOTSET-4x8]` (rc 0); `T1485_COLLECT=2` printed the
  nine plan lines and `plan check ok: 9 clips, 3 seeds x (base, n2, n3)` (rc 0). killscan: none in t1485/*.sh.
- Chain `js` launched with `ttp detach chain1485` (run 5496; log and rc in `tt-project/state/runs/5496/chain1485.{log,rc}`).
  Broker job 001 submitted 23:06:43 PST, started about 23:28:40 PST (600 s, preemptable). End marker: `js.done`.
- Step 3 source read: `comfy-noise-read.md` (commit 8ee431ef2670).
- Workflow check of the reference-image link (my own parse of `H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json`):
  node 151 input 13 `ref_images.ref_image_0` <- node 190 (ImageResizeKJv2) <- node 9 (LoadImage); inside subgraph
  'Starting-image two-pass generation' node 11 `MiniMaxH3ReferenceToVideo` takes it on link 13. Nodes 9, 190, 181 and
  182 are mode 4 (bypassed) as the file ships: with the start picture off no reference is connected (what
  `tt-project/t1342/ref1342.py:5-14` says); with it on (the four un-bypassed) the picture goes in as a reference image
  AND as the frame-0 keyframe of each pass. Task 1342/1466's CPU run of the authors' code (D 0 px) fed text-only
  conditioning plus the keyframe (`ref1342.py:179,209,217`), no reference rows: so 0 px is reached without them.
  Ours (`pipeline_minimax_h3.py:2776-2792, 2853-2869`): keyframe rows, no reference rows; picture in the prompt or not
  by `policy.prompt_keyframes` (the job log's line 'text-only prompt: ...' says which).

Next:
1. When `js.done` exists: open `/home/smarton/fasth3/private/head-dip/t1485/job/look-head-f0-8.jpg` FIRST, then
   `python3 -I -B tt-project/t1485/judge1485.py /home/smarton/fasth3/private/head-dip/t1485/job/rows1485.json`.
2. Post `ROWS head-dip step-noise` (at most 2 parts, each under 1,100 characters), outcome by Addendum 15.
3. Name the fix (step 5), or the list of recipe rows as the choices left (a proposal to the user).
4. `rm -rf /home/smarton/fasth3/data/t1480`, `ttp machines change close 8152`, `tp-commit --check`,
   `ttp obligation receipt o569`, result.json with `message`, `cells`, `no_push`.

## Result (2026-12-07 23:45 PST): the dip follows the LCM step noise

Broker job 001 on blx04 (23:28-23:32 PST 12-07, completed, exit 0; log
`/var/log/tt-device-broker/2026-12-08_070643_001.log`), tree 1159a1ab1349, 9 clips, hedgehog ex4, 10 s, 1344x768,
ErosMax v1t two passes as served. Rows `/home/smarton/fasth3/private/head-dip/t1485/job/rows1485.json`, crops
`look-head-f0-8.jpg` there (opened before the numbers). judge1485.py: check ok, outcome 'follows the step noise'
(seeds 44 and 42; export and lossless agree on every clip).

D in px, frames 1-8 (step-noise generators small pass / refine):

| start noise | unchanged | redraw n2 | redraw n3 |
| --- | --- | --- | --- |
| seed 44 | 15 (45 / 1045) | 0 (46 / 1046) | 0 (47 / 1047) |
| seed 43 | 9 (44 / 1044) | 15 (45 / 1045) | 7 (46 / 1046) |
| seed 42 | 0 (43 / 1043) | 12 (44 / 1044) | 21 (45 / 1045) |

By generator pair over the start noises: 43/1043: 0. 44/1044: 9, 12. 45/1045: 15, 15, 21. 46/1046: 0, 7. 47/1047: 0.
6 of 9 clips read 6 px or more. Seconds per clip from the job log: 29.7 (first, cold), then 13.6-13.9: a redraw
costs nothing. The rows' `job` field is empty (the driver did not fill it); the job is broker job 001.
Not known: other scenes, other seeds, more than two redraws a seed, a redraw of one pass alone.

Beside it on record: task 1480 (1 and 3 % start-noise changes left D at 12-17 and 9-12); task 1280
(RULE-DIP.txt:12, TABLE-DIP.txt:7-18): with the Euler step, which draws no step noise, seed 42 reads 18 and seed 44
reads 0, and one small pass alone shows it. So the dip needs no step noise: it is an early motion the model takes on
about half of the draws at this recipe; under LCM the step-noise draws pick it, under Euler the start noise does.

## Step 5: what the rows and the source read point to

Source read (comfy-noise-read.md): the LCM formula and the rows that take step noise are the same in ours and in
ComfyUI. Only drawn values differ: (1) refine pass seeds (ours seed + 1000 re-noise, seed + 1001 step noise; theirs
the request seed again in both), (2) one packed draw a step (picture then sound) against our two draws, (3) small
start noise drawn at the small shape against our low frequencies of the full-size noise, (4) keyframe latent mean
against our seed-42 sample through fp16. And with the start picture on the workflow also feeds it as a reference
image (node 11); ours and the authors' CPU run of task 1466 (0 px) did not.

So no defect in our noise path is named. The one code change the rows and the read name:
- `MINIMAX_H3_LCM_NOISE=comfy` (off by default): draw as the card's ComfyUI does.
  Where: `models/.../scheduler.py` `lcm_noise_generator`, `lcm_step` (184-203); `pipeline_minimax_h3.py` step-noise
  call sites (2892, 3056, 4218, 4997-5004), refine re-noise and `_refine_seed` (about 4228), small start noise
  (about 4363); optional `conditioning.py:55-66` (keyframe mean). About 50 lines and a test file.
  CPU test: with the switch on, the start noise, the 8 + 3 step draws and the pass-2 re-noise of seeds 42-44 equal
  the tensors of ComfyUI's `prepare_noise` and `default_noise_sampler` bit for bit; with it off the draw hashes in
  rows1485.json stay. Then task 1466's 22-frame CPU twin without its noise swap reads its swapped D (2 px).
  Cost: 0 s a clip. Every seed's clip changes, so the rule's S row (sign-text flicker, fur detail on
  BOX=100,330,320,240 MARGIN=16, pan repeats) is read again on one job. Nothing is held: no pan repeats expected.
  What it does not promise: fewer dips. It changes which seeds dip and makes the authors' CPU run a same-noise twin.
- What would settle whose dip it is: one blx04 job with the switch on (seeds 42-47, 9 clips), then the authors' code
  on a CPU host on one seed that dips there, 10 s (up to 8 h). Theirs dips too: the released model does this under the
  card's recipe and only recipe rows are left. Theirs reads 0: a port difference in the pass glue is left to find.
- Recipe rows on record (rows-ErosMax.txt of tasks 1431 and 1459), D seeds 44 | 42 | 43 and seconds a clip: as served
  15 | 0 | 9 at 14.25; B1 start picture held through the small pass 1 | 0 | 0 at 13.86, repeats on every pan seed;
  B6 `MINIMAX_H3_FIRST_LATENT_HOLD=small` 3 | - | 0 at 16.91; P one pass of 8 full-size forwards 1 | 0 | 0 at 17.29,
  sign shimmer 2.03 against 0.35; A small pass at 5/6 size 7 | 0 | 5 at 18.28.
- Not proposed: one fixed step-noise stream for every request (43/1043 and 47/1047 read 0 on one start noise each;
  the step noise sets the early motion, so every seed of one picture would start alike).

Card beside ours (README lines 20, 25, 36, 61; workflow nodes in comfy-noise-read.md:146-176):
sampler LCM/simple 8-12 steps, workflow 8 + 3 (linear_quadratic, denoise 0.3): ours 8 + 3 LCM, same. Shift 12 / 3:
same. Upscale pass with the learned upscaler: same. First pass 0.4-0.6 MP (README), 0.3 MP at 4:3 in the workflow
file: ours 896x512 = 0.46 MP; arm A (5/6 size) on record, 0.3 MP has no arm. Final 1 MP: ours 1344x768 = 1.03 MP.
Sparsity 10 % VSA (README start 0.2, workflow start 0, dense blocks 0,1): ours the served speed switches; task
1466's switches-on and switches-off arms cover it. Length 15 s in the file: ours 10 s. Reference image with the start
picture on: ours keyframe rows and a text-only prompt; no arm on record. Seed: one for both passes: ours + 1000.

## Left
The note `ROWS head-dip step-noise`, data dir removal and ledger #8152 close, result.json.
