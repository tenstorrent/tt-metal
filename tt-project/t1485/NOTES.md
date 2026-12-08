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
