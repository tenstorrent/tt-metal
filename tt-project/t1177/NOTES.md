# Task 1177: state (written 18:12 PST 2026-12-02, run 4334). The task is finished.

Nothing is left to do. Do not redo what is listed below.

## Done

- Step 0: `INVENTORY.md` (every full-steps row and the HyperFlow 8 row had a valid clip, so steps 1 and 2 rendered
  nothing), `RULE.md` (written 15:59 PST before any clip was opened; never rewrite it), the normal notify with the
  s3-hf8 row (queued by run 4293).
- Steps 2 and 4: `READING.md` (hedgehog and alley at 50 steps three ways, Sulphur 3 + HyperFlow 8, look D with its
  verdict, background stability, VBench, the proposal on the four, the three answers, not checked). Temporal crops
  `tcrop1177.py`, whole-frame sheets `sheet1177.py`, the page wrapper `page1177.py` with `seen1177.json`.
  Page `/home/smarton/fasth3/private/sulphur3/pages/index.html`, `TABLE.txt`, folder `t1177/`.
- Step 3, the tt-metal main leg of Sulphur 3 + LightX2V at 1344x768 (cell s3-lx-1344-main):
  `/home/smarton/fasth3/private/sulphur3/clips/s3lx-ex4s-10-f4-e-s44.mp4`, blx04 job 305 (17:58 to 18:02 PST 12-02),
  from the weight leaf job 295 wrote (16:50 to 17:00 PST; exit 7 by its own time guard, the planned outcome of a
  leaf-building job). Record `/home/smarton/fasth3/data/t1177/out/s3lx.e/s3lx-ex4s-10-f4-e-s44.json`.
  Verdict of look D: the model's behaviour at that size, not ours (main +10.4 grey levels at frame 8, ours +10.8 and
  +9.2; same cross-fade at frames 108-116).
- Step 5: `SIZING.md` (about 4 h and 136 GB; fits under 6 h with one model call a step). Not run.
- Jobs used: 2 of 10 (295 and 305), about 13 box-minutes of 90.
- This task's own weight leaf (67 G, `/home/smarton/fasth3/data/t1177/dit_cache-main-s3lx/minimax-h3/transformer_...`)
  was removed at 18:09 PST after the clip was exported and read. The four links beside it and their targets are untouched.
- Fixed in run 4334: the new clip's row in `clips/index.jsonl` carried `load_switches` as a JSON string, which broke
  the page script (`tt-project/t1140/switch1140.py` reads a dict). Only this task's row was rewritten;
  `drive_main1177.py` now stores the dict.
- VBench lines: `/usr/bin/grep -h '^VB ' /home/smarton/fasth3/data/t1177/vb/*.log` (11 clips).

## Open, for other tasks (the hand-off's follow-ups)

- An authors'-code (ComfyUI) reference of Sulphur 3 at 50 steps, 22 frames at 448x256, as sized. For the brightening
  a reference must be at 1344x768 (at 448x256 nothing brightens, task 1140): size that on paper first.
- A tt-metal main leg of Sulphur 3 + HyperFlow 8: whose the banner change is.
- Which of the seven moves the hedgehog cut: the one-at-a-time result of the four-switches order (message id 2483).

## The steps the wake followed (kept for the record)

Python is `/home/smarton/fasth3/tt-metal/python_env/bin/python -I`, run through
`/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu` from `/home/smarton/fasth3/data/t1177/tmp`
(one at a time). `grep` is `/usr/bin/grep`.

1. `cat tt-project/t1177/s3lxe.done tt-project/t1177/s3lxe.results; tail tt-project/t1177/s3lxe.post.log`. If job 305
   ended otherwise than with the clip: quote the last 20 lines of `/home/smarton/fasth3/data/t1177/out/s3lx.e/batch/run.log`
   and its first error line. Exit 7 again (out of time) with the leaf there: one more job may be submitted by starting
   the chain again (`ttp detach chain1177b --idle-ok "waits on the blx04 broker" -- bash tt-project/t1177/chain1177.sh`
   after reading its job cap); the plan allows 10 jobs. A device fault (99) or unhealthy box (11): hand off `waiting`
   on `tt-project/harness/bin/fasth3-box-health blx04`.
2. The clip's record `/home/smarton/fasth3/data/t1177/out/s3lx.e/s3lx-ex4s-10-f4-e-s44.json`: `noise_same_as_jobs_192_193`
   true (else look D is void by RULE.md), 4 forwards, `load_switches`. Its row in
   `/home/smarton/fasth3/private/sulphur3/clips/index.jsonl` (fields `mode`, `job`, `label`, `name`, `load_switches`).
3. Crops and sheets:
   `tcrop1177.py ex4-lx > /home/smarton/fasth3/data/t1177/tcrop1177-lx.txt 2>&1`
   `sheet1177.py ex4-lx ex4-lx-start ex4-lx-change`
   `tt-project/t1140/legs1140.py <main clip> /home/smarton/fasth3/private/sulphur3/clips/s3lx-ex4s-10-f4-d-s44.mp4`
   Open `tcrop/read/sheet-ex4-lx-start.jpg` and `sheet-ex4-lx.jpg`.
4. `page1177.py > /home/smarton/fasth3/data/t1177/page1177.txt 2>&1` gives the clip's mean-luma curve and luma fits
   (numbers.json, TABLE.txt).
5. Judge look D by RULE.md. Ours: +10.8 (job 192) and +9.2 (job 193) at frame 8. Main's rise at frame 8 at least 6
   and within 3 of +9.2, same shape: "the model's behaviour at that size". Under 3: "ours": name the tree's defaults
   that were on in job 193 (the seven were off there, so what is left: the Sulphur 3 loader path, the tree's sampler
   and LightX2V fold, the start-frame encode, the VAE decode and export) and propose the bisect; do not start it.
   Between: "partly ours" with both curves. For scale: base H3 + LightX2V in our tree -0.3 at frame 8; base H3 +
   LightX2V on main `/home/smarton/fasth3/data/t1151/out/mlx/main-lx-ex4s-10-f4-a-s44.mp4` (task 1151, job 245).
6. First pass for the new clip: `tt-project/harness/bin/fasth3-score <main clip> t1177-s3lx-ex4s-10-f4-e-s44
   subject_consistency,background_consistency,imaging_quality` (about 4 min, detached); one background-stability pair
   in a new pairs file (`ex4-lx-B-seven-off-vs-main <main clip> <job 193 clip>`), launched as in
   `/home/smarton/fasth3/data/t1177/bg/` (`tt-project/t990/bgstab.py --pairs F --out ROWS --viz /home/smarton/fasth3/private/sulphur3/t1177/bg`).
7. `READING.md`: replace the paragraph "The tt-metal main leg ... VERDICT OF LOOK D: OPEN ..." with the verdict, the
   line "VBench (...): being scored ..." with the table of all `VB` lines, and answer 3. `seen1177.json`: add
   `ex4-low` (look D) and `s3lx-ex4s-10-f4-e-s44`. Re-run `page1177.py`, check the page and TABLE.
8. `ttp progress report result --key score1177 "<what>"`.
9. Remove this task's own leaf after the rows are read (ls first; only this real folder, never the four links' targets):
   `/home/smarton/fasth3/data/t1177/dit_cache-main-s3lx/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0`
10. Commit (`tp-commit`, trailer `Co-Authored-By: Claude <noreply@anthropic.com>`), receipts
    (`ttp obligation receipt o426 --milestone one-finetune-full "<the six 50-step clip paths, READING.md, the page>"`;
    o425 and o426 only for what this task's evidence covers; the ErosMax and Mystic milestones are other tasks'),
    then result.json `done` with `message` (the chat reply: inventory table, each clip's path with job and
    `load_switches=`, numbers with the crops' reading, the three answers with what was not checked, the sizing, the
    HyperFlow line, the proposal on the four), `cells`, `no_push`, follow-ups (a main leg or authors'-code reference
    for the HyperFlow banner change; the bisect if the brightening is ours; the 22-frame CPU reference as sized; a
    start-frame scene to judge the defaults).
