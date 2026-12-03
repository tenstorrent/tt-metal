# Task 1177: state and the exact next steps (written 17:10 PST 2026-12-02, run 4293)

Read this first. Do not redo what is listed as done.

## Done

- Step 0: `INVENTORY.md` (every row has a valid clip, so steps 1 and 2 rendered nothing), `RULE.md` (written 15:59 PST
  before any clip was opened; never rewrite it), the normal notify with the s3-hf8 row (queued by the run; say so).
- Steps 2 and 4 for the rows that exist: `READING.md` (hedgehog and alley at 50 steps three ways, Sulphur 3 +
  HyperFlow 8, the LightX2V pair of jobs 192 and 193, background stability, the proposal on the four, the three
  answers, not checked). Temporal crops `tcrop1177.py`, whole-frame sheets `sheet1177.py`, the page wrapper
  `page1177.py` with `seen1177.json`. The page and TABLE were rebuilt at 17:03 PST
  (`/home/smarton/fasth3/private/sulphur3/pages/index.html`, `TABLE.txt`, folder `t1177/`).
- Step 5: `SIZING.md` (about 4 h and 136 GB; fits under 6 h with one model call a step).

## Open: the tt-metal main leg of Sulphur 3 + LightX2V at 1344x768 (cell s3-lx-1344-main, look D)

- blx04 job 295 (16:50 to 17:00 PST 12-02, 540.7 s): wrote this task's own weight leaf (63 G) and ended exit 7 with no
  clip, 3 s before the render could start. That is the planned outcome of a leaf-building job, not a fault.
- blx04 job 305 (the chain's second and last job) was submitted at 17:02 PST and stood sixth in the broker's line at
  17:08 PST (behind 297 running, 299, 300, 301, 302, 304). It loads from the leaf and renders (about 3 to 4 min).
- The chain: detached `chain1177`, log `tt-project/state/runs/4293/chain1177.log`, rc `.../4293/chain1177.rc`. After the
  job it exports the clip (`post1177.py --export s3lx.e`) to
  `/home/smarton/fasth3/private/sulphur3/clips/s3lx-ex4s-10-f4-e-s44.mp4`, appends its row to `clips/index.jsonl`,
  sends one low notify and a note, and writes `tt-project/t1177/s3lxe.done` (0 = ok).
- Jobs used: 2 of 10 (295 and 305); box-minutes so far 9.

## Also running: VBench of the 10 existing clips

- Detached `score1177` (log `tt-project/state/runs/4293/score1177.log`, rc `.../score1177.rc`), list
  `/home/smarton/fasth3/data/t1177/vb/list.txt`, about 4 to 6 min a clip, 4 of 10 done at 17:08 PST, ends about 17:40 PST.
- Read: `/usr/bin/grep -h '^VB ' /home/smarton/fasth3/data/t1177/vb/*.log`

## At the wake (the chain's rc exists)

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
