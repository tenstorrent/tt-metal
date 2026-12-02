# Task 1131 notes (LightX2V static-background bisect)

Rule file (never rewrite): /home/smarton/fasth3/private/lightx2v-static/RULE.txt
Step 1 (done): /home/smarton/fasth3/private/lightx2v-static/step1/ ; static text/leaves: main 0.14/0.13,
ltx-rt (dense by request, LoFi on) 0.45/0.49. Notified.

Step 2 (running): scripts in <root>/tt-project/t1131 (tp-commit b4bf5461306a), data /home/smarton/fasth3/data/t1131
(ledger entry 6934). Chains launched 23:34 PST 12-01 from run 4109:
- j1: label lx on served commit 9cf21b09f31b, arms a (as served), b (H3_SOL_ATTN=0), jh (dense + HiFi2 ring),
  j (dense, LoFi on), h (served schedule + HiFi2 ring), optional c. State t1131/j1.state, end marker t1131/j1.done.
- j2: label lx.d arm d (every addition off). State t1131/j2.state, end marker t1131/j2.done.
Records: /home/smarton/fasth3/data/t1131/out/<label>/<clip>.json ; exports and sheets:
/home/smarton/fasth3/private/lightx2v-static/clips/ (post1131.py runs after each job).
Look: fasth3-cpu python_env/bin/python3 tt-project/t1131/look1131.py <outdir> <tag> <main clip> <arm clips...>
Main's clip: /home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt/clips/main-lx-ex4-s44.mp4

Suspect (code reading): LoFi ring matmuls, policy.py:137 through pipeline_minimax_h3.py:3927 / 4353; applies
whenever Sol is requested, also on steps that run dense. If b is at main's level every load-time addition is
ruled out; jh vs j isolates LoFi; h vs a tells whether sparse steps add.

Next: read records (pattern_ran, ring_matmul_lofi, noise_sha256, warnings), look at each arm beside main,
ttp notify per job what is ruled out; then fix (policy table) + test in test_sol_schedule_minimax_h3.py,
checks, device run of arm a on the fix head (prep1131.sh <sha>; T1131_SHA=<sha> chain), land, notes.

## State at 23:48 PST 12-01 (run 4109)

- Update of 23:37 PST 12-01 acted on. Step 1b done: the seed 44 ltx-rt clip ran full attention by `H3_SOL_DENSE_JOB=1`
  (pattern dddd) with the LoFi ring matmuls on, H3_SOL_ATTN unset: `/home/smarton/fasth3/data/t1109/out/lx/lx-f4-d-s44.json`
  lines 20-23 and 68. README of `fine-noise/main-vs-ltx-rt/clips` got a dated correction block (nothing deleted). Notified (queued).
- ltx-rt moved to 81d383b479ef (task 1129's HyperFlow landing); this branch is rebased on it. The fix goes on top of it.
- Broker jobs (blx04), all on the served commit 9cf21b09f31b, one start noise a job:
  - job 107 = chain j1, label lx, start frame ex4 s44: a (default), b (H3_SOL_ATTN=0), jh (dense job + hifi2), j (dense job, LoFi),
    h (default Sol steps + hifi2), optional c. Update's arms (i) = a, (ii) = b.
  - job 108 = chain j2, label lx.d: d (everything of ours off at load). Update's arm (iv).
  - job 110 = chain j3, label lx, text ex4 10 s seed 42: a, b, h, optional j. The text-cell check; rule in
    `/home/smarton/fasth3/private/lightx2v-static/RULE-text.txt` (written before any text clip was opened). Task 1122's j4/j5
    render the same cell's a/b/c and main's e at seed 42 (served-vs-dense/clips): a further row if they exist.
  - Update's arm (iii) (H3_SOL_ATTN=0 plus main's matmul fidelity) is a load-time variant, so a job of its own: queue it only
    if b is not at main's level while d is (else (ii) and (iv) cover it). It needs a variant in run1131.sh (AGMM accurate,
    QKV/FF-up/SDPA hifi4; T1131_LOAD_KEYS names MINIMAX_H3_SDPA_MM_FIDELITY) run with arm b.
- When the chains end (`tt-project/t1131/j{1,2,3}.done`): records in `/home/smarton/fasth3/data/t1131/out/lx*/<name>.json`
  (pattern_ran, ring_matmul_lofi, noise_sha256, render_s, step_s), exports in `/home/smarton/fasth3/private/lightx2v-static/clips/`.
  Look: `fasth3-cpu python_env/bin/python3 tt-project/t1131/look1131.py <out> <tag> <main clip> <arm clips...>`; for the text cell
  first `pick1131.py <arm b clip>` and pass its T1131_WIN / T1131_REG lines as environment. `ttp notify` after each job what is ruled out.
- Fix (after the device proof): LightX2V frame jobs out of the LoFi default (policy.py RING_MATMUL_LOFI_IMAGE) and, if arm h is
  not at main's level, out of the Sol one-dense-step default (SOL_ONE_DENSE_STEP_IMAGE / SOL_DEFAULT_ON); text per RULE-text.txt.
  If text LoFi stays while image LoFi goes, the warm-up's `ring_lofi_image_requests` (pipeline_minimax_h3.py:3937) must warm the
  text length instead. HyperFlow's entries untouched. Then prep1131.sh <fix sha>, one default-path job (arm a) on that head,
  ttp checks --target origin/ltx-rt, ponytail lane, land from a -land branch with ttp push --detach.
- tt-project/t1131 scripts are committed in the root (364c23f6a539); the chains' state and log files get committed when they end.
- Obligations o408 and o413: progress recorded about 23:35 PST and 23:50 PST 12-01; receipt once the fix is landed and checked.

## Hand-off at 23:52 PST 12-01 (run 4109): waiting on job 107 (chain j1)

- Queue at 23:50 PST: 100 running (another project's, up to 25 min), then 103, 105, 106 (task 1122), 107, 108, 109 (task 1129), 110.
- Wake when chain j1 ends: `ttp detach --check tt-project/state/runs/4109/chain1131-j1.rc` (j2, j3 the same with their names).
- On wake: read `/home/smarton/fasth3/data/t1131/out/lx/*.json` (pattern_ran, ring_matmul_lofi, noise_sha256, warnings, render_s),
  look1131.py on the exports beside main-lx-ex4-s44.mp4, notify what job 107 rules out, then the same for 108 and 110 as they
  end (text cell: pick1131.py on arm b first). Then the fix.
- Fix sketch from the code (not final until the arms are read): LoFi on image jobs is `RING_MATMUL_LOFI_IMAGE`
  (policy.py:132), read by `_ring_matmul_lofi` (pipeline_minimax_h3.py:3927), which says yes whenever a Sol schedule is
  requested, also on a job that runs every step dense. One dense step on image jobs is `SOL_ONE_DENSE_STEP_IMAGE`
  (policy.py:124) through `one_dense_step_frames` in `_is_sol_dense_step` (pipeline_minimax_h3.py:3849). A per-job dense
  default exists only per weights (`SOL_DEFAULT_ON_T2VA`, an entry of 0), not per preset. If image LoFi goes and text LoFi
  stays, `ring_lofi_image_requests` (3937, called by warmup at 3200) no longer warms the text job's LoFi programs.
- Scratch dir removed at this hand-off; make a new one (`mktemp -d`, path in `.scratchdir`) when needed.

## State at 01:20 PST 12-02 (run 4116): bisect answered, two commits ready, waiting on blx04 job 123 (chain j4)

Read this section first; the ones above are history.

- Bisect, start-frame cell (ex4 start frame, 10 s, seed 44, served commit 9cf21b09f31b; still windows sign text / leaves,
  mean frame-to-frame change): main 0.14/0.13; d (all off) 0.16/0.15; c 0.16/0.13; b (H3_SOL_ATTN=0) 0.16/0.13; jh 0.16/0.13;
  h (Sol steps dsss, HiFi2) 0.26/0.30; j (dense, LoFi) 0.45/0.49; a (tree defaults: dsss + LoFi) 0.65/0.70.
  LoFi ring matmuls alone about 3x (policy.py:137 RING_MATMUL_LOFI_IMAGE, read at pipeline_minimax_h3.py:3723-3731, applied
  4025-4026 on the served commit), Sol sparse steps alone about 2x, both about 5x. Sheets: `/home/smarton/fasth3/private/lightx2v-static/bisect-s44/`.
- Text cell (ex4 text, 10 s, seed 42; windows still1 (512,512,192) / still2 (512,224,192)): main (task 1122 arm e, job 105)
  0.23/0.14; b 0.22/0.13; h (ddss, HiFi2) 0.34/0.52; j (dddd, LoFi) 0.64/0.54; a (ddss + LoFi) 0.77/0.82.
  Sheets: `.../lightx2v-static/text-s42/` (anchor b) and `.../text-s42-main/` (anchor main, made 01:18 PST). Both harm text jobs too.
  HyperFlow is in no LoFi table: it never ran LoFi by default.
- Notifies queued in run 4116 (sent when the run ends): low (table check seeds 42/43, H3_SOL_ATTN=0 also turns LoFi off),
  normal (the bisect answer), low (the text cell).
- Commit 1 (the fix): branch `ttp/t1131-lightx2v-on-ltx-rt-against-main-hedgehog-land` = origin/ltx-rt 81d383b479ef + e1d48ddcc360
  (policy.py + test_sol_schedule_minimax_h3.py, 78 added lines): LightX2V runs every step dense at HiFi2 unless a request sets
  H3_SOL_ATTN=1. On the base its test file gives `30 failed, 20 passed`; `ttp checks --target origin/ltx-rt` passed on
  e1d48ddcc360 (copy: tt-project/state/runs/4116/checks-e1d48ddcc360.json).
- Commit 2 (update of 00:25 PST, task 1132 proposal 9411): branch `...-hedgehog-shift` = origin/ltx-rt 81d383b479ef + 1ddab4082a26
  (weights_minimax_h3.py ADAPTER_VIDEO_SHIFTS, pipeline_minimax_h3_turbo.py, test_minimax_h3_adapter_settings.py, 68 added
  lines): a LightX2V fl2v 4-step 768p file or the 8-step v1.1 without a video shift runs at 6, every other file at the
  checkpoint's 12. On the base `5 failed, 12 passed`; checks passed on 1ddab4082a26. Lands alone, after commit 1 (rebase onto
  the new tip, rerun the test ids and checks if the head changes). Serving and our drivers already pass 6.
- Default-path device run on the landing head: chain j4 (detached in run 4116), blx04 job 123, label lx.fix, plan
  `ex4s-10-f4-a-s44,ex4-10-f4-a-s42` on e1d48ddcc360 with no switch. At 01:15 PST place 5 in line (113 running, 114, 120-122).
  Wait: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/4116/chain1131-j4.rc`.
- On wake: `bash tt-project/t1131/after-j4.sh` (prints the records, runs both looks beside main into
  `.../lightx2v-static/fix-s44/` and `fix-s42/`). The records under `/home/smarton/fasth3/data/t1131/out/lx.fix/` must show
  pattern dddd, ring_matmul_lofi false, arm_env {} and load_env {}, commit e1d48ddcc360; expected windows as arm b
  (0.16/0.13 and 0.22/0.13). post1131.py exports the fix's clips as `lx-ex4s-10-f4-fix-s44.mp4` and `lx-ex4-10-f4-fix-s42.mp4`
  (the served arm a has the same token; root commit 37543541bc21). Open the f44/f42 map and diff sheets before the verdict.
- Then: on the -land branch `ttp push --detach`; `ttp note "landed: <sha> ..."`; `ttp note --to sulphur` (commit link, what
  changes, device seconds before/after from the records, ends with the AI tag); `ttp notify` (normal) with sha and time;
  receipts for o408 and o413. Then commit 2 the same way. Then commit j4's state and log files with tp-commit.
- Device seconds from the records so far (no timing runs): start frame b 13.38 s, h 12.69, j 9.95, jh 11.49, c 11.47 (a and d
  were first clips of their jobs: 70.3 and 52.9 with set-up). Text: b 11.16 (steps 2.47/2.24/2.25/2.24), h 9.92, j 9.62
  (steps 1.99/1.90/1.90/1.89), a first clip. A dense HiFi2 forward about 2.24 s, dense LoFi 1.90 s, sparse 1.35-1.87 s.
- Update of 01:15 PST (order o421, message id 2375): its sharpness and darkening parts belong to tasks 1124, 1135 and a new
  task, not this one. For this task it brought main's text clip (`/home/smarton/fasth3/private/served-vs-dense/clips/lx-ex4-10-f4-e-s42.mp4`),
  now the text cell's anchor, and the chat agent's live reading on f202 (0.16/0.13, main 0.14/0.13), which matches arm b.
- Follow-ups for the hand-off: remove or re-list the per-job LoFi and one-dense-step tables' LightX2V entries now unused by
  default; streaming_pipeline.py:69-70 expects shift 6 for "h3-r2v-turbo4" while the vendor documents no ref2v v1.0 768p shift.

## State at 02:05 PST 12-02 (run 4116, later)
- Ponytail lane (opus subagents; verdicts in `tt-project/state/runs/4116/ponytail/verdicts.md`): the fix e1d48ddcc360 got
  `block` (the three tables it empties, `SOL_ONE_DENSE_STEP_IMAGE` and `RING_MATMUL_LOFI_IMAGE/_TEXT`, stayed with all their
  plumbing; "land it as the very next commit"), the shift 1ddab4082a26 got `block` (the ref2v 4-step v1.0 768p file left at 12).
- Shift amended: branch `...-hedgehog-shift` = 81d383b479ef + f9ccc0d054c6 (65 added lines; the ref2v file is listed at 6).
  On the base `5 failed, 11 passed`; on the head `23 passed`; `ttp checks --target origin/ltx-rt` passed on f9ccc0d054c6
  (runs/4116/checks-f9ccc0d054c6.json).
- Cleanup commit: branch `...-hedgehog-clean` = e1d48ddcc360 + c40ae99126ee (45 added, 347 deleted, 10 files): the three empty
  tables and what they fed are gone (`set_ring_matmul_lofi`, the trace-key flag, `warm_lofi`, the LoFi warm-up requests, the
  one-dense-step rule for image jobs, their tests). No job changes. Tests: test_sol_schedule, test_trace_release,
  test_lowres_steps, test_h3_audio_ccl_preparation, test_minimax_h3_shape_cache pass; `ttp checks` passed on c40ae99126ee
  (runs/4116/checks-c40ae99126ee.json); ponytail lane: pass, no findings. e1d48ddcc360 stays unchanged as the fix.
- Cleanup device run: chain j5 (detached as chain1131-j5b), label lx.clean, the same two clips on c40ae99126ee with no switch
  (tree copy `/home/smarton/fasth3/data/t1131/tree-c40ae99126ee`). `after-j5.sh` (detached as after-j5b) prints its records
  beside lx.fix's, says whether latents, picture and sound are the same bytes, and runs the looks into
  `.../lightx2v-static/clean-s44/` and `clean-s42/`. The driver now also records `sdpa_matmul_fidelity_built` (root commit
  eab8e80a209d); on the cleanup head `ring_matmul_lofi` is derived from it, since `_ring_matmul_lofi` is gone.
- Landing order: e1d48ddcc360 (after job 123's records and sheets), then c40ae99126ee (after j5), then f9ccc0d054c6 alone,
  each rebased onto the tip if it moved, each with a `landed:` note.
- Update of 01:42 PST (order o423, message id 2377): the variants come off the park for three things that belong to other
  tasks; nothing changes here. For the variant task: on LightX2V the LoFi ring matmuls about triple the still-background
  change and the Sol sparse steps about double it; the pruned 10Eros checkpoints run LoFi (transformer_block_minimax_h3.py)
  and Sol steps by default. Measured on LightX2V only.
- Drift check of 01:44 PST (3 files outside the spec's paths): they are the cleanup's, on the -clean branch only.

## State at 02:16 PST 12-02 (run 4116): fix and shift landed, the cleanup waits on blx04 job 129
- Job 123 (chain j4, label lx.fix, head e1d48ddcc360, no switch set) ended 0 at 02:00 PST. Both records: pattern dddd,
  ring_matmul_lofi false, sdpa_matmul_fidelity_built None (the op's HiFi2), arm_env {} and load_env {}. Latent, picture CRC
  and sound digests equal arm b's (H3_SOL_ATTN=0 on 9cf21b09f31b): start frame 13053da1dcfa77e4 / d1991b69 /
  4b8c90379d75f05d, text 891cc4480e08a947 / 1c2ba1d6 / 5d5447d4d4ba408a. Still windows: start frame 0.16/0.13 (main
  0.14/0.13, before 0.65/0.70), text 0.22/0.13 (main 0.23/0.14, before 0.77/0.82). Sheets `.../lightx2v-static/fix-s44/`
  and `fix-s42/`, pairs `.../pairs/lx-ex4s-10-f4-s44-fix-vs-a.mp4` and `lx-ex4-10-f4-s42-fix-vs-a.mp4`. An AI read the
  stills and difference sheets; nobody watched motion.
- Device seconds from the job records (no timing run): a full HiFi2 forward 2.24-2.28 s against 1.35-1.87 s sparse LoFi,
  so the denoise of a 10 s clip is about 9.1-9.2 s against about 6.1 s (start frame) and 6.9 s (text) before.
- LANDED 02:04 PST: e1d48ddcc360 (the fix), push marker `tt-project/state/pushes/t1131-20261202-100231-475473.json`.
  `landed:` note, sulphur note bc3e16428d0844b8, a normal notify (queued) and milestone receipts on o408 and o413 are done.
  The first push was refused because checks.json named the cleanup's head; rerunning `ttp checks --target origin/ltx-rt`
  on the fix's branch rewrote it.
- Shift: a fresh ponytail review of the amended commit passed (02:08 PST, two notes: the subject and one docstring line,
  both fixed). Rebased onto the fix as b6a097564b9a; its test file `16 passed`, on the base sources `5 failed, 11 passed`;
  `ttp checks --target origin/ltx-rt` passed (runs/4116/checks-b6a097564b9a.json).
  LANDED 02:13 PST: b6a097564b9a, push marker `tt-project/state/pushes/t1131-20261202-101145-926767.json`. `landed:` note
  and sulphur note 56f60c326a6490a8 are done. No device job.
- Updates of 02:02 PST (order o425, message id 2382; Sulphur 3 from Hugging Face, the accuracy method, "say ErosMax, not
  Turbo"): nothing changes here; this task touches no ErosMax, Mystic or Sulphur 3 row or clip.
- STILL OPEN: the cleanup c40ae99126ee (branch `...-hedgehog-clean`, on e1d48ddcc360). Its device run is blx04 job 129
  (chain j5, detached as chain1131-j5b of run 4116; state `tt-project/t1131/j5.state`), queued 3rd at 02:14 PST behind 126
  (quad), 127 (task 1124) and 128 (task 1122). `after-j5b` then writes `tt-project/state/runs/4116/after-j5b.log` and `.rc`.
  NEXT: read that log (RECORD lines must show pattern dddd, LoFi false, commit c40ae99126ee; SAME lines against lx.fix for
  latent, picture and sound) and the sheets in `.../lightx2v-static/clean-s44/` and `clean-s42/`. If the job failed, quote
  its last 20 log lines and first error line. If the same bytes: `git rebase origin/ltx-rt` on the -clean branch (the shift
  touched pipeline_minimax_h3_turbo.py and weights_minimax_h3.py; the cleanup touches neither weights file, check the
  turbo file for a conflict), rerun its tests and `ttp checks --target origin/ltx-rt`, `ttp push --detach`, a `landed:`
  note, a line to sulphur that it changes no output, final receipts on o408 and o413. The variants' path on the cleanup
  head is not device-tested by this task (the park of message id 2334); attention_minimax_h3.py is byte-identical to its
  contents before the LoFi plumbing.
- 02:19 PST: the cleanup is rebased onto the shift as 8b988449e157 on branch `...-hedgehog-clean-land` (c40ae99126ee stays
  on `...-hedgehog-clean`, the head job 129 renders). The rebase was clean: the shift touches three files the cleanup does
  not, and the driver passes its video shift, so job 129's render stands for 8b988449e157. Its six test files
  `388 passed, 15 subtests passed`; `ttp checks --target origin/ltx-rt` passed on 8b988449e157
  (runs/4116/checks-8b988449e157.json). 45 added lines against ltx-rt.
- The wake's one command (from a worker run, it needs `$TTP_RUN_DIR`): `bash tt-project/t1131/land-clean.sh` (root commit
  04cfe556fd2b). It checks that lx.clean's two records are the cleanup head at its defaults, dense at HiFi2 and the same
  bytes as lx.fix's, rebases if ltx-rt moved outside the cleanup's files, runs `ttp checks` and starts `ttp push --detach`.
  Exit 4 means the records do not match: judge, do not push. Then: `landed:` note, a line to sulphur, final receipts.
- Obligations o408 and o413: both span more than this task (HyperFlow, the CPU comparison, the variants), so this task
  filed milestone receipts (`lightx2v-defaults-landed`, 02:09 PST) and progress (02:01 and 02:20 PST), not a closing
  receipt. After the cleanup lands: one more milestone receipt each, scoped to this task's part.
- Update of 02:22 PST (order o426, message id 2385; the finetunes at full steps as the quality baseline): other tasks'
  work, nothing changes here. Acked with a pointer for its part (a): on the tip only `10eros-max` is left in
  `SOL_DEFAULT_ON` (policy.py:111), with per-weights entries at :143, :149 and :189; the LoFi and one-dense-step tables are empty.

## State at 03:10 PST 12-02 (run 4139): the cleanup landed, the task is done
- blx04 job 129 (chain j5, label lx.clean, head c40ae99126ee, no switch set) ended 0 at 02:58 PST
  (`tt-project/state/runs/4116/after-j5b.log`). Both records: pattern dddd, ring_matmul_lofi false,
  sdpa_matmul_fidelity_built None (the op's HiFi2), arm_env {} and load_env {}; latent, picture CRC and sound digests
  `SAME` as lx.fix (job 123, e1d48ddcc360): start frame 13053da1dcfa77e4 / d1991b69 / 4b8c90379d75f05d, text
  891cc4480e08a947 / 1c2ba1d6 / 5d5447d4d4ba408a. Still windows: start frame 0.16/0.13 (main 0.14/0.13), text 0.22/0.13
  (main 0.23/0.14). Sheets `.../lightx2v-static/clean-s44/` and `clean-s42/`, pairs
  `.../pairs/lx-ex4s-10-f4-s44-clean-vs-a.mp4` and `lx-ex4-10-f4-s42-clean-vs-a.mp4`. An AI read the stills and
  difference sheets; nobody watched motion.
- LANDED 03:04 PST: 8b988449e157 (the cleanup; 45 added, 347 deleted, 10 files) by `bash tt-project/t1131/land-clean.sh`
  (exit 0), push marker `tt-project/state/pushes/t1131-20261202-110255-4077217.json`. ltx-rt tip order:
  8b988449e157 <- b6a097564b9a <- e1d48ddcc360 <- 81d383b479ef. `landed:` note posted.
- Nothing in serving (`/home/smarton/chat-int/ltx_server/*.py`) and nothing on ltx-rt outside tt-project/ uses a removed
  name. Sulphur note 0eeca0dc5bdbaf13: no output changes; `H3_SOL_ATTN`, `H3_SOL_DENSE_STEPS`, `H3_SOL_DENSE_STEPS_JOB=1`
  and `MINIMAX_H3_SDPA_MM_FIDELITY` still work.
- Update of 03:05 PST (turn 4137.5): hand off for review at once, no further device job. The two follow-ups of task 1138
  filed onto this task are not this task's: the step cache default of the 50-step ErosMax files at 6 s is task 1143's,
  merging a step adapter onto a single transformer file is task 1140's. Neither is on any branch of this task; this task
  rendered, read and measured no Sulphur 3, ErosMax or Mystic clip.
- Milestone receipts `lightx2v-cleanup-landed` on o413 and o408 recorded at 03:08 PST (options go before the
  subcommand: `ttp obligation --milestone M receipt <id> "<evidence>"`).
- Scratch removed (`/tmp/t1131-*.txt`). Ledger entries 6931 (result folder) and 6934 (data folder) on blx04 stand. No
  detached job of this task runs (every `.rc` in runs/4116 is 0; the push marker says `pushed`).

## State at 03:55 PST 12-02 (run 4146): the review's fix landed, the task is done

- Review round 1 (run 4144) found one blocking problem: b6a097564b9a listed LightX2V's ref2v 4-step v1.0 768p file at
  video shift 6. Its vendor's 6 is for the fl2v files only and serving runs the file at 12/3
  (`/home/smarton/sulphur/ltx-server/ltx_server/h3.py:58-62`). Served clips were never affected: serving passes its shift.
- Fix d9c1e2311e22, LANDED on ltx-rt at 03:52 PST (push marker
  `tt-project/state/pushes/t1131-20261202-114756-2991564.json`), from branch
  `ttp/t1131-lightx2v-on-ltx-rt-against-main-hedgehog-ref12` (rebased onto ltx-rt 0a817e50a13a, the weekly main merge):
  the ref2v row is out of `ADAPTER_VIDEO_SHIFTS`, so the file runs at the checkpoint's 12; the streaming bridge
  (`streaming_pipeline.py`, no caller outside its tests, none in sulphur's or chat-int's `ltx_server`) expects 12/3 on
  every route; `test_minimax_h3_adapter_settings.py` and `test_streaming_pipeline_contract.py` expect 12; the comment
  above `SOL_DEFAULT_ON` names the Sol-Attn measurement (0.26/0.30 against main's 0.14/0.13) instead of the removed LoFi.
- Evidence: the two changed test ids give `2 failed, 5 passed` on the base sources (runs/4146/out/clip-2.log) and pass
  with the fix; on the rebased head `301 passed, 32 subtests passed` over the adapter-settings, streaming and Sol-schedule
  files (clip-5.log); `ttp checks --target origin/ltx-rt` passed on d9c1e2311e22 (4 checks; the rerun of the changed test
  was skipped because no push check collects it); the ponytail lane (opus, fresh context) passed with no finding.
- The commit was made with `SKIP=check-models-do-not-import-tests`: that pre-commit hook fails on ltx-rt's own tree at
  `models/tt_dit/tools/diffvae_bench.py:756` (an LTX tool, stopped work, not touched here).
- Done after the landing: `landed:` note, sulphur note 99cd343bed71f399 correcting 56f60c326a6490a8. No device job.
- Left as a follow-up in result.json: add `test_sol_schedule_minimax_h3.py` and `test_minimax_h3_adapter_settings.py` to
  `tt-project/harness/checks/h3-host-tests.sh` (the review's non-blocking finding).
