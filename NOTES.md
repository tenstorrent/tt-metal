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
  - chain j3, label lx, text ex4 10 s seed 42: a, b, h, optional j. The text-cell check; rule in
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
