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
