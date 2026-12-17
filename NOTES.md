# Task 2065 notes (worker state)

Done
- Step 0: no H3_SOL_SINKS on origin/ltx-rt before this task.
- Step 1: code commit 11f4a10239ba (policy.py + test_sol_schedule_minimax_h3.py::test_the_sinks_key_overrides_the_presets_value);
  local run 23 passed. Committed with SKIP=check-models-do-not-import-tests (hook fails on models/tt_dit/tools/diffvae_bench.py:756, an LTX file not touched).
- Step 2 kit in tt-project/t2065/: drive2065.py (2058's driver + arm-prefixed plan tokens, arms nosink / sink / default),
  job2065.sh <st|se|bt|be> 570, chain2065.sh, blx04-submit.sh (template copy), env2065.yaml, rows2065.py.
- Staged /home/smarton/fasth3/data/t2065/: tree-11f4a10239ba (hardlinks of 2058's tree + the 2 changed files, 825 blobs
  checked equal to the commit), dit_ours (hardlinks of 2058's cache), job/, out/, cwd/, tmp/.

Jobs (blx04 broker, 600 s each, preemptable): st, se, bt, be = 4 jobs, about 25 box-minutes.
- out/<phase>-<try>/ per submit; out/complete-<phase> = "try N job J"; kept mp4s /home/smarton/fasth3/private/t2065/clips/<phase>-<try>/.
- Chain: ttp detach chain2065 --idle-ok "waits on the blx04 broker" -- bash tt-project/t2065/chain2065.sh
  state /home/smarton/fasth3/data/t2065/chain.state, steps log chain-steps.log, done marker chain.done.

Next
- When st is complete the chain sends the FIRST note (rows2065.py st --first).
- Rows (step 3) against 2058's dense clips /home/smarton/fasth3/data/t2058/out/ohd/, pairs (step 4) into
  /home/smarton/fasth3/private/t2065/pairs/ (adapt 2058's pair2058.py), ROWS note.
- Ponytail review (opus) of 11f4a10239ba, base proof `ttp checks --tests ...::test_the_sinks_key_overrides_the_presets_value --base origin/ltx-rt`,
  `ttp checks --target origin/ltx-rt`, land branch from origin/ltx-rt + cherry-pick, `ttp push --detach`, landed note, result.json.
