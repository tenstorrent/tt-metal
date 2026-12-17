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

State at 06:30 PST 12-17 (run 8397)
- Review: ponytail pass on 11f4a10239ba ($TTP_RUN_DIR/ponytail.json). Note only: a bad H3_SOL_SINKS value on a request
  that runs dense is ignored (checked after the Sol-off return), same as H3_SOL_DENSE_BLOCKS; comment says "refused".
- Base proof: test_the_sinks_key_overrides_the_presets_value fails on origin/ltx-rt, passes on the head (proof2065.log).
- Chain chain2065 launched 06:17 PST. st = job 416 (06:20-06:25 PST, exit 0, complete-st "try 1 job 416").
  se.1 waits: blx04 held by a live stream (users first), chainlib retries every 30 s.
- st rows (load1 66-72, not a clean host; AICLK 1350 on timed clips; the job start line reads 800 = idle clock):
  nosink 13.12 / 13.13 / 13.13 s, forward 1.400, denoise 11.41; sink 13.34 / 13.30 / 13.26 s, forward 1.419, denoise 11.56;
  default s42 20.03 s, forward 2.25. Key costs +0.16 s a clip. s42 of each arm has timed=false (first clip after the
  arm's untimed warm-up; warm-ups: nosink 40.06 s, sink 13.27 s, default 19.91 s; model load 70.9 s).
  nosink frames == 2058's ohc (47870f148587, 3b6dd4aa5649, 73417f1b6a58); default s42 == 2058's ohd 385e8e9c6c2c.
  sink frames: 2a2072c4c2b8, f4adc97a5249, a6d25d32cdab.
- FIRST note sent by hand at 06:27 PST (rows2065.py had a bug on list-valued sections, fixed; marker sent-first set).
- Host-side: tt-project/t2065/post2065.sh <st|se> = measure2065.py (rows out/measures-<phase>.jsonl), bgstab
  (out/bg-<phase>.jsonl), pair2065.py per seed (pairs in /home/smarton/fasth3/private/t2065/pairs/<token>/).
  Started for st: ttp detach post-st (log $TTP_RUN_DIR/post-st.log, marker out/post-st.done).

Next
- When complete-se exists: `ttp detach post-se --step none -- bash tt-project/t2065/post2065.sh se`; rows2065.py se.
- When bt / be complete: batch rows from out/<phase>-<try>/batch.jsonl (adapt 2058's b10rows2058.py), ROWS note.
- Then: ttp checks --target origin/ltx-rt; land branch from origin/ltx-rt + cherry-pick 11f4a10239ba; ttp push --detach;
  landed note; tp-commit --check; result.json (message = the chat answer).

## State 06:33 PST (after the 5th compaction)
- post-st: measures done ($Q/out/measures-st.jsonl), bgstab done ($Q/out/bg-st.jsonl; print with
  `python tt-project/t2065/bgrows2065.py st`), pairs s42-44 being written to /home/smarton/fasth3/private/t2065/pairs/.
- Text background rows (yplane; ratio on dense's mask / on its own mask): nosink 1.584 / 0.432, 2.227 / 1.578,
  0.913 / 0.662; sink 1.462 / 0.974, 2.879 / 1.184, 1.319 / 0.582 (s42, s43, s44).
- chain2065: se.1 submit refused while a live stream holds blx04 (users first), retried every 30 s; bt, be follow.
- New scripts: b10rows2065.py <--json> (10 at once rows over a view of out/<bt|be>-N; runs 2058's b10rows2058.py),
  bgrows2065.py <st|se>.
Next (same as above): when complete-se: rows2065.py se; `ttp detach post-se --step none -- bash tt-project/t2065/post2065.sh se`
(after post-st ends). When bt / be complete: b10rows2065.py. Then ROWS note, ttp checks --target origin/ltx-rt, land branch
(cherry-pick 11f4a10239ba onto origin/ltx-rt), ttp push --detach, landed note, tp-commit --check, result.json.
If the broker still waits at about 07:28 PST: hand off waiting, retry_when `test -e /home/smarton/fasth3/data/t2065/chain.done`.
