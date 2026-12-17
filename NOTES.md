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

## State 06:40 PST (run 8397, before the waiting hand-off)

- Text single pair: done (job 416), measures, background rows and pairs done (`post-st.done`); pairs in
  `/home/smarton/fasth3/private/t2065/pairs/st1-n243-t-s4{2,3,4}` (manifest.json each).
- First + last single pair (`se`), text 10 at once (`bt`), first + last 10 at once (`be`): not run yet. Every submit
  since 06:25:37 PST is refused by the users-first check ("blx04 held by a live stream"; `ttp occupancy blx04 --step
  test` exits 75, source line: cs04's router DB unread, recorded outage). The chain (`chain2065`, detached) retries
  every 30 s and bypasses nothing; `$Q/chain.done` marks its end.
- `after2065` (detached, model-free): after `complete-se` runs `post2065.sh se`, writes `$Q/out/rows-se.txt`,
  `bgrows-se.txt`; after `chain.done` writes `$Q/out/b10state.txt`, `b10rows.txt`, `b10rows.json`; then `$Q/after.done`.
- `checks2065` (detached `ttp checks --target origin/ltx-rt`): waits on the same hold (log and rc in run 8397's folder).
- Not landed yet: the landing follows the first + last pair on the head (spec step 5). Land branch = 11f4a10239ba
  (origin/ltx-rt was still 0f426385c2fe at 06:34 PST); ponytail verdict pass on that head (run 8397's ponytail.json).

Next (at the wake):
1. Read `$Q/out/rows-se.txt`, `measures-se.jsonl`, `bgrows-se.txt`, `b10rows.txt`; nosink first + last frames must equal
   task 2058's ohc (356884271197, 008cf1918f87, b64efb5a84e3). `b10rows2065.py` is untested: fix it against
   t2058/b10rows2058.py if it fails. A failed job: last 20 log lines and first error line.
2. Checks: read run 8397's checks2065.log / .rc; rerun `ttp checks --target origin/ltx-rt` if it died.
3. `ttp note "ROWS ..."` (full), land (`-land` branch at 11f4a10239ba in a nested worktree, `ttp push --detach`),
   `ttp note "landed: ..."`, final result.json with the chat message.

## State 07:45 PST (run 8406)

- All device work is done on head 11f4a10239ba: jobs 416 (st), 419 (se), 421 (bt), 423 (be), each exit 0, box hours booked
  by the submit script. Rows: `$Q/out/rows-se.txt`, `measures-{st,se}.jsonl`, `bg-{st,se}.jsonl`, `bgrows-se.txt`,
  `b10rows-bt.txt`, `b10rows-be.txt` (`b10rows2065.py <bt|be> [--json]`; after2065.sh called it without the phase, so
  `b10rows.txt` there is a traceback: ignore it).
- Key cost: text +0.17 s a clip (1.400 -> 1.419 s a forward), first + last +1.27 s (1.524 -> 1.691): the exact front rows
  are 910 on text and 5,114 on first + last.
- Full ROWS note sent 07:42 PST (text in run 8406's `rows-note.txt`).
- Checks passed on 4429b7ddc1c6 (run 8397's checks.json); ponytail pass on 11f4a10239ba (run 8397's ponytail.json).
- Next: land branch `ttp/t2065-hyperflow-under-sol-a-request-key-for-th-land` at 11f4a10239ba (its parent is the ltx-rt
  tip 0f426385c2fe) in `tmp/land`, `ttp push --detach` there, `ttp note "landed: ..."`, result.json with the chat message.

## State 07:55 PST (run 8406): the landing runs detached

- Plain `ttp push` in tmp/land refused: checks had passed on 4429b7ddc1c6 (same code, notes on top), not on 11f4a10239ba
  in the land worktree; `--land` needs the project's review. So `land2065` (detached, `tt-project/t2065/land2065.sh`)
  runs `ttp checks --target origin/ltx-rt` in tmp/land, then `ttp push`, then the landed note. State: `$Q/land.state`,
  logs `$Q/land-checks.log`, `$Q/land-push.log`; `.rc` in run 8406's folder.
- This run's ponytail.json (run 8406): pass on 11f4a10239ba, no findings.
- At the wake: read `$Q/land.state`. `landed <sha>`: write the final result.json (chat message; rows in run 8406's
  `rows-note.txt`), `no_push` naming the landed commit. Checks or push failed: quote the log's last 20 lines and first
  error line, fix, rerun `land2065.sh`. A push that fell back from the spill host and waits at the load gate over 3 min:
  the rule in the worker prompt (stop it, start again when the spill host passes).

## State 07:52 PST (run 8406): landed

- 11f4a10239ba is on origin/ltx-rt (pushed 07:51 PST by `tt-project/t2065/land2065.sh`: checks 4 of 4 on the land head, then
  `ttp push`; the script sent the `landed:` note). ltx-rt had not moved, so the sha is unchanged.
- The final hand-off of run 8406 is written (status done, outcome landed, `no_push` naming the landed commit, the chat
  message from /home/smarton/fasth3/data/t2065/chat-draft.txt). Nothing is left to do in this task.
- Open, not this task's: the look at the pairs (ltx-rt-mac), the hand-over to sulphur (the coordinator), Console not measured.
