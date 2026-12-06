# t1409 state (updated 12-06 09:40 PST, run 5092)

Plan = the coordinator's decision of 07:50 PST: H4x and Fe went to sulphur as A/B candidates in ONE note;
RULE-H4X verdict stays MISS: O1, O3, O4 (O2 cannot be decided); the tree cell lands once its head test passed.

Done: follow-ups dropped; ROWS served-shape, orbit, faces, motion, text-scores, sulphur-note (sent 08:33 PST,
bc30b22aadccd0fe); blx04 job 306 (17 clips). First head test PASSED on 3a5a9adc668d (blx04 job 326,
09:22:57-09:28:59 PST; records moved to /home/smarton/fasth3/data/t1409/out/hd-3a5a9adc668d). Review task 1410
passed that head with two small notes; both settled by amending the commit:
NEW HEAD 74d30a3909cd40dedd637b3e458001c13a5e30f0 (on ltx-rt tip 71afe9c2c8b1, 11 added lines, not pushed):
comment and message now give both flicker figures of rows/orbit.txt (x1.05 window, x1.17 whole frame), the test
row's trailing comment is gone. Exact-id CPU test on it: 58 passed (state/runs/5092/out/clip-1.log).

Out now (run 5092):
- `ttp checks --detach` on 74d30a3909cd: probe
  `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/5092`
- head test on the new exact head = detached hdt1409b (chain t1409/chain1409.sh hdt2 hd
  ex4-10-H4x-s42,ex4-10-H4u-s42,ex4-10-H14u-s42 - 2), blx04 job 329 submitted 09:32:51 PST, chain log t1409/hdt2.log,
  probe `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/5092/hdt1409b.rc`.
  This is the task's 3rd and last blx04 job (cap 3: 306, 326, 329). Do not start another chain.
- DONE 09:36 PST: `ttp checks` 4 of 4 passed on 74d30a3909cd (state/runs/5092/checks.log).
- DONE: ponytail lane on 74d30a3909cd: pass (state/runs/5092/ponytail.json), one note left as is: the comment's
  'background kept is lower on one seed of three (0.24 against 0.36)'; rows per seed 0.237/0.356, 0.229/0.243,
  0.243/0.237, mean 0.236/0.279 (the commit message gives the mean). No amend: it would cost a 4th device job.
- DONE: self-check of the new row through policy.prompt_keyframes, 19 cases pass (state/runs/5092/selfcheck.py).
- Draft of the chat answer: t1409/final-message-draft.txt (add the ltx-rt paragraph with the landed sha).
- Job 329 started 09:40 PST (ltx-host's job 328 ended by itself). ltx-rt tip re-fetched 09:42 PST: still 71afe9c2c8b1.
- A waiting result.json is written in state/runs/5092 (cells so far); overwrite it with the final one.

Next, in order:
a. hdt1409b.rc there: from the project root `python_env/bin/python -I -B tt-project/t1409/judge-hdt.py`
   (T1409_HDT PASS or FAIL; rc 3 = a record missing: read the job log's last 20 lines and first error line).
   Confirm the job ran on 74d30a3909cd (out/hd/run.log `SHA=` line) and H4u crc32 = H4x crc32 (b0de2b74 on the old head).
   Post `ROWS mystic-h4x head-test` for the new head with the job id and the three rows.
b. PASS and checks passed and ponytail pass: `git fetch origin ltx-rt`; tip still 71afe9c2c8b1 -> in the worktree
   `SKIP=check-models-do-not-import-tests ttp push --detach`. Tip moved -> the job cap is used up: hand off and say so.
   Then `ttp note "landed: <sha> <one line>"`, `ttp obligation receipt o497 ...`, hand off done with every cell.
c. FAIL: no push; say what differs, hand off with the cell not landed.
d. Before any hand-off: tp-commit every tracked tt-project/ file changed; `tp-commit --check` lists none of mine.
