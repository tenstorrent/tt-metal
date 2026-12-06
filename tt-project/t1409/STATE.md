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

HEAD TEST PASSED on 74d30a3909cd: blx04 job 329 (09:40-09:42 PST, exit 0): H4x and H4u crc32 b0de2b74, latent
65f2acbb26b678a5, t2va, 0 pictures, 7 forwards; H14u crc32 5b046453, fl2va, 1 picture. ROWS head-test note posted.
PUSH STARTED 09:42:57 PST: `ttp push --detach`, marker
/home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1409-20261206-174257-2367357.json (log beside it), probe
`/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp push --result <marker>`.

Next, in order:
a. Push result 0 (pushed): `git fetch origin ltx-rt`, read the landed sha (the head is on the tip, so 74d30a3909cd
   unless the tip moved and ttp push rebased), `ttp note "landed: <sha> ..."`, `ttp obligation receipt o497 "..."`,
   then `python_env/bin/python -I -B tt-project/state/runs/5092/finalize.py pushed "$(cat tt-project/state/runs/5092/head-test-row.txt)" <sha>`
   (in a later run: copy finalize.py and the old result.json's content into the new run dir first).
b. Push result 3/4/5/2/6: read the log's tail; 5 or 75 -> waiting; 4 -> name the failing check; no new device job.
c. Before any hand-off: tp-commit every tracked tt-project/ file changed; `tp-commit --check` lists none of mine.
