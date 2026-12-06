# t1409 state (updated 12-06 08:40 PST, run 5086)

Plan = the coordinator's decision of 07:50 PST: H4x and Fe went to sulphur as A/B candidates in ONE note;
RULE-H4X verdict stays MISS: O1, O3, O4 (O2 cannot be decided); the tree cell lands once its head test passed.

Done: follow-ups dropped; ROWS served-shape, orbit, faces, motion (O8 1,1,1 against 1,1,1), text-scores
(exabox job 259845), sulphur-note (sent 08:33 PST, filed bc30b22aadccd0fe, text t1409/sulphur-note.txt);
blx04 job 306 (17 clips); tree cell commit 3a5a9adc668d on the task branch (10 lines), not pushed:
`ttp checks` 4/4 passed on it (state/runs/5086/checks.log), ponytail pass (state/runs/5086/ponytail.json);
`ttp obligation progress o497` recorded.

Out now: head test = detached hdt1409 (chain t1409/chain1409.sh hdt hd
ex4-10-H4x-s42,ex4-10-H4u-s42,ex4-10-H14u-s42 - 2), rc state/runs/5082/hdt1409.rc, chain log t1409/hdt.log.
Submit refused while sulphur's test hold on blx04 stands (set 07:20 PST, expires 13:20 PST; never touch it);
the chain retries every 60 s. Nothing submitted yet (36 refusals at 08:33 PST). Do not start a second chain.

Next, in order:
a. hdt1409.rc there: `python_env/bin/python -I -B tt-project/t1409/judge-hdt.py` (prints T1409_HDT PASS or
   FAIL with the three records' crc32, latent hash, prompt record, warnings; rc 3 = a record missing: then read
   the last 20 lines of the job's log under /home/smarton/fasth3/data/t1409/ and the first error line).
   Post `ROWS mystic-h4x head-test` with the job id and the three rows.
b. PASS: `git fetch origin ltx-rt`; tip still 71afe9c2c8b1 -> in the worktree
   `SKIP=check-models-do-not-import-tests ttp push --detach` (checks and ponytail are on this head already);
   tip moved -> rebase, `ttp checks --detach`, new hd.commit, prep1409.sh, head test again
   (job cap 3: 306 + this one + one spare), ponytail again on the new head.
   Then `ttp note "landed: <sha> <one line>"`, `ttp obligation receipt o497 ...`, hand off done with every cell.
c. FAIL: no push; say what differs, hand off with the cell not landed.
d. Before any hand-off: tp-commit every tracked tt-project/ file changed; `tp-commit --check` lists none of mine.
