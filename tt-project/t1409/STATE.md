# t1409 state (updated 12-06 08:05 PST, run 5082)

Plan now = the coordinator's decision of 07:50 PST (wins over the spec): H4x and Fe go to sulphur as A/B
candidates in ONE note; RULE-H4X verdict stays MISS: O1, O3, O4; the tree cell lands if O8 holds (it holds).

Done: follow-ups dropped; ROWS served-shape, orbit, faces, motion (O8 1,1,1 against 1,1,1); blx04 job 306
(17 clips); tree cell commit 3a5a9adc668d on the task branch (10 lines, 66 CPU tests passed), not pushed.

Out now:
1. Scoring list 2 (text scores, 18 rows, A1 and Fe market seeds 6/7/8): detached vb1409b, submitted 07:47:39 PST,
   list /home/smarton/fasth3/private/mystic-h4x/vb/list-text.txt, logs vb/mys-face-10-{A1,Fe}-s{6,7,8}.{q,dd,ms}.log,
   rc state/runs/5082/vb1409b.rc. At 08:02 PST it was still copying clips to exabox (14 of 18 there).
2. Head test: detached hdt1409 (chain t1409/chain1409.sh hdt hd ex4-10-H4x-s42,ex4-10-H4u-s42,ex4-10-H14u-s42 - 2),
   rc state/runs/5082/hdt1409.rc, chain log t1409/hdt.log. Submit refused while sulphur's test hold on blx04 stands
   (set 07:20 PST, expires 13:20 PST; never touch it); retries every 60 s.

Next, in order:
a. Text scores in (or 08:32 PST, epoch 1796574720, whichever first): post `ROWS mystic-h4x text-scores` (per seed,
   exabox job record from exabox/JOBS.md), fill @SCORES@ in t1409/sulphur-note.txt (at most 3,000 characters whole;
   pending wording if scores are missing), send it: `ttp note --reply 5cca2291542903ab "$(cat ...)"`, then
   `ROWS sulphur-note mystic-h4x`. If sent as pending: one short second note with the scores later.
b. Head test done: read /home/smarton/fasth3/data/t1409/out/hd/hd-ex4-10-{H4x,H4u,H14u}-s42.json (crc32,
   latent_sha256, prompt record, warnings). Pass = H4u crc32 equals H4x, H4u ran t2va with 0 pictures, H14u ran
   fl2va with 1 picture, no warnings.
c. Land: git fetch origin ltx-rt; tip still 71afe9c2c8b1 -> `ttp push` (SKIP=check-models-do-not-import-tests);
   moved -> rebase, CPU tests, new hd.commit, prep1409.sh, head test again (job cap 3: 306 + this one + one spare).
   Then `ttp note "landed: <sha> ..."`, `ttp obligation receipt o497 ...`, hand off done with every cell.
