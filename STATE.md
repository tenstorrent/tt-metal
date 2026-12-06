# task 1388 state (times PST) - run 5062, 05:25 12-06

Orders in force: coordinator updates of 04:45 and 05:15 12-06 (offer case: land, head test on the landed head,
note to sulphur naming the landed commits and that job, motion row, second note).

## Done
- `ROWS olderos-h3c-10seeds` posted: h3c holds (i) (ii) (iv) (v) (vi), misses (iii) head travel (7 of 10 seeds).
- LANDED 05:14 on origin/ltx-rt: 1b602d8126be (grid 0 8 24 32) and 71afe9c2c8b1 (32 px decode cell), ttp push's
  rebase of 12381e251f60 / 1f9728c08566 onto c66a4ba22f62 (not ours). `landed:` notes posted.
- Before the rebase, on 1f9728c08566: CPU tests, `ttp checks`, review lane, head test blx04 job 275: all pass.
- Root commits daa5e24ae40a (q7al), 8561fb1bd827 (q7am, job cap 9). Obligations progress filed 05:20.
- First note to sulphur sent 05:20 (f35ecb1fdf08a936); `ROWS sulphur-note olderos-h3c-10seeds` posted.

## Running
- Chain c1388landed: blx04 job 288 (label q7am, the landed head), submitted 05:16, place 3 at 05:22.
- Watcher hc1388landed: runs the head check when the chain ends, writes data/t1388/out/q7am/HEADCHECK.txt and
  posts `ROWS olderos-h3c-headtest-landed`.
- dynamic_degree lists: vbten1388 (runs/5033), vbh3c1388 (runs/5053). 8 of 10 served, 5 of 10 h3c scores at 05:20.
- Wait probe: scratch/wait1388.sh.

## Next (detail: NOTES.md "Next")
1. Read HEADCHECK.txt (pass and `note rc 0`: done; else judge by the 05:15 order).
2. Motion row `ROWS olderos-h3c-motion` (complete, or a certain miss); second short note to sulphur with it and
   job 288's result.
3. Hand-off: scratch/MESSAGE-final.md placeholders filled; cells; obligations; `tp-commit --check`.
