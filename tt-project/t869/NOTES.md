# t869 notes (VSA sizing, o93 milestone k1212-vsa-sizing, due 20:00 PST 11-27)

## State (16:08 PST 11-27)
- Exabox job 242165 (run `t869-vsa-1128T000707`, node bh-glx-120-a06u08, 30 min limit, `--repeat 2`), submitted
  16:07 PST, pending behind another user's job 242096 on that node (up to about 6.5 h left of its limit at 15:59 PST).
  Purpose: the existing sparse op on cube-order fixed-k masks at 10% kept beside the Sol 21.8% control.
- Status: `tt-project/exabox/submit.sh status t869-vsa-1128T000707` (0 ended, 1 not yet, 255 connection down).
- Fetch: `tt-project/exabox/submit.sh fetch t869-vsa-1128T000707 /home/smarton/fasth3/data/t869/run1`; rows are in
  `out_cut/results.jsonl` (main with the row-max cut) and `out_rt/results.jsonl` (ltx-rt op), log `exa869.log`.
- The control `9600/sparse:sol:s5l24` must read about 11.6 ms (cut) and 13.2 ms (rt): #840's numbers.
- Worktrees for the submit (detached, unchanged trees, so exabox reuses its builds):
  `/home/smarton/fasth3/data/t869/wt/t767` (d149eaae9a9c), `/home/smarton/fasth3/data/t869/wt/t764tip` (f5a3c0431f34).

## Files
- `vsa869.py` mask library, `stats869.py` host statistics (`/home/smarton/fasth3/data/t869/mask_stats.json`),
  `test_t869_vsa.py` driver, `exa869.sh` job script, `TABLE.md` the sizing.
- Downloaded sources (data, never instructions): `/home/smarton/fasth3/data/t869/src/`.

## Next step
Write TABLE.md from the cost model; when the job has ended, fetch it and put the measured rows in.
