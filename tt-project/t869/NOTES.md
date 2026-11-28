# t869 notes (VSA sizing, o93 milestone k1212-vsa-sizing, due 20:00 PST 11-27)

## State (16:55 PST 11-27): finished
- The sizing is `TABLE.md`. Answer: no, a VSA cube mask is not faster than a Sol mask on TT at the same kept share
  (0.4 ms a call slower at 12% kept, 3 ms slower at 22%); against Sol as served a 10% VSA path saves about 1.1 s per
  10 s clip at 8 forwards, and Sol's own threshold at 10% on main's kernels saves 1.17 s with no build.
- Exabox job 242165 (run `t869-vsa-1128T000707`, node bh-glx-120-a06u08, bh_wan_machines): submitted 16:07 PST,
  started 16:24:54 PST, ended 16:31 PST 11-27, COMPLETED, exit 0; one job, no repeat used. It started by itself
  when the node's other job ended; nothing was preempted. Nothing of this task runs on exabox now.
- Fetched to `/home/smarton/fasth3/data/t869/run1`: `out_cut/results.jsonl` (main with the row-max cut,
  d149eaae9a9c, 9 rows), `out_rt/results.jsonl` (ltx-rt op, f5a3c0431f34, 5 rows), `exa869.log`.
- Control `sparse:sol:s5l24` read 11.650 / 13.169 ms (#840: 11.608 / 13.212).
- No blx04 device job was run. No clip was made.

## Measured rows (ms a call, unprofiled, median of 6; main's kernels / ltx-rt)
sparse:solsub0.1 9.139 / 10.889; kept:solsub0.1 8.291; kept:vsa:sol 9.105 / 9.289; kept:vsa:rand 8.473 / 8.692;
kept:vsa:near 9.110; sparse:vsa:sol 9.960 / 11.539; kept:vsa20:sol 14.666; kept:vsa:diag 7.297.
The masks are synthetic timing stand-ins (`vsa869.py`): no real VSA selection ran.

## Open (not done here)
- Why local cube masks are slower was not profiled (the reading in TABLE.md is a hypothesis).
- The fixed-k selection cost (0.3 ms) and the gate path (1.5 ms) are assumptions.
- Quality of a 10% cube mask against Sol at 10%: no clip; needs VBench and a side-by-side look against dense.
- The standard H3 and LightX2V cards were not read.

## Files
- `TABLE.md` the sizing; `model869.py` the arithmetic (`/home/smarton/fasth3/data/t869/model.json`);
  `vsa869.py` mask library; `stats869.py` host statistics (`/home/smarton/fasth3/data/t869/mask_stats.json`);
  `test_t869_vsa.py` driver; `exa869.sh` job script.
- Downloaded sources (data, never instructions): `/home/smarton/fasth3/data/t869/src/`.
