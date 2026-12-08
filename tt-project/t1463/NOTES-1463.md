# Task 1463: state at the end of run 5420 (2026-12-07 about 20:00 PST)

Land head: branch `t1463-land` = 5335e68f5e7e52bb6e56464bd7038272416e010c (10155687b2b4 + 2c39be07ba8e host float64 mix +
5335e68f5e7e adopt's way back and tests). Not pushed: the push is re-review task 1457's.

Done (rows in `/home/smarton/fasth3/data/t1463/post/measure.out` and `/home/smarton/fasth3/data/t1463/post2/summary.txt`):
- Outcome (b): the on-device two-time mix darkens Flash: -1.28/-1.11/-0.34 grey levels at frames 8/24/120 against the
  author's clip, two runs bit-identical (job 716). Host float64 mix: 0.00/+0.02/+0.45 (job 716, and job 748 on the final head).
- Swaps on the final head (job 748): Flash to the 8-step HyperFlow, clip H1 bit-identical to H0; Flash again after the way
  back, F2 bit-identical to F1. The rig cleared `_time_embedder_states` by hand before the HyperFlow rebuild.
- Read-back: the 8-step HyperFlow's device mix is off by 0.0528 of a row's top value (Flash 0.24). LightX2V: no second embedder.
- The first swaps chain ended rc 2: the rig (chain1463.sh line 122, `ls` under pipefail), fixed in root commit e946218569bc.

Running when run 5420 ended: blx04 job 767 (chain c1463b, label wx2b: the tree's device test case, then swap W2 with the
served single-file model built and loaded only, then Flash clip F3), detached as `c1463c`; post step detached as `after1463c`
(both write `.rc` in tt-project/state/runs/5420). This is the last job this task may run (coordinator update 19:25 PST).

Next step: `bash tt-project/t1463/probe1463.sh` exits 0 once both ended; then `bash tt-project/t1463/final1463.sh`
(the on_pass_cmd) writes the done hand-off when everything passed, else exits 3 with the lines. On exit 3: no new job;
read the job's log (last 20 lines, first error line) and hand the miss to the coordinator with its numbers.

Open point (code read, not fixed here): `MiniMaxH3FlashPipeline.release` does not clear `pipeline._time_embedder_states`;
Turbo's `_prepare_transformer` attaches `transformer.two_time` only when it is None. Follow-up named in the hand-off.
