# Task 1685: kernel marks of the dense Flash attention op at 73,728 rows (10 s text), marked beside unmarked

State at 23:00 EST 12-09 (run 6487, 3rd compaction). Nothing submitted yet; 0 of 2 device jobs used.

## Found (read-only)
- Task 1501's marks build is intact on blx04: tree B `tt-project/worktrees/t1442-build` (HEAD 74d30a3909cd), root
  `/home/smarton/fasth3/data/t1496/root` (root.ok = B's HEAD), cache `/home/smarton/fasth3/data/t1496/jit_prof`.
  No tree build needed. B and that data folder are read-only for this task.
- compute_streaming.hpp is identical in B and ltx-rt 54bc1bd94258: the spec's line numbers apply. The pack block
  define is at B's ring_joint_sdpa_program_factory.cpp 2489-2490 (SDPA_MIN_BLOCKED_PACK_TILES, kernel-only use in
  `should_use_blocked_pack_width`); Python sets `min_blocked_pack_tiles=2` (models/tt_dit/blocks/attention.py:84).
- Plan token of the 10 s text clip: `mos-n243-f6-t-s44` (warm-up `wmos-n243-f6-t-s44`), `T1474_LADDER=fit512`
  pads it to 73,728 rows (confirm from the clip rows after the run).
- Task 1501 timings: cold root compile + 1 forward 213.6 s (job 087); warm 6 forwards "1 passed in 136.74s"
  (job 091); close about 29 s a forward of zone data. A block starts only with 150 s left of 570 s.

## Design
- Own data folder `/home/smarton/fasth3/data/t1685` (src, root, root.ok, jit_prof, tree copy, out, cwd, tmp);
  ledger entry needed when it is made.
- ONE private root for every arm. The marks switch rides on the pack define: Python value v >= 4096 means
  "marks on, real pack value v - 4096"; the header copy turns the macros on only then, and line ~41 of
  compute_streaming.hpp takes `% 4096`. So: marked arm = 4098, unmarked arm = 2, pack arm = another value (no marks).
  Each value compiles only the SDPA kernels cold. The driver copy overrides `min_blocked_pack_tiles` from
  `T1685_PACK_TILES` (wrapper around ttnn.SDPAProgramConfig). To check first: the host C++ does not use or
  validate the value beyond the define.
- New compute slots (12, header unchanged): 0 other (+ wait Q, mask/restore), 1 wait K, 2 max-pass tail
  (uninit, commit, pack, push), 3 wait V, 4 Q.K multiply, 5 exp and row sum, 6 max reduce rows, 7 set-up of the M4
  list (997, 1017-1025, 1089-1091, 1320-1322, 1472, 1506-1508), 8 V multiply, 9 rescale, 10 max-pass lead-in
  (hand-shake 1192, copy of the previous max, reduce init: X3), 11 out + reciprocal/normalize.
- Job 1 (warm-up, stop step 1): marked 4098 (whole root cold, about 215-230 s), unmarked 2, pack arm value.
  Job 2 (measure, all warm, 6 forwards each): marked, unmarked, pack arm. Marks' overhead = marked op - unmarked op.
- Reducer: reduce1496.py with the new slot names, the unmarked op from its ops CSV, idle by core group
  (46 cores with 4 units against 64 with 5 units a chip, all chips).

## Coordinator update 22:50 EST (acked)
1. FLASH-BEYOND.txt (private/flash-cuts): rows near 171 and 305 overstate; change to "pack-thread fold ended by
   RULE-1673.md, unpack variant untimed"; add one line on the unpack variant after my max-pass bucket is measured.
2. `ttp machines change edit 7072 --expires 2d`: done 22:55 EST ("edited #7072 blx04: t1187 ...").

## Next step
Check the host use of min_blocked_pack_tiles and the pack widths; write patch1685.py, run1685.sh, chain1685.sh,
blx04-submit.sh, drive copy, reduce1685.py; CPU fit proof (cc1496.py method) and `run1685.sh check`; device
preamble + lint; launch the warm-up chain detached; hand off `waiting`.

## State at 23:12 EST 12-09 (5th compaction; still nothing submitted, 0 of 2 jobs used)
Found since the design above:
- The host C++ only writes the pack value into the kernel define map (B's ring_joint_sdpa_program_factory.cpp
  2489-2490), so the 4096 switch works: v >= 4096 = marks on, real value v % 4096 (CS line 42 gets `% 4096`).
- Pack arm value: 64 (blocked pack off at every width; `should_use_blocked_pack_width` in
  sdpa_streaming_common.hpp 201 and 257). 2 is already the lowest threshold, so only a higher value differs.
  It runs last in each job (per-tile pack at width >= 8 is untried on Blackhole).
- Own tree copy needed (task 1496's is 254 M and the run script writes the driver into it):
  /home/smarton/fasth3/data/t1685/tree-a918af9bf47e; there models/tt_dit/blocks/attention.py line 84
  `min_blocked_pack_tiles=2` reads env T1685_PACK_TILES (4098 marked, 2 unmarked, 64 pack arm).
- New compute marks (lines of B): S(0) b997, S(7) a997, L(0) a1014, S(7) a1025, S(5) a1088, S(7) a1091,
  S(0) a1183, S(10) a311, S(6) a315, S(2) a1216, S(7) a1321, S(7) a1472, S(7) a1508; the rest as task 1496.
Next step: write t1496_prof.hpp copy, patch1685.py, setup1685.sh, run1685.sh, chain1685.sh, blx04-submit.sh;
CPU fit proof; lint; launch J1 (warm-ups: marked, unmarked, pack) detached; hand off `waiting`.

## State at 23:40 EST 12-09: chain t1685w launched (0 of 2 jobs submitted yet)
- Scripts committed a120b4a08ef8 (fasth3-opt): t1496_prof.hpp (marks only when SDPA_MIN_BLOCKED_PACK_TILES >= 4096),
  patch1685.py, setup1685.py (tree copy reads T1685_PACK_TILES; real site models/tt_dit/models/transformers/minimax_h3/
  attention_minimax_h3.py, all sites patched), cc1685.py, run1685.sh, chain1685.sh, blx04-submit.sh.
- Data folder /home/smarton/fasth3/data/t1685 (ledger #8824, expires 3 d): root, src, tree-a918af9bf47e, jit_prof (empty), out, cc.
- CPU fit proof (limit 70,688 B): value 4098 program 66,216 B room 4,472 B (marks in all 5 kernels); 2: 61,544 B;
  64: 61,520 B; 8: 61,592 B. No mark dropped, no text mismatch. `run1685.sh check` rc 0.
- Chain: `ttp detach t1685w ... chain1685.sh t1685w warm` (pid 164479, 23:37 EST). Job 1 = phwu phwm phwp (stop after
  forward 1; unmarked first, it pays the whole cold compile), job 2 = ph2m ph2u ph2p (6 forwards each; ph2q = pack 8 if
  job 1's pack-64 block started and failed). Chain stops if job 1's m or u block fails.
- 23:38 EST: first submit refused by the lint: "a broker update is pending there and installs only while no job runs
  or waits: FastH3 submits wait 180 s more, then one goes through". The chain retries every 60 s. No workaround.
- Markers: /home/smarton/fasth3/data/t1685/out/<label>/block.<job>.rc (0 = passed), .started. Chain log
  tt-project/t1685/t1685w.log, job ids t1685w.ran, end code t1685w.done.

## Next run (exact steps)
1. `tail -20 tt-project/t1685/t1685w.log; cat tt-project/t1685/t1685w.ran tt-project/t1685/t1685w.done`.
2. Proof per arm: T1496A..D rows only in ph2m's zone CSV; rows 73,728 in the clip record (text plan mos-n243-f6-t-s44
   with T1474_LADDER=fit512; not computed beforehand).
3. Write reduce1685.py from tt-project/t1496/reduce1496.py (subagent): slot names of the Design section above,
   unmarked op from ph2u's ops CSV, marks overhead = op(ph2m) - op(ph2u), idle by core group (46 cores with 4 units
   against 64 with 5 a chip), pack arm op beside ph2u. Median over forwards 2-6.
4. Measured column in section 1 of /home/smarton/fasth3/private/flash-cuts/ATTN-CUTS-1683.txt (job id, blx04, date);
   `ttp note "ROWS ..."`; decision for M4 (slot 7), X3 (slots 10 + 2 against 6), K1 (slots 1 + 3): ms a forward,
   x 6 = s a clip, build size, over or under 50 ms. ab-check with fasth3-reconcile bucket (max pass against 137.3 ms
   of tasks 1643/1652; rescale against 25 ms of task 1511). gap line (14.06 s against 8.0 s), reconcile line.
5. Coordinator update item 1 (follow-up 18074), not done yet: FLASH-BEYOND.txt rows near lines 171 and 305 (the
   pack-thread fold ended by RULE-1673.md; the unpack variant is untimed) + one line on the unpack variant from
   `git show ttp/t1673-flash-exact-row-max-without-a-pass-of-it:...` and the measured max-pass bucket; same line in
   the hand-off as a proposal.
6. `ttp obligation receipt o569`, `tp-commit --check`, result.json with cells marks-73728, unmarked-arm,
   pack-block-arm, decision, `message` (the deliverable), no_push, the ledger line of entry 7072 (in this file above).
- If job 1's marked block failed or hung (the sync marks inside reduce_c_row_group, lines 311 and 315): drop those
  two edits, put the lead-in mark after line 1199 `configure_single_tile_pack(cur.max);`, rerun patch1685.py and
  cc1685.py, and use the one job left as `ph2m ph2u` (marked pays an SDPA-only cold compile).
- If blx04 has not taken job 1 by about 00:40 EST 12-10: stop the chain by its pid, use f201 through
  tt-project/t1597/submit1597.sh (160 W limit; say the box differs from task 1501's).

## Run 6503 state at 00:11 EST 12-10 (after the 3rd compaction)

Done:
- Jobs 494 (warm-ups) and 496 (arms ph2m marked, ph2u unmarked, ph2p pack define 64) ended exit 0 on blx04,
  23:40-23:57 EST 12-09. Both device jobs of the spec are used: no further device job.
- `reduce1685.py` written. `extract` ended (EXTRACT DONE, rc 0): pickles in /home/smarton/fasth3/data/t1685/red/
  (ph2m.pkl, ph2u.pkl, ph2p.pkl). Mark rows only in ph2m (ph2u and ph2p: slot rows 0).
- First reads, hook clock, forwards 2-6: ph2m 2,119-2,125 ms a forward, ph2u 2,025-2,027, ph2p 2,151-2,167.
- Coordinator item 2 done (ledger entry 7072 edited, expires 2 d).
- Coordinator item 1, part 1 done: FLASH-BEYOND.txt rows at lines 171 and 305 now say the pack-thread fold is
  closed by RULE-1673.md and the unpack variant is untimed, never built.

Next (exact):
1. `python_env/bin/python tt-project/t1685/reduce1685.py tables /home/smarton/fasth3/data/t1685/out 496`
   (never run yet: expect small bugs, e.g. the key names of J["marks"] in fwd_bounds). Output:
   tt-project/t1685/reduce1685.496.txt and .json.
2. Measured column into section 1 of /home/smarton/fasth3/private/flash-cuts/ATTN-CUTS-1683.txt, rows M3, M4, X3,
   K1 and the ranking; `ttp note "ROWS ..."`.
3. Decision: M4 = slot 7, X3 = slots 10 + 2, K1 = slots 1 + 3, M3 = op(ph2p) - op(ph2u); 50 ms a forward line.
4. Coordinator item 1, part 2: one line in FLASH-BEYOND.txt after the route D block on the unpack variant, from the
   served compute_streaming.hpp of branch ttp/t1673-flash-exact-row-max-without-a-pass-of-it (not the quasar copy)
   and the measured max-pass bucket.
5. ab-check with fasth3-reconcile, gap line, reconcile line, obligation o569 receipt, tp-commit, result.json.

## Run 6503 state at 00:20 EST 12-10 (after the 4th compaction): measured split done, write-up left

Done: `reduce1685.py tables` ran clean -> `reduce1685.496.txt` / `.json` (job 496, blx04, 23:48-23:57 EST 12-09,
forwards 2-6, 47 attention calls a forward). 2 of 2 device jobs used (494, 496): no further device job.

Results (attention op, ms a forward, mean of chips):
- ph2m marked 1,492.7; ph2u unmarked (served) 1,369.6; ph2p (pack define 64) 1,529.4.
- marks' own overhead +123.1 (+9.0 %); pack arm M3: 64 is +159.8 slower than 2 -> closed, 2 stays.
- marked split, unpack thread, 5-unit cores (the critical path): other 26.4; wait K 25.3 (2.3..58.3 by chip);
  max-pass tail 4.5; wait V 2.0; Q.K 526.0; exp+sum 119.1; max reduce 83.2; per-K-chunk set-up 61.4; V 506.0;
  rescale 106.2; max-pass lead-in 29.4; out 1.9; outside marks 1.6; sum 1,492.9.
- idle at the end by core group (kernel zones): unmarked 5-unit 2.0, 4-unit 227.3, all 96.2; marked 1.5 / 250.8 / 105.8.
- laps a K chunk by slot (of 102): 0:12 1:1 2:4 3:1 4:20 5:16 6:4 7:25 8:7 9:7 10:4 11:1 -> marks' share of a slot
  = laps/102 x 123.1 ms (slot 7: 30.2; slots 10+2: 9.6).

Decisions (50 ms a forward build line), unmarked range = [marked - lap share, marked x 0.9175]:
- M4 (slot 7): 31-56 ms as a ceiling (0.19-0.34 s a clip), 12 of its 25 laps are the multiply re-arm that a hoist
  cannot remove -> under the line.
- X3 (slots 10+2): 24-31 ms (0.15-0.19 s) -> under. Whole max pass (10+6+2) 103-107 ms unmarked against the skip
  arm's 137.3 (task 1652): fasth3-reconcile passes; the 30-35 ms beyond = the subtract's wait on the max + packer hand-shake.
- K1 (slots 1+3): 27.3 ms mean on the critical cores (4.2..60.4 by chip), 0.16 s -> under on the mean.
- Rescale 97.4 against 25 (task 1511) / 4.5 (task 1619): those A/Bs kept the fused accumulate (reconcile in hand-off).

Next steps, in order: (1) ATTN-CUTS-1683.txt section 1 measured column + rows M3, M4, X3, K1; `ttp note "ROWS ..."`;
(2) FLASH-BEYOND.txt one line on the unpack variant (answer: avoids the fold's stall class but needs a second unpack
of all 32 tiles or a lagged max; ceiling 24-31 ms, not worth a timing arm); (3) clip seconds per arm from
/home/smarton/fasth3/data/t1685/out/<arm>/progress.jsonl for the reconcile line; (4) `ttp obligation receipt o569`;
(5) tp-commit --check; (6) result.json (status done, cells marks-73728, unmarked-arm, pack-block-arm, decision; no_push).

## Run 6503 at 00:35 EST 12-10: write-up done, hand-off left

Done: ATTN-CUTS-1683.txt (section 1 measured block; MEASURED lines in rows M3, M4, X3, K1, the ranking, the gap and
ab-check lines); FLASH-BEYOND.txt one block on the unpack variant after the route D block; `ttp note "ROWS ..."`.
Reconcile facts: the job renders the denoise only (no decode). Unmarked arm: denoising section 15.42 s = preamble 0.8
+ first step 3.8 + 5 x 2.025 + 0.69 un-named. Forward's clock 2,026.0 ms x 6 = 12.16 s, of it the op 8.22 s.
Clip 14.06 s is task 1675's; the gap to 8.0 s stays 6.06 s.
Left: `ttp obligation receipt o569`, tp-commit --check, result.json (status done, no_push, cells).
