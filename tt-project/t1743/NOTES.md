# Task 1743: Flash same-bytes attention cuts (design note, no device job)

State 00:36 PST 12-13 (run 6853):
- Records read: /home/smarton/fasth3/private/flash-cuts/ROW7-DESIGN-1643.md, ATTN-CUTS-1683.txt,
  /home/smarton/fasth3/data/t1713/RANKED.md, summaries of tasks 1673, 1652, 1510, 1540, 1684, 1633, 1690.
- Kernel read on origin/ltx-rt f262f850d736 in progress (copy of compute_streaming.hpp: /tmp/t1743-cs.hpp).
- Sol path (subagent read): Sol block = ttnn.transformer.sparse_ring_sdpa, kernel sparse_ring_sdpa.cpp +
  sparse_ring_streaming.hpp (own max pass S2 :635-691 with lazy rescale :609-627, biases added before the max,
  Q chunk 64 / K chunk 256, same flat unit deal factory :1358-1363 plus a runtime load balancer :303-350).
  Dense kernel runs under Sol only on dense blocks/steps (default first 2 blocks, 2 steps; author's setting: none).
- Reasoning so far:
  softmax cut: same bytes needs the exact running row max per K chunk (fast exp piecewise linear); closed routes:
  pack-thread fold (task 1673, 165-192 ms slower), constant shift (task 1652), fixed cost (24-31 ms ceiling).
  Ceiling = skip arm 126-137 ms a forward at 73,728 rows.
  tile-row split: 73,728 rows 40 -> 37 tile rows on the busiest core (about 100 ms a forward);
  77,824: 40 -> 39; 79,872 (first+last as served): 0.
- Next: finish reading sdpa_inner_loop_step (CS 949-1420), write /home/smarton/fasth3/data/t1743/DESIGN-1743.md,
  then result.json (cells softmax-design, tile-row-design, code-task-list; no_push).

## State at 00:42 PST 12-13 (after compaction 4)

Kernel read done for the softmax cut (CS = compute_streaming.hpp at origin/ltx-rt f262f850d736, copy /tmp/t1743-cs.hpp):
- Q.K multiply and pack CS:172-211, 1080-1112; masks L1-accumulated after the pack CS:1118-1183; max pass CS:1195-1215
  calling reduce_c_row_group CS:272-333 (unpack every logit tile again, FPU GMPOOL, MOVD2B/MOVB2D); the subtract
  waits on the row group's max CS:361; exp is the fast one (valid to 0.72) CS:340-429.
- Sol path and deal answered by a subagent: Sol op has its own max pass (sparse_ring_streaming.hpp:635-691), q_chunk 64,
  flat deal + runtime load balancer (sparse_ring_sdpa_program_factory.cpp:303-350, 1358-1363). Dense deal
  ring_joint_sdpa_program_factory.cpp:1077-1090, 1381-1403; Sq_chunk_t compile-time arg 3 (:1651, :2425-2429).

Verdicts reached (to write in /home/smarton/fasth3/data/t1743/DESIGN-1743.md):
- Softmax without its own max pass: no go. Same bytes needs the exact running max before the subtract. Exact routes:
  pack-thread fold (task 1673: 165-192 ms a forward slower), unpack-of-subtract (not exact as drawn), math-thread max
  from DST after the matmul (untried; predicted to lose: about 40 FPU instr a tile on the thread that carries the
  matmul, needs a smaller matmul subblock, not exact with a mask so 0 at 79,872 rows), fixed-cost trims (6.5 ms measured,
  24-31 ms ceiling). Ceiling 126-137 ms a forward (0.76-0.82 s a clip text). Sol path: 0.
- Tile-row split: pays about 100 ms a forward (0.5-0.6 s a clip) at 73,728 rows only; 37 ms (0.22 s) at 77,824; about 0
  at 79,872 (first+last as served); 0 on Sol. Needs runtime row count in the kernel for boundary units + proof that
  bytes do not move. Proposal or proof-first task: decide when writing.

Next step: two small reads (unit loop CS:2082-2160; LLK reduce body), then write DESIGN-1743.md, ttp note, result.json
(cells softmax-design, tile-row-design, code-task-list; no_push).

## State at 01:02 PST 12-13 (after compaction 6)

Done since 00:42 PST:
- Why clip bytes move with the Q chunk (task 1510's open question), from the code at origin/ltx-rt f262f850d736,
  not proven by a run: the x V multiply runs two ways by a row's place in its Q chunk. Row group 0 (tile rows 0-1
  of each chunk) goes through the split-drain: 4 partial matmuls of 4 K tiles each, summed by the packer's L1
  accumulation (compute_streaming.hpp 1276-1348, `matmul_inner = actual_sbw`, `llk_pack_reconfig_l1_acc(1)`).
  Row groups 1..3 sum the whole 16-tile K chunk in DST (1473, 1517-1526). fp32 dest accumulation is off, so the two
  orders round differently. Nothing else ties a row's bytes to its chunk (subblock shapes, fidelity, formats, K order).
- Tile-row design that follows: keep the chunk grid, deal row groups (2 tile rows), a chunk at a core's edge is
  shared by two cores as a head part (rows 0..k-1, keeps the split-drain) and a tail part (rows k..7, first row
  group through the full-K-chunk sum after a plain drain). Every row keeps its path, so bytes can stay equal.
- Seconds: 73,728 rows: 2,016 row groups a chip on 110 cores = 18.33, busiest 19 = 38 tile rows against 40:
  68 ms a forward gross, about 52-62 net of one more part unit (0.3-0.4 s a clip). Single tile rows: 37 against 40,
  102 ms gross (0.62 s), needs odd splits (1-row subblocks, one more byte question). 77,824: 0 by row groups.
  79,872 (first+last as served): 0 (already 39.7 of 40). Sol: 0.
- Extra cores (FLOOR_RUNG_SDPA_EXTRA_CORES, on ltx-rt for the 15 s rung) do not even the 10 s text deal:
  504 units need 126 cores for 4 each; 112 gives 56 x 5 + 56 x 4.
- Update 00:50 PST (order 5171, text cut off after item 2): acked; plan unchanged (item 1: the 79,872 landing
  stands = context; item 2 is the voice task's).

Verdicts: softmax cut: no go, row closes (no exact route with a gain left). Tile-row split: design exists; a proposal
to the user, not queued (0.3-0.4 s on text only, days of kernel work, 0 at 79,872 and on Sol); my pick: not now.

Next step: write /home/smarton/fasth3/data/t1743/DESIGN-1743.md, ttp note, tp-commit --check, result.json
(cells softmax-design, tile-row-design, code-task-list; no_push).

## State at 01:06 PST 12-13 (after compaction 7)

Done since the last section:
- `/home/smarton/fasth3/data/t1743/DESIGN-1743.md` written (266 lines): both designs with file and line, the
  expected seconds on the dense and Sol paths, risks, verdicts, the tile-row task spec (not queued), sources and
  the card table, the gap rows.
- The Flash card was read again (about 01:00 PST): no setting differs for these cuts.
- Updates 5176 and 5177 (the same text, cut off after item 2; the first-dense Sol arm and the Console table):
  acked; nothing in this note changes for them.
- Hand-off written: `tt-project/state/runs/6853/result.json` (status done, cells softmax-design,
  tile-row-design, code-task-list, no follow-ups queued, no_push).
- Clock correction: the section above titled 01:02 PST was committed at 01:00 PST; times in it are a few
  minutes early or late, not hours.

Next step: none. If the run is restarted, check result.json exists and `tp-commit --check` lists none of t1743.
