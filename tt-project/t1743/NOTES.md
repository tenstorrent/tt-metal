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
