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
