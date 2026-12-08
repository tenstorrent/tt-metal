ROWS flash kv gather (task 1512, read+design, no build/no device): cells cause, design.
CAUSE (read, partly inferred): Flash runs the exp op (attention_minimax_h3.py:831), not ring_id_sequencer. Gather is fused, one hop at a time. Ring iter 0 reads local K, no remote gate (exp_ring_joint_reader.cpp:408); iters>=1 gate on the remote writer's per-chunk signal (:362); a writer forwards a chunk only after its reader pushed it (exp_ring_joint_writer.cpp:402), so the gather runs in step with compute and any link/skew latency shows as wait K. Never-wait chips = 2 antipodal ring spots per 8-ring (ids 3,7|11,15|16,20|24,28; id->position inferred); the rest wait 62-92 ms, waits repeat every 4 spots. Code alone does not prove why those spots.
DESIGN: a separate K/V gather before the op exposes the whole transfer (> the 1.2 ms/layer wait): no. Smallest real fix: relay received chunks from a deeper writer buffer, not compute-paced. Output bit-equal (data movement only), but it edits the op's handshake.
SECONDS: critical chip 1591 ms vs 1565 ms without wait (reduce.091.json): 26 ms/forward, ~0.1-0.2 s per 10 s clip (not 0.2-0.4: mean wait overstates, the clip waits for the slowest chip). 15 s: not measured, <=0.3 s.
GAP: 10 s first+last 15.1 s vs 8.0 s; this cut 0.1-0.2 s; gap left ~6.9 s. 15 s cells stay 1.2-2.2 s over the table.
AB-CHECK: 1501 wait K 56.7 / 99.6 ms; here critical-path saving 26 ms, gap named: mean vs max chip. Profiler overhead not split in 1501 rows.
NO-GO to build. Settling job if wanted: blx04, <=600 s, 1501 reducer, wait K per ring iter.
[Authored by AI]
