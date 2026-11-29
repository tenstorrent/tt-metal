You are reviewing a design plan, not code: GLM_KV_DISPATCH_PLAN.md in the repository root (tt-metal, Tenstorrent).
It proposes replacing the sparse KV push (ttnn.experimental.sparse_kv_push + sparse_push_plan, used by GLM-5.3 shared
layers and by the full layer's pre-send to the next shared layer) with a productized sparse_kv_dispatch op.

Rules: read-only. Do not edit, build, commit, or run anything on the Tenstorrent devices (no pytest, no tt-smi).
Reading files, grep and git log are fine.

Relevant code (this checkout has the experiment plus uncommitted fixes applied):
- models/demos/deepseek_v3_d_p/tt/mla/mla.py (_sparse_pushed_attn, _presend, _push_parity, _sparse_full_dispatch_overlapped)
- models/demos/deepseek_v3_d_p/tt/mla/sparse_kv_push.py (SparseKvPushPlanner, grids, plan cache)
- ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/ (push/, plan/, dispatch/ incl. kernels kvd3_*.cpp, common/)
- tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py, tests/ttnn/unit_tests/operations/experimental/test_sparse_kv_push.py
- models/demos/deepseek_v3_d_p/tests/sparse_mla/perf_cases.py (detect_box / _galaxy_box: mesh, fabric, sp_axis per box)
- tests/pipeline_reorg/blaze_models_prefill_tests.yaml (GLM CI jobs)
- Background design notes: the experiment's KV_DISPATCH_2D_PLAN.md is not in this tree; rely on the code.

Review for:
1. Correctness of the design: compact landing (rank layout + per-block rank table read by the dispatch worker),
   PREFIX/REST/ALL parts on a tree dispatch, sp_axis 1, open meshes and partial tori (FABRIC_2D, TORUS_X, TORUS_Y),
   trace safety, plan reuse across shared layers and packed forwards, buffer parity / pre-send interplay in mla.py.
   Verify the plan's claims against the code; say where they are wrong.
2. Gates: are they clear, measurable, sufficient and not contradictory? Missing configs or cases? Thresholds that are
   unrealistic or too loose given the numbers in section 2? Is anything ungateable as written?
3. Risks and hidden work the plan misses (L1 budget, sub-device grids on 4x4 / LoudBox, semaphores, program cache,
   CI time, fallback/rollback, K3.1 impact).
4. Sequencing of the PRs.
5. Is this the best possible approach to the goal (make GLM-5.3's KV row push as fast as possible, on Galaxy 8x4, 4x4
   and every fabric setup, not only ring x ring), or is there a simpler or faster design? Say what you would change.
6. Exit criteria: does every gate have a clear, binary success condition and a defined measurement (test, config,
   env, number of runs)? Is "done" unambiguous? List any gate a reasonable engineer could argue either way.

Output: a list of findings, each tagged BLOCKER / MAJOR / MINOR, with file:line evidence where it applies, and a
short overall verdict. Be concrete and brief. Write the review to REVIEW.md in the repo root and also print it.
