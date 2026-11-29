Draft, one commit: `ttnn.experimental.sparse_kv_dispatch` for GLM-5.3 shared-layer KV rows. Not for merge yet.

**What**
- `sparse_kv_dispatch` (v3): store-and-forward KV row dispatch on any 2D fabric (planners, one TX core per direction and link, relay workers). Rows land in the push's compact buffer, so sparse SDPA is unchanged.
- Plan once, dispatch many: planners record their routing on the first call of a plan build and replay it after; per-planner status lines and a plan generation make a silent fall-back testable.
- GLM shared layers use it behind `SPARSE_MLA_KVD_SPIKE=1`: pre-send beside the previous layer's attention, then the replayed rest on the 32 cores beside attention as one program per mesh. This also replaces the shared layers' prefix gather on gather configs (4x4 stage, torus X/Y, open mesh).
- `sparse_push_plan`: owner-major slots, rank table, dispatch-only mode.
- Plan and results: `GLM_KV_DISPATCH_PLAN.md`.

**Results (local Galaxy, before rebase; dispatch / push, traced)** — rebased re-measurement vs clean main in progress; L42 so far: 8x4 256K 0.87, 512K 0.71; carve 256K 1.02, 512K 0.86.
- 8x4 torus XY, real data: L42 512K 0.73, L42 256K 0.86, other cases 0.94-0.98.
- 4x4 carve: L42 512K 0.88, L42 256K 1.02 (the only loss), other cases 0.97-0.99.
- Gather configs, shared layer long vs gather: 4x4 stage 0.47, torus X 0.36, torus Y 0.38, open mesh 0.24.
- Every output bit-exact vs the push.

**Known gaps**
- The branch's plan kernels replace main's five-RISC plan (#67166), so the default push path runs the older two-RISC plan and may miss main's GLM 8x4 targets. The port onto #67166 is pending.
- Carve L42 256K +2%: the dispatch's pre-send contends with sparse SDPA (attention +335 us vs +230 us with the push).
- Full layer on gather configs +3-7% (sub-device split + pre-send contention); net per full + shared pair is still faster.
- Scratch env knobs (`SPARSE_MLA_KVD_*`, `KVD_DESIGN`, `KVD3`, `PLAN_ABL`, `SCRATCH_*`), the v1/v2 kernels and `kvd4` are still in; next cut is v3-only.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
