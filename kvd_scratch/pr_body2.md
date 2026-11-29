Draft, one commit: `ttnn.experimental.sparse_kv_dispatch` for GLM-5.3 shared-layer KV rows. Not for merge yet.

**What**
- `sparse_kv_dispatch` (v3): store-and-forward KV row dispatch on any 2D fabric. One TX core per direction and link, 2 relay workers per port, planners that read and route this chip's own rows. Rows land in the push's compact buffer, so sparse SDPA is unchanged.
- Plan once, dispatch many: planners record their routing on the first call of a plan build and replay it after. Per-planner status lines and a plan generation make a silent fallback testable.
- Two planners per core (BRISC on NoC 0, NCRISC on NoC 1), and a joint port placement that puts each port's TX and workers next to its own Ethernet core, also when one program serves the whole mesh.
- GLM (behind `SPARSE_MLA_KVD_SPIKE=1`): beside sparse SDPA the dispatch takes the top 3 rows (24 port cores by the Ethernet cores + 12 cores with 24 planners); SDPA runs on rows 3-9 (84 cores). Pre-send beside the previous layer's SDPA, replayed rest before SDPA.
- `sparse_push_plan`: owner-major slots and a rank table.
- Plan and results: `GLM_KV_DISPATCH_PLAN.md`.

**Results (local Galaxy, layer 42 of the 517K-token real prompt, 512K cache, traced, vs clean main)**
| mesh | full layer | shared layer |
|---|---|---|
| 8x4 | 7.92 -> 6.99 ms (0.88) | 3.52 -> 2.48 ms (0.70) |
| 4x4 carve | 7.25 -> 6.88 ms (0.95) | 2.85 -> 2.32 ms (0.81) |

Carve shared 256K: 1.78 -> 1.76 ms. Op alone on the 36-core top-row grid matches the full 120-core grid (L62: 622 vs 623 us). Exact on 8x4 torus (exact 8/8, replay parts 20/20). Broad A/B and determinism are next.

**Known gaps**
- The plan kernels are not yet on main's five-RISC plan (#67166) (198 vs 117 us); with dispatch off the push runs the older two-RISC plan.
- Scratch env knobs (`SPARSE_MLA_KVD_*`, `KVD_DESIGN`, `KVD3`, `SCRATCH_*`), the v1/v2 kernels and `kvd4` are still in.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
