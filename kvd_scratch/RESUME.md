# GLM-5.3 sparse_kv_dispatch: where the work stands (2026-11-29)

Scratch snapshot, not for merge. Scripts here hard-code paths from the original host (b09u08): worktrees under
`/home/pjosipovic/tt-metal-worktrees/`, scratch under `/data/.../scratchpad`. Adjust `S=` / `W=` when resuming.

## Branches (all on origin)

| branch | what |
|---|---|
| `pjosipovic/glm-kvd-pr2` | **The validated commit `2b1e39f73d6`** (one commit on main `75db82b5c57`): steps 1-3 below. Draft PR #67644 still points at the older `5a65e771d59` on `pjosipovic/glm-sparse-kv-dispatch`. |
| `pjosipovic/glm-kvd-rest` | Step 4 WIP on top of `2b1e39f73d6` (this commit) + this `kvd_scratch/` dir. Uncommitted-quality, scratch knobs. |
| `pjosipovic/glm-kvd-plan` | Step 3 scratch state (plan op on 5 RISCs, before folding). |
| `pjosipovic/glm-kvd-split` | Step 2 scratch state (top2_c10 split). |
| `pjosipovic/glm-kvd-experiments` | The `stash@{0}` of the older LEAF / PTRISC experiments (dead ends, kept for reference). |
| `pjosipovic/glm-kvd-ptrisc-wip` | Uncommitted edits from the old kvd-ptrisc edit worktree (superseded). |

## Done (in `2b1e39f73d6`)

1. **Lock-in**: 8 port cores (one per Ethernet link) + 3 unified cores per port, no planner cores; decisions on TRISCs,
   BRISC/NCRISC NoC only; per-chip placement; 12 rows/packet; class-1 staging 4; per-row link hash. Dead knobs gone.
2. **Grid split top2_c10**: dispatch on rows 0-1 + cols 10-11 of rows 2-9 (40 cores); sparse SDPA on cols 0-9 of rows
   2-9 (80 cores = 160 query rows x 2 tokens, no split-K). Outputs bit-exact with main's push on all 32 chips.
3. **Plan op on 5 RISCs** for push, owner-major and rank-table plans (TRISCs do ranks/bases/rewrite like #67166):
   dispatch plan 153 -> 88 us (main 86) at 64K; push path back to main's behaviour.

A/B vs main (traced, `ab_s3.csv`): new <= main on every case on 8x4, 4x4 carve and 4x4 stage; full layer 0.84-0.993,
shared 0.67-0.997, gates 0.94-0.99. Untraced outlier: stage L58 256K shared 1.086 (unexplained). Correctness: op tests
green on all fabrics/meshes, determinism bit-exact; Claude + Codex reviews folded in. Not pushed to the PR branch.

## Step 4 (open): the shared layer's REST dispatch before SDPA

REST costs ~89-99 us on 8x4 (51-76 on carve) but its bytes need only 12-30 us of link time; ~40-67 us is fixed.
Biggest part: the 8-class END wave (~4.5 us per class, even with no data). At 512K the REST replay also scans the
PREFIX entries. Ideas, in order:
- (b) split the replay record by part (REST reads only its entries): **this WIP hangs the 8x4 replay op test**
  (`test_dispatch_parts[slabs8-replay-split_mid-torus_xy]`, "All NOCs hung" on devices 6 and 12). Bug not found yet;
  `b_diff.patch` is the change, a Codex review of it was in progress. Next: control run on `2b1e39f73d6`, then (b)
  under `TT_METAL_WATCHER=1` (NoC sanitizer) so it errors instead of hanging. Each hang needed a manual Galaxy reset.
- (c) lighter replay prologue (`KVD_FAST_PROLOGUE`, off).
- (a) count-based termination replacing the END wave (est. REST 89 -> ~45 us): drain credits/acks after a done
  barrier; compare multicast vs ring reduce-broadcast; keep END chain behind a knob; miscount must not hang silently.
- Then: explain the untraced stage outlier; 4-layer group (1 full + 3 shared) A/B of the full layer's pre-send on/off.

## Dead ends (measured, don't retry)
Last-hop rows straight to DRAM (fabric scatter <= 4 rows/packet: +65% packets, 455 -> 754 us), credit piggyback,
posted gather, stateful NoC writes, deep-first ordering, multi-slot drain, PLDIR / hbag placement, K=4 unified
cores, skipping empty classes in REST (hangs: deep classes carry data on other chips).

## Tools
- `ab.sh` + `ab_table.py`: one session per mesh per arm, shared cache fill (`SCRATCH_REAL_BOTH`), ~20 min for 3 meshes.
- `split_exp.py` + `test_zz_split_server_scratch.py`: in-process split server (16 s bring-up, 7-28 s per request).
- `scratch_hooks/`: section timers, grid switch, no-pre-send switch for mla.py / sparse_kv_push.py.
- `kvd_run_mesh.sh`: runner (8x4 / stage / carve) around `scripts/run_safe_pytest.sh`.
- `glm_kv_dispatch.html`: the report artifact (claude.ai/artifact/S83ddFAHF3mzUQkuR4fFkR).
