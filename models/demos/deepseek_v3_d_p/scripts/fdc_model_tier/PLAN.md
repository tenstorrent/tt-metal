# Galaxy Field Diagnostic Coverage, model tier: plan

- Workstream: Galaxy Field Diagnostic Coverage, model tier ("FDC model tier").
- Base: tenstorrent/tt-metal main @ `1d91c72bf83` (2026-12-21 17:55 CET). Branch `mbezulj/fdc-model-tier`.
- Location: `models/demos/deepseek_v3_d_p/scripts/fdc_model_tier/`.
- Companion docs: `RULEBOOK.md` (rules), `MOCKUP.md` (example run).
- Status: plan only. Nothing here is built.
- Code citations are `path:line @ sha`; sha `1d91c72bf83` unless stated. `(unverified)` = not checked in code.
  Paths are repo-relative, except in the section 2 table (prefix in its header).
- Section 11 lists where code differs from the deck and earlier notes. The plan follows the code there.

## 1. Goal and scope

Goal: run one model layer on one BH galaxy under a controlled MoE and indexer load, and name the chip when it hangs,
goes non-deterministic or loses accuracy.

| In scope | Out of scope |
|---|---|
| 4 single-layer tests: GLM-5.3-L6, GLM-5.3-L7, Kimi-K3.1-L1, Kimi-K3.1-L3 | Tier 0 hardware gates and matmul ND: now in the exabox health check |
| 3 modes per test: collect, smoke (default 300 s), soak (default 3600 s) | Quad (SC4) and multi-galaxy runs |
| 3 load patterns: average (default), hot-chip, hot-ubb | Multi-layer and full-model soaks |
| Stage 8x4 (default) and 4x4 tray half | Sub-torus [RING, RING] 4x4 (Q6) |
| Random-init weights, seeded | Checkpoints, TTNN weight caches, Weka |

- Replaces the old "Tier 1" of the gwdt rule book, split into smoke and soak.
- Preconditions (outside this suite): deployment tests and exabox health check PASS on the galaxy.
- The "Model Galaxy Tests v2" spec draft says real weights from the TTNN cache. This tier is random-init only.

## 2. Test matrix

| Test key | Attention + FFN | E / top-k | Experts per chip 8x4 / 4x4 | MoE control | Indexer control | Reuse (under `models/demos/deepseek_v3_d_p/`) |
|---|---|---|---|---|---|---|
| `glm-5.3-l6` | DSA, own indexer + MoE | 256 / 8 | 8 / 16 | router score bias | crafted hidden-state inputs + 204,800 prefix | `tests/test_prefill_block.py:691` `test_glm_prefill_block`; layer pick `:572-579`; random path `:724-726` |
| `glm-5.3-l7` | DSA, shared indexer + MoE | 256 / 8 | 8 / 16 | router score bias | injected picks + 204,800 prefix | `tt/tt_prefill_transformer.py:600-616`; `tt/tt_prefill_runtime.py:2448,2538` (`prefill_chunk(indexer_indices=)`) |
| `kimi-k3.1-l1` | KDA linear + LatentMoE | 896 / 16 | 28 / 56 | router score bias | none | `tests/kimi_k3/synthetic.py:117-161` (`synthetic_moe_weights`, `use_synthetic_moe`), `:221` (`build_stack`) |
| `kimi-k3.1-l3` | Gated DSA + LatentMoE | 896 / 16 | 28 / 56 | router score bias | crafted inputs + 256,000 prefix | as Kimi-K3.1-L1; layer 3 alone as in `tests/kimi_k3/test_kimi_k3_1_dsa_block.py` (docstring) |

- No test on main runs attention + MoE block, single layer, random init, for all 4 layers. The new pytest file builds
  each layer from the pieces above.
- `test_glm_prefill_block` builds `TtPrefillBlock(..., moe_impl="ttmoe")` (`models/demos/deepseek_v3_d_p/tests/test_prefill_block.py:364`). The
  GLM-5.3 adapter runs the MoE block (`models/demos/deepseek_v3_d_p/tt/runners/adapters/glm_5_3.py:61`). The new test uses the MoE block.
  `test_glm_prefill_block` also loads real weights when a checkpoint is on the host (`:708-711`); the new test forces random.
- GLM-5.3-L7 has no single-layer test on main: a stack starting on a shared layer asserts it gets seed indices
  (`models/demos/deepseek_v3_d_p/tt/tt_prefill_transformer.py:602-605`).
- Kimi-K3.1 CI ids `k31-l1-moe-1044480`, `k31-l3-dsa-1044480` (`tests/pipeline_reorg/blaze_models_prefill_tests.yaml:303,305`)
  are component cases of `models/demos/deepseek_v3_d_p/tests/long_context_accuracy/test_long_context_accuracy.py`: MoE block only, or DSA only, real
  weights, FP64 golden (`models/demos/deepseek_v3_d_p/tests/long_context_accuracy/kimi_k3_1/cases.py:3-5,58-116`). Reused for the 4x4 launch pattern,
  not the test body.
- Kimi-K3.1 random LatentMoE: one chip's routed experts repeated on every chip (~59 GB host otherwise); router rows
  all distinct (`models/demos/deepseek_v3_d_p/tests/kimi_k3/synthetic.py:121-144`).
- MoE block random-weight cases for both models: `models/demos/deepseek_v3_d_p/tests/moe_block/test_moe_block_models.py:125-160`; accuracy `:351`,
  determinism `:379`.

## 3. Load patterns

One pattern per run, for every selected step. CLI `--load average|hot-chip|hot-ubb`, `--hot-chip R,C`, `--hot-ubb U`.

### 3.1 MoE control: router score bias

- The MoE head adds an `[E]` fp32 bias to every score before top-k; routing weights use the unbiased score
  (`models/demos/deepseek_v3_d_p/tt/moe_block/moe_block_ffn.py:483-492`).
- Random init gives the block a state dict: `host_sd` is set when it holds `routed_expert_weights`
  (`models/demos/deepseek_v3_d_p/tt/moe_block/moe_block_ffn.py:234-237`). The bias then comes from `state_dict["gate_weights"]["e_score_correction_bias"]`
  (`:463-470`, used at `:531-535`). The adapter's `moe_block_nonrouted_weights` is not called on this path (`:509,532`).
  So the test overrides the state-dict entry before the first MoE head build (C2).
- Both random generators already carry a small bias, `0.01 * randn` (`models/demos/deepseek_v3_d_p/tt/moe/init_helpers.py:722`;
  `models/demos/deepseek_v3_d_p/tests/glm_synthetic_weights.py:48,89`). Every pattern overwrites it.

| Pattern | Bias vector | Router weight | Hidden-state input |
|---|---|---|---|
| `average` | zeros | seeded random (`load.seed`) | natural/random init |
| `hot-chip` | `load.hot_bias` (2.0) on the hot chip's experts, 0 elsewhere | seeded random | crafted where the indexer is steered, else natural/random init |
| `hot-ubb` | `load.hot_bias` (2.0) on all experts of the 8 chips of UBB `U`, 0 elsewhere | seeded random | same |

- Why 2.0: exact in bf16 and fp32; above the measured minimum B* (< 1); B >= 16 bends picks inside the hot set
  (`models/demos/deepseek_v3_d_p/scripts/routing_bias_experiment/README.md:84-123,170-177 @ aa62611c170`).

### 3.2 Expert-to-chip placement (C1)

This tier uses random init (state-dict path, `host_sd`). Rule: block chip `n = e // epc`; block coord
`(n // TP, n % TP)`; mesh coord = block coord when `sp_axis` = 0, transposed when `sp_axis` = 1.

| Stage | `sp_axis` | TP | Expert `e` sits on mesh | Order |
|---|---|---|---|---|
| 8x4 | 0 (SP on axis 0, default) | 4 mesh cols | `(n // 4, n % 4)` | row-major |
| 4x4 tray half [LINE, RING] | 1 (SP on the axis-1 ring) | 4 mesh rows | `(n % 4, n // 4)` | column-major |

- Weights: `models/demos/deepseek_v3_d_p/tt/moe_block/moe_block_ffn.py:234-237,430-448`; `models/demos/deepseek_v3_d_p/tt/moe_block/moe_block.py:382-390` (`to_mesh_order`).
- Dispatch (paths under `ttnn/cpp/ttnn/operations/experimental/moe_block/`): `moe_head/device/head_router_program.cpp:485-491`
  (`expert / experts_per_chip`); `common/mesh_routing.hpp` `index()`/`coord()`; `common/mesh_routing.cpp:49-62`
  (`of_mesh`, mesh coord transposed); 4x4 tray half = `sp_axis` 1 per `ttnn/cpp/ttnn/operations/experimental/moe_block/common/moe_block_config.hpp:97-99`
  (the test sets it: section 4). Weights and dispatch use the same map.
- Not used here: the checkpoint / cache path (`host_weights` + `block_order_perm`, `models/demos/deepseek_v3_d_p/tt/moe_block/moe_block_ffn.py:147-171`)
  permutes to TtMoe's column-major map (`models/demos/deepseek_v3_d_p/tt/moe/init_helpers.py:108-137`). That is the deck's
  "device_idx = e // epc, column-major".
- The runner logs `sp_axis` and the rule per run: `status.json` `load.placement`, e.g.
  `"e//epc -> mesh (n//4, n%4), sp_axis 0"`.
- Milestone 5 confirms the placement on device from per-chip counts before any other pattern runs (Q10).

### 3.3 UBB numbering

- `u = (row // 4) + (R // 4) * (col // 2)` on the stage mesh (`models/demos/deepseek_v3_d_p/scripts/routing_bias_experiment/routing_bias.py:198-223 @ aa62611c170`).
- 8x4: U0 rows 0-3 cols 0-1, U1 rows 4-7 cols 0-1, U2 rows 0-3 cols 2-3, U3 rows 4-7 cols 2-3. 4x4: U0 cols 0-1, U1 cols 2-3.
- Physical tray is never assumed. U0 is tray 1 on 8x4 only (graph descriptor pins mesh (0,0) to tray 1 ASIC 1).
  Trays 2 and 3 swap per galaxy. The runner logs mesh coord -> dev bdf tray asic asic_id per chip.

### 3.4 Hot experts per pattern and stage

| Stage (placement) | Pattern | GLM-5.3 (epc 8 / 16) | Kimi-K3.1 (epc 28 / 56) |
|---|---|---|---|
| 8x4 (row-major, `sp_axis` 0) | hot-chip (0,0) | 0-7 | 0-27 |
| 8x4 | hot-chip (r,c) | `8n..8n+7`, `n = 4r+c` | `28n..28n+27`, `n = 4r+c` |
| 8x4 | hot-ubb U0 | 0-15, 32-47, 64-79, 96-111 | 0-55, 112-167, 224-279, 336-391 |
| 8x4 | hot-ubb U1 | 128-143, 160-175, 192-207, 224-239 | 448-503, 560-615, 672-727, 784-839 |
| 8x4 | hot-ubb U2 | 16-31, 48-63, 80-95, 112-127 | 56-111, 168-223, 280-335, 392-447 |
| 8x4 | hot-ubb U3 | 144-159, 176-191, 208-223, 240-255 | 504-559, 616-671, 728-783, 840-895 |
| 4x4 (column-major, `sp_axis` 1) | hot-chip (0,0) | 0-15 | 0-55 |
| 4x4 | hot-chip (r,c) | `16n..16n+15`, `n = 4c+r` | `56n..56n+55`, `n = 4c+r` |
| 4x4 | hot-ubb U0 | 0-127 | 0-447 |
| 4x4 | hot-ubb U1 | 128-255 | 448-895 |

- Unit tests pin every row.

### 3.5 Expected per-chip load (MoE token rows per chunk, busiest chip)

| Stage, chunk | Pattern | GLM-5.3 | Kimi-K3.1 |
|---|---|---|---|
| 8x4, 5120 | average / hot-ubb / hot-chip | ~1,366 (1.07x mean) / 5,209 (4.1x) / 40,960 (32x) | ~2,716 (1.06x) / 10,441 (4.1x) / 81,920 (32x) |
| 4x4, 2560 | average / hot-ubb / hot-chip | ~1,377 / 2,685 / 20,480 | ~2,688 / 5,236 / 40,960 |

- Seed-dependent, CPU estimate: deck slides GLM-5.3-L6 and Kimi-K3.1-L1, from `models/demos/deepseek_v3_d_p/scripts/routing_bias_experiment/results.txt @ aa62611c170`.
  Shares do not depend on placement; which experts are hot does.
- GLM-5.3 8x4 hot-chip: each hot expert takes 5,120 of 5,120 rows = capacity `max(chunk, 256)` (`models/demos/deepseek_v3_d_p/tt/moe_block/moe_block_ffn.py:278`).

### 3.6 Indexer treatment per test and pattern

| Test | average | hot-chip (r,c) | hot-ubb U |
|---|---|---|---|
| GLM-5.3-L6 | natural/random init inputs | crafted hidden states: keys +u on (r,c)'s KV, -u elsewhere | crafted: all picks from KV on the 8 chips of U (to verify) |
| GLM-5.3-L7 | injected picks spread evenly | injected: all 2,048 picks from KV on (r,c) | injected: all picks from KV on the 8 chips of U |
| Kimi-K3.1-L1 | none | none | none |
| Kimi-K3.1-L3 | natural/random init inputs | crafted, as GLM-5.3-L6 | crafted, as GLM-5.3-L6 (to verify) |

- Hot-ubb steers both MoE and indexer. "To verify": hot-ubb steering of crafted inputs is not in the CPU POC.
- KV placement differs from expert placement: the chip at SP position `s`, TP position `t` holds KV stripe
  `s*TP + t` of each chunk (`models/demos/deepseek_v3_d_p/scripts/indexer_inject_poc/layout.py:6-8 @ 75c1b4524a1`).
  8x4 (`sp_axis` 0): mesh `(r,c)` -> stripe `r*4 + c`. 4x4 (`sp_axis` 1, SP = mesh col, TP = mesh row): stripe
  `c*4 + r` (to verify on device).
- Injected picks: `models/demos/deepseek_v3_d_p/scripts/indexer_inject_poc/patterns.py:21,53` (`water_fill`, `make_selection`); device tensor
  `models/demos/deepseek_v3_d_p/scripts/indexer_inject_poc/tt_glue.py:22-81` @ `75c1b4524a1`. Kimi-K3.1 raises on seeded indices (`models/demos/deepseek_v3_d_p/tt/kimi_k3/transformer.py:785-786`).
- Crafted inputs: `models/demos/deepseek_v3_d_p/scripts/indexer_steer_poc/steer.py:172` (`Steer`), `:249` (`hot_signs`) @ `75c1b4524a1`. CPU only,
  hot-chip only: 100% of picks on the hot chip, 8x4 and 4x4. Hot-ubb steering is not in the POC.

### 3.7 Prefix

| Test key | Indexer picks drive KV dispatch from chunk start | Source | `tests.<key>.prefix_tokens` |
|---|---|---|---|
| `glm-5.3-l6`, `glm-5.3-l7` | 168,960 (`165 x 1024`) | `models/demos/deepseek_v3_d_p/reference/glm_5_3_config.py:143` | 204,800 (= 200 x 1,024, the POC's "200k") = 40 x 5,120 = 80 x 2,560 |
| `kimi-k3.1-l3` | 256,000 | `models/demos/deepseek_v3_d_p/reference/kimi_k3_1_config.py:61` | 256,000 = 50 x 5,120 = 100 x 2,560 |
| `kimi-k3.1-l1` | no indexer | - | absent |

- Synthesized, seeded random KV prefix; the chunk runs at start position `prefix_tokens`; no prefill of the prefix.
  Pattern: `models/demos/deepseek_v3_d_p/tests/test_mla.py:414` (random `kv_prior`) and preload `:473-487`.
- GLM-5.3 204,800 is a plan decision (above the 168,960 cutoff, chunk-aligned on both stages); Q3 keeps it open.
- Hot patterns also write the prefix's index-K rows with the +u / -u marker by owning chip (unverified on device).
- Containment needs >= 2,048 keys on the hot chip: 8x4 prefix >= 65,536, 4x4 >= 32,768. The dispatch cutoffs bind first.
- Cache capacity: a multiple of 8,192 and of the chunk (`models/demos/deepseek_v3_d_p/tests/kimi_k3/test_kimi_k3_1_dsa_block.py` docstring):
  256,000 + 5,120 -> 286,720; 204,800 + 5,120 -> 245,760 (DRAM fit unverified).
- Alternative (Q3): lower `sparse_kv_full_layers_from` in a test config: no prefix, not the production cutoff.

## 4. Stages

| `--stage` | Chips | Mesh | Chunk | How |
|---|---|---|---|---|
| `8x4` (default) | 32 | 8x4, SP 8 x TP 4, `sp_axis` 0 | 5,120 | full galaxy |
| `4x4 --half top\|bottom` (default top) | 16 | [LINE, RING] 4x4, SP 4 x TP 4, `sp_axis` 1 | 2,560 | `TT_VISIBLE_DEVICES` + 4x4 graph descriptor, as `models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh:29-48` |

- Half -> devices per host: `models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py --layout 4x4` writes
  `models/demos/common/prefill/runners/topology_configuration/pipeline_prefill_request_intragalaxy_2rank_4x4.<host>.yaml`
  on an idle galaxy; the runner generates it first if absent (`models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh:37-39`). top = rank 0 = 8x4
  mesh rows 0-3, bottom = rank 1 = rows 4-7. Mesh row order inside the bottom half is set by the topology mapper, not by the list order: read it from the chip map (`models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py:20-22,134`; `models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh:29-33`).
- Binding generation is device work: device runs only, after the reset, before the first 4x4 step. `--co` with a
  missing binding: that test's collect step FAIL (reason `no 4x4 binding`), no device opened. The file is written
  into the checkout.
- `TT_VISIBLE_DEVICES` = the integer device ids of rank 0 (top) / rank 1 (bottom) from that yaml, read as
  `models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh:41-47`. `TT_MESH_GRAPH_DESC_PATH` =
  `models/demos/common/prefill/runners/topology_configuration/single_4x4_sp1_mgd.textproto` (`:48`). The runner sets
  both itself and launches pytest (no shell script). The join to hardware is on BDF from the step's chip-map line.
- The test sets `MoEBlockFfnOptions(sp_axis=1)` explicitly for 4x4 and logs it. Default is 0
  (`models/demos/deepseek_v3_d_p/tt/moe_block/moe_block_ffn.py:103`). 4x4 tray half = `sp_axis` 1 per `ttnn/cpp/ttnn/operations/experimental/moe_block/common/moe_block_config.hpp:97-99`
  (section 3.2) and the MGD name `single_4x4_sp1_mgd`. The `models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh:7` header comment "SP on axis 0" is stale.
- `chips[]` = host snapshot; not 32 -> exit 2 before any device work. Step chip map = 32 (8x4) or 16 (4x4); other
  counts: stop and flag.
- Mesh (0,0) is pinned to tray 1 ASIC 1 on 8x4 only (graph descriptor). On 4x4 the physical chip at mesh (0,0) is
  read from the run. In-process device ids are 0-15 over the narrowed set.
- 4x4 halves per-expert load on a hot chip: GLM-5.3-L6 busiest hot expert 5,120 of 5,120 (8x4) vs 1,336 of 2,560.

## 5. Pass criteria

| Check | smoke | soak | Config key |
|---|---|---|---|
| Length | iterate until `duration_s` 300 | iterate until `duration_s` 3600 | `modes.<mode>.duration_s` |
| Step bound | `timeout_s` 1200 | `timeout_s` 4800 | `modes.<mode>.timeout_s` |
| Progress line | - | every `progress_s` 600 | `modes.soak.progress_s` |
| Hang | dispatch timeout -> tt-triage CSV | same | `hang_secs` (300) |
| PCC vs CPU reference | iteration 0, >= 0.99 | iteration 0, >= 0.99 | `thresholds.pcc_min` |
| Determinism | every iteration bit-exact vs iteration 0; at least `determinism_reps` (3) iterations after iteration 0 | every iteration bit-exact vs iteration 0 | `modes.smoke.determinism_reps` |
| Load, hot | iteration 0: MoE share and indexer share (if steered) >= 0.99 | iteration 0 and last | `thresholds.hot_share_min` |
| Load, average | iteration 0: busiest chip max/mean <= 1.5 | iteration 0 and last | `thresholds.avg_max_over_mean` |

- Clocks: `duration_s` counts from the start of iteration 0 (setup and prefix load excluded); `timeout_s` counts
  from pytest launch (reset excluded).
- `determinism_reps` = minimum number of iterations after iteration 0, run even if `duration_s` has elapsed.
- Average-load indexer (GLM-5.3-L6, Kimi-K3.1-L3: natural/random init inputs; GLM-5.3-L7: injected picks spread
  evenly): per-chip pick max/min is printed and stored as info only (`idx_max_over_min`). No threshold; never changes the verdict.
- Achieved MoE load: `block.last_head.counts`, per-expert counts per device (`models/demos/deepseek_v3_d_p/tt/moe_block/moe_block.py:341`;
  `ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/moe_head.hpp:49-57`); per-chip sum as
  `models/demos/deepseek_v3_d_p/tests/kimi_k3/test_k31_prefill_packed.py:629-634`. That reader runs eager; after a trace replay it is unverified.
- Achieved indexer load: the device's own top-k indices mapped to KV owner chips (`models/demos/deepseek_v3_d_p/scripts/indexer_inject_poc/patterns.py` `per_chip_counts`
  @ `75c1b4524a1`). For GLM-5.3-L6 / Kimi-K3.1-L3 the read-back path for the device indices is unverified.
- Determinism compared on device, one scalar per chip read back, as `models/demos/deepseek_v3_d_p/tests/moe_block/test_moe_block_models.py:379`
  (DeterminismMarker) and `models/demos/deepseek_v3_d_p/tests/test_mla.py:301` (`--mla-determinism-reps`).
- `avg_max_over_mean` 1.5 covers the CPU worst case 1.48 with outlier-heavy inputs (`models/demos/deepseek_v3_d_p/scripts/routing_bias_experiment/README.md:144-154 @ aa62611c170`).

| Verdict | Rule |
|---|---|
| PASS | ran to `duration_s`, no hang, PCC >= `pcc_min`, bit-exact, achieved load on target |
| WARN | clean (no hang, PCC ok, bit-exact) but achieved load misses target. Nothing else is WARN |
| FAIL | PCC < `pcc_min`; non-bit-exact output; exception; collect failure; `timeout_s` hit before `duration_s`; dispatch timeout with empty or missing triage CSV (reason `timeout, no triage data`) |
| HANG | dispatch timeout with a non-empty triage CSV only |

- Collect gate failure: that test's `<test>:collect` step FAIL (reason `collect failure`); that test's device steps
  SKIP (reason `collect failed`); other tests' steps still run; exit 1.
- Exit: 0 all selected steps PASS/WARN; 1 any FAIL or HANG; 2 config/usage error, chip snapshot failure or
  `chips[]` != 32 (as `tests/didt/didt_runner.py:94-118`, `tests/didt/runner/steps.py:1181`). A FAIL/HANG never
  stops other steps.

## 6. Architecture

```
fdc_model_runner.py            CLI, chip snapshot, run dir, collect gate, reset, per-step pytest launch, exit code
 |-- config.json               shipped defaults; strict loader, all errors at once, before device work
 |-- load_plan.py              CPU only: placement, UBB map, bias vector, hot experts, expected shares, indexer targets
 |-- test_fdc_model_layers.py  4 cases x stage; reads FDC_* env; writes chip map, iteration, PCC, determinism,
 |                             per-chip count lines and load.json into FDC_OUT
 |-- tests/                    unit tests, --noconftest, no ttnn
 '-- imports from tests/didt/runner/ (stdlib only):
       chips.py    snapshot(), by_dev()         sysfs dev bdf tray asic asic_id kmd
       status.py   write()                      atomic status.json (needs load + metrics: C3)
       checks.py   Status                       PENDING RUN PASS WARN FAIL HANG SKIP
       devices.py  triage_hang_devices()        HANG devices[] from the triage CSV (devices.py:142)
       steps.py    HANG_TRIAGE, triage_env(),   tt-triage hook on dispatch timeout; step env
                   base_env(), DROPPED_ENV      (steps.py:59-62,195-218,226-238)
```

CLI:

```
python models/demos/deepseek_v3_d_p/scripts/fdc_model_tier/fdc_model_runner.py \
  [--config PATH] [--mode collect|smoke|soak] [--only KEYS] [--skip KEYS] [--list] [--co] \
  [--load average|hot-chip|hot-ubb] [--hot-chip R,C] [--hot-ubb U] [--stage 8x4|4x4] [--half top|bottom] [--out DIR]
```

- `--mode` selects that mode's 4 steps (default `smoke`); `--skip` leaves keys out. `--co` = `--mode collect`: chip
  snapshot (exit 2 on failure), no device opened. `--out` = run-dir parent (default `generated/fdc_model/`).
- `--only`: comma-separated exact step keys; overrides `--mode`; keys of different modes may be mixed. Top-level
  `status.json` `mode` = the `--mode` value, or `custom` when `--only` spans more than one mode. Unknown keys in
  `--only`/`--skip` -> exit 2 (as `tests/didt/didt_runner.py:102-105`).
- Flag ranges: 8x4 `--hot-chip R,C` R 0-7, C 0-3, `--hot-ubb` 0-3; 4x4 R 0-3, C 0-3, U 0-1. Out of range, or
  `--hot-chip`/`--hot-ubb` not matching `--load` -> exit 2.
- No args: collect gate, then 4 smoke steps, average load, 8x4.
- Runner -> pytest: exact node id from `config.json` `tests.<key>.id`, no `-k`/`-m`; env `FDC_MODE FDC_DURATION_S
  FDC_DETERMINISM_REPS FDC_PROGRESS_S FDC_LOAD FDC_HOT_CHIP FDC_HOT_UBB FDC_HOT_BIAS FDC_SEED FDC_STAGE
  FDC_PREFIX_TOKENS FDC_INDEXER FDC_OUT` (`FDC_OUT` = step dir).
- Metal env set by the runner: `TT_METAL_OPERATION_TIMEOUT_SECONDS` (= `hang_secs`) and
  `TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE` (tt-triage hook), from `triage_env` (`tests/didt/runner/steps.py:226-238`):
  this is how `hang_secs` takes effect. On 4x4 also `TT_VISIBLE_DEVICES` and `TT_MESH_GRAPH_DESC_PATH` (section 4).
- Step env starts from `base_env()`, which drops `DROPPED_ENV` from the caller's env (`tests/didt/runner/steps.py:195-204`):
  `TT_VISIBLE_DEVICES TT_METAL_VISIBLE_DEVICES TT_MESH_GRAPH_DESC_PATH TT_MM_THROTTLE_PERF
  TT_METAL_OPERATION_TIMEOUT_SECONDS TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE DIDT_DEVICE_ID DIDT_MIN_LOOP_SECONDS`.
  A caller's values never reach a step; the runner sets its own per step.

`config.json` (shipped defaults; ids filled in milestone 4):

```json
{
  "version": 1,
  "stage": "8x4", "half": "top",
  "load": {"pattern": "average", "hot_chip": [0, 0], "hot_ubb": 0, "hot_bias": 2.0, "seed": 1234},
  "hang_secs": 300,
  "reset": {"cmd": "tt-smi -glx_reset_auto", "tries": 3, "timeout_s": 600},
  "modes": {
    "collect": {"timeout_s": 300},
    "smoke":   {"duration_s": 300,  "timeout_s": 1200, "determinism_reps": 3},
    "soak":    {"duration_s": 3600, "timeout_s": 4800, "progress_s": 600}
  },
  "thresholds": {"pcc_min": 0.99, "hot_share_min": 0.99, "avg_max_over_mean": 1.5},
  "tests": {
    "glm-5.3-l6":   {"id": "<node id, TBD>", "indexer": "crafted",  "prefix_tokens": 204800},
    "glm-5.3-l7":   {"id": "<node id, TBD>", "indexer": "injected", "prefix_tokens": 204800},
    "kimi-k3.1-l1": {"id": "<node id, TBD>", "indexer": "none"},
    "kimi-k3.1-l3": {"id": "<node id, TBD>", "indexer": "crafted",  "prefix_tokens": 256000}
  }
}
```

- Fixtures: root `conftest.py:316,567` gives `device_params`, `mesh_device`. `variant` and `config_only`
  (`models/demos/deepseek_v3_d_p/tests/conftest.py:405,869`) do not reach `scripts/`; the test builds its config itself (or the file moves under
  `tests/`: Q11).

| File (repo-relative) | Add / change | What |
|---|---|---|
| `models/demos/deepseek_v3_d_p/scripts/fdc_model_tier/fdc_model_runner.py` | add | CLI as above; flow of `tests/didt/didt_runner.py` |
| `.../fdc_model_tier/config.json` | add | shipped defaults; `tests.<key>.id` filled in milestone 4 |
| `.../fdc_model_tier/load_plan.py` | add | placement, UBB map, bias, hot sets, expected shares; torch + stdlib |
| `.../fdc_model_tier/test_fdc_model_layers.py` | add | random init, bias override, indexer control, prefix, checks |
| `.../fdc_model_tier/tests/test_load_plan.py` | add | pins table 3.4, UBB formula, bias values |
| `.../fdc_model_tier/tests/test_config.py`, `test_runner.py` | add | config errors, step order, verdicts from saved logs |
| `.../fdc_model_tier/{PLAN,RULEBOOK,MOCKUP}.md` | add | this phase |
| `tests/didt/runner/status.py` | change if Q1 = reuse | extra top-level `load`, step `metrics` |
| `tests/didt/runner/CLAUDE.md` | change with status.py | document the new fields |

Invariants kept from `tests/didt/runner/CLAUDE.md`:

- Model code stays under `models/demos/`; `tests/didt/runner/` imports nothing from it.
- Exact node ids; every id passes the collect gate before device work.
- Reset (`config.json` `reset`, as `tests/didt/runner_configs/weekly.json:4-8`, key `timeout` there) before every
  device step.
- HANG only from a non-empty triage CSV; a FAIL/HANG never stops another step.
- A chip is never a number alone; missing identity data is omitted.
- `status.json` rewritten atomically after every change; commands without a shell (pytest, tt-smi only).
- Caller env never reaches a step (`DROPPED_ENV`, above); `TT_VISIBLE_DEVICES` set per step, 4x4 only.

## 7. Run dir, status.json, pages

- One run dir per invocation: `generated/fdc_model/LOG_YYYY_MM_DD_HH_MM_<host>_<commit>/`, UTC. The runner names it
  in UTC explicitly: a deliberate difference from `tests/didt/didt_runner.py:59-66`, which uses the galaxy's local
  clock. `_2` suffix on collision as there.
- Top: `status.json`, `collect_gate.log`. Per device step `<test>_<mode>/` (`:` -> `_`): `pytest.log`, `load.json`
  (requested vs achieved per chip), `crash_triage.csv` on HANG. Collect steps: `<test>_collect/` with `pytest.log`
  (collect output) and `load_plan.json` (plan only, no achieved).

```json
{
 "tool": "fdc_model_runner", "host": "bh-glx-...", "run": "LOG_...", "mode": "smoke", "commit": "1d91c72bf83",
 "run_dir": "generated/fdc_model/LOG_...", "config": {"path": ".../config.json", "sha256": "..."},
 "chips": [{"dev": 0, "bdf": "0000:01:00.0", "tray": 1, "asic": 1, "asic_id": "0x...", "kmd": 0}],
 "load": {"pattern": "hot-chip", "hot_chip": [0, 0], "stage": "8x4", "sp_axis": 0,
          "placement": "e//epc -> mesh (n//4, n%4), sp_axis 0"},
 "current": null,
 "steps": [{"key": "kimi-k3.1-l1:smoke", "status": "PASS", "reason": "", "details": [], "log": "kimi-k3.1-l1_smoke/pytest.log",
   "start": 1797932712.0, "end": 1797933178.0, "devices": [], "fallbacks": [],
   "metrics": {"iterations": 64, "duration_s": 303.6, "pcc": 0.999, "deterministic": true,
               "load_check": {"result": "ok", "moe_hot_share": 1.0, "limit": 0.99}}}]
}
```

- `load`: `pattern`, `hot_chip` or `hot_ubb`, `stage`, `half` (4x4 only), `sp_axis`, `placement`.
- `metrics.load_check`: hot `{result, moe_hot_share, idx_hot_share (steered only), limit}`; average
  `{result, max_over_mean, limit, idx_max_over_min (indexer tests, info only)}`. `result` is `ok` or `miss`.
- `devices[]`: `dev bdf tray asic asic_id kmd` joined from `chips[]`, `hung` always, `mesh [r,c]`; missing = omitted.
- `start`/`end`: epoch seconds. Times printed for people: CET.
- Results matrix: joined over run dirs by host + commit + load + stage; input = LOG folder + dates.
- `build-gwdt-sweep`: no `tool` filter; columns group by key prefix. Its `label()` keeps the text after the first
  `:`, so all four smoke columns read "smoke": add labels for the 12 keys.
- `build-nd-artifact`: keeps `tool: didt_runner` and `nd:*` only; skips fdc runs today. Q8 picks the page.

## 8. Implementation milestones

Builds on the CPU build sandbox only (`./build_metal.sh -c`). Galaxy runs via galaxy-sbatch, `--exclude=bh-glx-110-a01u02`.

1. **Load plan, CPU.** `load_plan.py` + `tests/test_load_plan.py`. Done: passes with `--noconftest`, no ttnn; table 3.4
   reproduced (8x4 row-major via `sp_axis` 0, 4x4 column-major via `sp_axis` 1).
2. **Config.** `config.json` + strict loader + `tests/test_config.py`. Done: every bad key in one pass; exit 2.
3. **Runner skeleton.** CLI, `--list`, `--only`/`--skip`, run dir, chip snapshot (exit 2 on failure), status.json,
   verdicts. Done: unit tests from saved log fixtures for every verdict row in section 5, including the timeout and
   empty-triage FAIL cases.
4. **Pytest file, collect.** 4 cases, exact ids per stage. Done: `fdc_model_runner.py --co` exit 0 on one galaxy;
   snapshot taken, no device opened; `collect_gate.log` and `<test>_collect/load_plan.json` written.
5. **Smoke, hot-chip (0,0), eager, 8x4, one galaxy** (deck "Next"). Order: Kimi-K3.1-L1 (no indexer), GLM-5.3-L6,
   Kimi-K3.1-L3, GLM-5.3-L7 (no prefix yet: milestone 7). Done: per-chip counts put >= 0.99 of rows on mesh (0,0); placement
   (3.2) confirmed from per-chip counts on an off-origin hot chip, e.g. mesh (1,0), and on one 4x4 hot-chip run
   (Q10); PCC and determinism logged; no hang.
6. **Smoke, average and hot-ubb.** Done: 4 tests x 2 patterns; `load.json` written; achieved load within thresholds.
7. **Indexer control.** GLM-5.3-L7 injected picks; GLM-5.3-L6 and Kimi-K3.1-L3 crafted inputs (port of `models/demos/deepseek_v3_d_p/scripts/indexer_steer_poc/steer.py`);
   synthesized prefix. Done: `idx_hot_share` >= `hot_share_min` from the device's indices, hot-chip then hot-ubb;
   smoke still inside `modes.smoke.timeout_s`.
8. **Soak.** One sbatch per test. Done: 4 soak steps PASS or WARN on one healthy galaxy; progress lines every
   `progress_s`; every iteration bit-exact.
9. **4x4.** `--half top`, then `bottom`. Done: chip map 16 chips, BDF join correct, mesh (0,0) identity logged.
10. **Pages.** Done: one page renders a smoke run and a soak run, joined over run dirs by host + commit + load + stage.

## 9. Risks

| Risk | Mitigation |
|---|---|
| Dispatch buffer, combine pool and arena never run with all 5,120 x k rows on one chip (deck limits) | milestone 5 starts with hot-chip; a plan/build error is a test fault, not hardware; `models/demos/deepseek_v3_d_p/tests/moe_block/test_moe_block_models.py:657` (`test_combine_landing_fit`) as reference |
| Bias reaching cached or traced runs not verified (deck limits) | random init, no weight cache entry; bias set before the first head build; trace vs eager is Q4 |
| Crafted-input steering proven on CPU only; hot-ubb steering not at all (deck limits) | milestone 7 measures `idx_hot_share` on device; a miss is WARN, not PASS |
| MoE head cached per layer (`models/demos/deepseek_v3_d_p/tt/moe_block/moe_block_ffn.py:506,554`) | one bias per process; never change the pattern inside a step |
| Kimi-K3.1-L3 prefix cost: 256,000 positions of KV + index-K per run (deck limits) | synthesized prefix, no prefill; lowered cutoff as fallback (Q3) |
| CPU reference over a long prefix: "not worth its time" (`models/demos/deepseek_v3_d_p/tests/test_mla.py:786-787`) | PCC on iteration 0 only; time it in milestone 7; else Q9 |
| Random-init placement follows `sp_axis`; the deck's tables are column-major (checkpoint map) | rule logged per run in `load.placement`; counts check in milestone 5 (Q10) |
| Kimi-K3.1 random experts repeated per chip (`models/demos/deepseek_v3_d_p/tests/kimi_k3/synthetic.py:121-144`) | load and dispatch are real; accept for v1 |
| 4x4 device ids renumbered under `TT_VISIBLE_DEVICES` | join on BDF from the chip-map line, never on dev |
| Wrong `sp_axis` on 4x4: MoE placement and KV stripes wrong | test sets `sp_axis` 1 explicitly (section 4); milestone 5 4x4 hot-chip count check |
| Soak over the partition time limit | one sbatch per soak test, worst case 4,800 s each |

## 10. Open questions

- **Q1** Reuse vs fork of `tests/didt/runner/`: import `chips`, `checks.Status`, `devices`, `steps.triage_env` as is
  and extend `status.py` for `load` + `metrics` (C3), or fork `status.py` into `fdc_model_tier/`? Proposal: reuse, extend.
- **Q2** Thresholds `pcc_min` 0.99, `hot_share_min` 0.99, `avg_max_over_mean` 1.5: keep, or set from milestone 6 data?
- **Q3** Prefix: synthesized seeded random KV prefix at chunk start `prefix_tokens` (Kimi-K3.1-L3 256,000 = its
  cutoff; GLM-5.3-L6 and GLM-5.3-L7 204,800, above the 168,960 cutoff), or lower `sparse_kv_full_layers_from` in a
  test config? Plan: prefix.
- **Q4** Soak traced or eager? Traced is production; per-chip counts are read in eager only today.
- **Q5** Fallback on HANG (e.g. rerun at average load, own folder, step status unchanged)? v1 has none.
- **Q6** Is a sub-torus [RING, RING] 4x4 stage (`models/demos/deepseek_v3_d_p/tests/run_subtorus_4x4_tests.sh`) needed?
- **Q7** hot-chip by mesh coord (v1) or by physical tray/asic (needs the per-galaxy mesh map first)?
- **Q8** Which page renders the model tier: build-gwdt-sweep with labels, or build-nd-artifact taught the new tool?
- **Q9** PCC reference with a long prefix: full CPU reference, or a reference fed the device's indexer picks?
- **Q10** Random-init placement follows `sp_axis` (8x4 row-major, 4x4 column-major). Confirm on device in
  milestone 5 (per-chip counts on an off-origin hot chip, e.g. mesh (1,0), and on 4x4); keep, or reorder the state
  dict to the checkpoint map?
- **Q11** Pytest file in `models/demos/deepseek_v3_d_p/scripts/fdc_model_tier/` (plan) without `models/demos/deepseek_v3_d_p/tests/conftest.py` fixtures, or under
  `models/demos/deepseek_v3_d_p/tests/fdc_model_tier/`?

## 11. Where code differs from the deck and earlier notes

| # | Deck / earlier notes say | Code says @ `1d91c72bf83` | Plan decision |
|---|---|---|---|
| C1 | expert placement `device_idx = e // epc`, column-major | random init: depends on `sp_axis`; 8x4 (`sp_axis` 0) row-major, 4x4 (`sp_axis` 1) column-major (section 3.2). Column-major on all stages is the checkpoint path only | follow code; Q10 |
| C2 | bias via a test adapter overriding `moe_block_nonrouted_weights` | with a state dict the adapter method is not called; bias from `state_dict["gate_weights"]["e_score_correction_bias"]` (`models/demos/deepseek_v3_d_p/tt/moe_block/moe_block_ffn.py:463-470,509,531-535`) | override the state-dict entry before the first MoE head build |
| C3 | status.json top `load`, step `metrics`, written by `tests/didt/runner/status.py` | `status.write` emits only `HEADER_KEYS` + `current` + `steps`; `_step` has fixed keys (`tests/didt/runner/status.py:15,53-67`) | extend status.py (Q1) |
| C4 | CI ids `k31-l1-moe-1044480`, `k31-l3-dsa-1044480` as single-layer reuse | component cases: MoE-only and DSA-only, real weights, FP64 golden (`models/demos/deepseek_v3_d_p/tests/long_context_accuracy/kimi_k3_1/cases.py:3-5,58-116`) | reuse the 4x4 launch only |
