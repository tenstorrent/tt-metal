# Galaxy Field Diagnostic Coverage, model tier: plan

- Workstream: Galaxy Field Diagnostic Coverage, model tier ("FDC model tier").
- Base: tenstorrent/tt-metal main @ `d5fc245c609` (2026-12-24 12:09 CET). Branch `mbezulj/fdc-model-soak`.
- Location: `tests/fdc/model_tier/` (Q11).
- Rule: close to zero changes under `models/`. Main's model code is imported, never edited. POC code that is not on
  main is copied into `tests/fdc/model_tier/`.
- Companion docs: `RULEBOOK.md` (rules), `MOCKUP.md` (example run).
- Status: plan; Q1-Q11 decided (section 10). Nothing here is built.
- Code citations are `path:line @ sha`; sha `1d91c72bf83` unless stated. `(unverified)` = not checked in code.
  At base `d5fc245c609` the cited logic is unchanged (cutoffs, KV stripe, bias path, indexer hooks, `tests/didt/runner/`);
  line numbers moved in 7 cited files (`moe_block_ffn.py` after `:314` by -12, `mla.py`, `tt_prefill_runtime.py`,
  `tt_prefill_transformer.py`, `test_prefill_block.py`, `test_moe_block_models.py`, `glm_5_3_config.py`).
  Paths are repo-relative, except in the section 2 table (prefix in its header).
- Section 11 lists where code differs from the deck and earlier notes. The plan follows the code there.

## 1. Goal and scope

Goal: run one model layer or one pipeline stage of layers on one BH galaxy under a controlled MoE and indexer load,
and name the chip when it hangs, goes non-deterministic or loses accuracy.

| In scope | Out of scope |
|---|---|
| 3 tests: GLM-5.3-L6-L7 (one pipeline stage, layers 6 and 7), Kimi-K3.1-L1, Kimi-K3.1-L3 (single layers) | Tier 0 hardware gates and matmul ND: now in the exabox health check |
| 3 modes per test: collect, smoke (default 300 s), soak (default 3600 s) | Quad (SC4) and multi-galaxy runs |
| 3 load patterns: average (default), hot-chip, hot-ubb | Stages beyond GLM-5.3 layers 6-7; full-model soaks |
| Stages 8x4 (default), 4x4 tray half, 4x4 sub-torus [RING, RING] (Q6) | - |
| Random-init weights, seeded | Checkpoints, TTNN weight caches, Weka |

- Replaces the old "Tier 1" of the gwdt rule book, split into smoke and soak.
- Preconditions (outside this suite): deployment tests and exabox health check PASS on the galaxy.
- The "Model Galaxy Tests v2" spec draft says real weights from the TTNN cache. This tier is random-init only.

## 2. Test matrix

| Test key | Attention + FFN | E / top-k | Experts per chip 8x4 / 4x4 | MoE control | Indexer control | Reuse (under `models/demos/deepseek_v3_d_p/`) |
|---|---|---|---|---|---|---|
| `glm-5.3-l6-l7` | layer 6: DSA, own indexer + MoE; layer 7: DSA, shared indexer (reuses layer 6's top-k) + MoE | 256 / 8 | 8 / 16 | router score bias, both gates | crafted hidden-state inputs into layer 6 + 527,360 prefix | `tt/tt_prefill_transformer.py` `TtPrefillTransformer` (`first_layer_idx` 6, 2 layers, not first rank, not last rank); `tests/glm_synthetic_weights.py` `glm_random_layer_state_dict`, `glm_random_moe_weights` |
| `kimi-k3.1-l1` | KDA linear + LatentMoE | 896 / 16 | 28 / 56 | router score bias | none | `tests/kimi_k3/synthetic.py:117-161` (`synthetic_moe_weights`, `use_synthetic_moe`), `:221` (`build_stack`) |
| `kimi-k3.1-l3` | Gated DSA + LatentMoE | 896 / 16 | 28 / 56 | router score bias | crafted inputs + 527,360 prefix | as Kimi-K3.1-L1; layer 3 alone as in `tests/kimi_k3/test_kimi_k3_1_dsa_block.py` (docstring) |

- No test on main runs attention + MoE block on random init for these layers. The new pytest file builds each case
  from the pieces above.
- `test_glm_prefill_block` builds `TtPrefillBlock(..., moe_impl="ttmoe")` (`models/demos/deepseek_v3_d_p/tests/test_prefill_block.py:364`). The
  GLM-5.3 adapter runs the MoE block (`models/demos/deepseek_v3_d_p/tt/runners/adapters/glm_5_3.py:61`). The new test uses the MoE block.
  `test_glm_prefill_block` also loads real weights when a checkpoint is on the host (`:708-711`); the new test forces random.
- GLM-5.3 layer 7 is a shared indexer layer: a stack starting on it asserts it gets seed indices
  (`models/demos/deepseek_v3_d_p/tt/tt_prefill_transformer.py:602-605`). The test builds layers 6 and 7 as one stage,
  as production builds a stage: layer 7 reuses layer 6's top-k inside the stage.
- GLM-5.3 stage weights: both layers hold one draw of routed + shared experts (`glm_random_layer_state_dict` with
  `experts=`); each layer has its own gate and attention. The hot bias goes on both gates.
- Kimi-K3.1 CI ids `k31-l1-moe-1044480`, `k31-l3-dsa-1044480` (`tests/pipeline_reorg/blaze_models_prefill_tests.yaml:303,305`)
  are component cases of `models/demos/deepseek_v3_d_p/tests/long_context_accuracy/test_long_context_accuracy.py`: MoE block only, or DSA only, real
  weights, FP64 golden (`models/demos/deepseek_v3_d_p/tests/long_context_accuracy/kimi_k3_1/cases.py:3-5,58-116`). Reused for the 4x4 launch pattern,
  not the test body.
- Kimi-K3.1 random LatentMoE: one chip's routed experts repeated on every chip (~59 GB host otherwise); router rows
  all distinct (`models/demos/deepseek_v3_d_p/tests/kimi_k3/synthetic.py:121-144`).
- MoE block random-weight cases for both models: `models/demos/deepseek_v3_d_p/tests/moe_block/test_moe_block_models.py:125-160`; accuracy `:351`,
  determinism `:379`.

## 3. Load patterns

One pattern per run, for every selected step. CLI `--load average|hot-chip|hot-ubb`; hot target by mesh coord
(`--hot-chip R,C`, `--hot-ubb U`) or by physical position (`--hot-asic TRAY,ASIC`, `--hot-tray TRAY`) (Q7).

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
| 4x4 tray half [LINE, RING] | 0 (SP on the axis-0 line, TP on the ring; `runner_utils.SP_AXIS`) | 4 mesh cols | `(n // 4, n % 4)` | row-major, checked on device |
| 4x4 sub-torus [RING, RING] | 0 (as `models/demos/deepseek_v3_d_p/tests/attn_res/model/harness.py:72` @ `d5fc245c609`) | 4 mesh cols | `(n // 4, n % 4)` | row-major, checked on device |

- Weights: `models/demos/deepseek_v3_d_p/tt/moe_block/moe_block_ffn.py:234-237,430-448`; `models/demos/deepseek_v3_d_p/tt/moe_block/moe_block.py:382-390` (`to_mesh_order`).
- Dispatch (paths under `ttnn/cpp/ttnn/operations/experimental/moe_block/`): `moe_head/device/head_router_program.cpp:485-491`
  (`expert / experts_per_chip`); `common/mesh_routing.hpp` `index()`/`coord()`; `common/mesh_routing.cpp:49-62`
  (`of_mesh`, mesh coord transposed when `sp_axis` 1); every prefill stage runs SP on axis 0 (`models/demos/common/prefill/runners/runner_utils.py:149-151`),
  the tray half included; the MoE block's own `sp_axis` 1 option (`moe_block_config.hpp:97-99`) is not the models' stage
  (the test sets it: section 4). Weights and dispatch use the same map.
- Not used here: the checkpoint / cache path (`host_weights` + `block_order_perm`, `models/demos/deepseek_v3_d_p/tt/moe_block/moe_block_ffn.py:147-171`)
  permutes to TtMoe's column-major map (`models/demos/deepseek_v3_d_p/tt/moe/init_helpers.py:108-137`). That is the deck's
  "device_idx = e // epc, column-major".
- The runner logs `sp_axis` and the rule per run: `status.json` `load.placement`, e.g.
  `"e//epc -> mesh (n//4, n%4), sp_axis 0"`.
- Milestone 5 confirms the placement on device from per-chip counts before any other pattern runs (Q10).
  The test keeps the code's placement; no reorder to the checkpoint map.

### 3.3 UBB numbering

- `u = (row // 4) + (R // 4) * (col // 2)` on the stage mesh (`models/demos/deepseek_v3_d_p/scripts/routing_bias_experiment/routing_bias.py:198-223 @ aa62611c170`).
- 8x4: U0 rows 0-3 cols 0-1, U1 rows 4-7 cols 0-1, U2 rows 0-3 cols 2-3, U3 rows 4-7 cols 2-3. 4x4: U0 cols 0-1, U1 cols 2-3.
- Physical tray is never assumed. U0 is tray 1 on 8x4 only (graph descriptor pins mesh (0,0) to tray 1 ASIC 1).
  Trays 2 and 3 swap per galaxy. The runner logs mesh coord -> dev bdf tray asic asic_id per chip.
- Physical pick (Q7): `--hot-asic T,A` = the chip at tray T, ASIC A; `--hot-tray T` = the chips of tray T. The runner
  maps it to mesh coords from the step 0 chip map (section 6) before any test runs, and logs `load.hot_from` (`mesh` or
  `physical`) with the resolved mesh coords. Each test also computes its plan from its own chip map, which must equal
  step 0's. In-process mesh coord -> BDF read: unverified.
- Sub-torus: `TT_VISIBLE_DEVICES` 2,3,6,7,...,30,31 holds part of several trays, so there is no whole UBB.
  `--hot-ubb` is refused there (exit 2); `--hot-tray T` = the sub-torus chips of tray T (count from the chip map).

### 3.4 Hot experts per pattern and stage

| Stage (placement) | Pattern | GLM-5.3 (epc 8 / 16) | Kimi-K3.1 (epc 28 / 56) |
|---|---|---|---|
| 8x4 (row-major, `sp_axis` 0) | hot-chip (0,0) | 0-7 | 0-27 |
| 8x4 | hot-chip (r,c) | `8n..8n+7`, `n = 4r+c` | `28n..28n+27`, `n = 4r+c` |
| 8x4 | hot-ubb U0 | 0-15, 32-47, 64-79, 96-111 | 0-55, 112-167, 224-279, 336-391 |
| 8x4 | hot-ubb U1 | 128-143, 160-175, 192-207, 224-239 | 448-503, 560-615, 672-727, 784-839 |
| 8x4 | hot-ubb U2 | 16-31, 48-63, 80-95, 112-127 | 56-111, 168-223, 280-335, 392-447 |
| 8x4 | hot-ubb U3 | 144-159, 176-191, 208-223, 240-255 | 504-559, 616-671, 728-783, 840-895 |
| 4x4 (row-major, `sp_axis` 0) | hot-chip (0,0) | 0-15 | 0-55 |
| 4x4 | hot-chip (r,c) | `16n..16n+15`, `n = 4r+c` | `56n..56n+55`, `n = 4r+c` |
| 4x4 | hot-ubb U0 | 0-31, 64-95, 128-159, 192-223 | 0-111, 224-335, 448-559, 672-783 |
| 4x4 | hot-ubb U1 | 32-63, 96-127, 160-191, 224-255 | 112-223, 336-447, 560-671, 784-895 |
| 4x4 sub-torus (row-major, `sp_axis` 0) | hot-chip (r,c) | `16n..16n+15`, `n = 4r+c` | `56n..56n+55`, `n = 4r+c` |
| any | `--hot-asic` / `--hot-tray` | experts of the resolved mesh coords, as the rows above | same |

- Unit tests pin every row.

### 3.5 Expected per-chip load (MoE token rows per chunk, busiest chip)

| Stage, chunk | Pattern | GLM-5.3 | Kimi-K3.1 |
|---|---|---|---|
| 8x4, 5120 | average / hot-ubb / hot-chip | ~1,366 (1.07x mean) / 5,209 (4.1x) / 40,960 (32x) | ~2,716 (1.06x) / 10,441 (4.1x) / 81,920 (32x) |
| 4x4, 2560 | average / hot-ubb / hot-chip | ~1,377 / 2,685 / 20,480 | ~2,688 / 5,236 / 40,960 |

- Sub-torus: as 4x4 (16 chips, chunk 2,560) for average and hot-chip.

- Seed-dependent, CPU estimate: deck slides GLM-5.3-L6 and Kimi-K3.1-L1, from `models/demos/deepseek_v3_d_p/scripts/routing_bias_experiment/results.txt @ aa62611c170`.
  Shares do not depend on placement; which experts are hot does.
- GLM-5.3 8x4 hot-chip: each hot expert takes 5,120 of 5,120 rows = capacity `max(chunk, 256)` (`models/demos/deepseek_v3_d_p/tt/moe_block/moe_block_ffn.py:278`).

### 3.6 Indexer treatment per test and pattern

| Test | average | hot-chip (r,c) | hot-ubb U |
|---|---|---|---|
| GLM-5.3-L6-L7 | natural/random init inputs | crafted hidden states into layer 6: keys +u on (r,c)'s KV, -u elsewhere | crafted: all picks from KV on the 8 chips of U (to verify) |
| Kimi-K3.1-L1 | none | none | none |
| Kimi-K3.1-L3 | natural/random init inputs | crafted, as GLM-5.3-L6-L7 | crafted, as GLM-5.3-L6-L7 (to verify) |

- Hot-ubb steers both MoE and indexer. "To verify": hot-ubb steering of crafted inputs is not in the CPU POC.
- GLM-5.3-L6-L7: layer 7 reuses layer 6's top-k, so the crafted rows into layer 6 steer both layers.
- KV placement differs from expert placement: the chip at SP position `s`, TP position `t` holds KV stripe
  `s*TP + t` of each chunk (`models/demos/deepseek_v3_d_p/scripts/indexer_inject_poc/layout.py:6-8 @ 75c1b4524a1`).
  Every stage (`sp_axis` 0): mesh `(r,c)` -> stripe `r*4 + c`.
- Seeded indices are not used: Kimi-K3.1 raises on them (`models/demos/deepseek_v3_d_p/tt/kimi_k3/transformer.py:785-786`);
  GLM-5.3 layer 7 reuses layer 6's top-k.
- Crafted inputs: `models/demos/deepseek_v3_d_p/scripts/indexer_steer_poc/steer.py:172` (`Steer`), `:249` (`hot_signs`) @ `75c1b4524a1`. CPU only,
  hot-chip only: 100% of picks on the hot chip, 8x4 and 4x4. Hot-ubb steering is not in the POC.

### 3.7 Prefix

| Test key | Indexer picks drive KV dispatch from chunk start | Source | `tests.<key>.prefix_tokens` |
|---|---|---|---|
| `glm-5.3-l6-l7` | layer 6: 168,960 (`165 x 1024`); layer 7 (shared): any start | `models/demos/deepseek_v3_d_p/reference/glm_5_3_config.py:143` | 527,360 = 103 x 5,120 = 206 x 2,560 |
| `kimi-k3.1-l3` | 256,000 | `models/demos/deepseek_v3_d_p/reference/kimi_k3_1_config.py:61` | 527,360 = 103 x 5,120 = 206 x 2,560 |
| `kimi-k3.1-l1` | no indexer | - | absent |

- Synthesized, seeded random KV prefix; the chunk runs at start position `prefix_tokens`; no prefill of the prefix.
  Pattern: `models/demos/deepseek_v3_d_p/tests/test_mla.py:414` (random `kv_prior`) and preload `:473-487`.
- Decided (Q3): one prefix for all indexer tests, about half the 1,048,576 context (`glm_5_3_config.py:61`,
  `kimi_k3_config.py:107`). Production cutoffs, no `sparse_kv_full_layers_from` override: every indexer layer
  dispatches (GLM-5.3 layer 6 from 168,960, layer 7 from any start, Kimi-K3.1-L3 from 256,000).
- Hot patterns also write the prefix's index-K rows with the +u / -u marker by owning chip (unverified on device).
- Containment needs >= 2,048 keys on the hot chip: 8x4 prefix >= 65,536, 4x4 >= 32,768. The dispatch cutoffs bind first.
- Cache capacity `kv_cache_rows` = MLA `max_seq_len` = 532,480 = 13 x 40,960, all stages.
  40,960 = lcm of 5,120 and 2,560 (chips x stripe, 8x4 / 4x4), 8,192
  (`models/demos/deepseek_v3_d_p/tests/kimi_k3/test_kimi_k3_1_dsa_block.py` docstring) and 512 (`kPlanChunkRows`).
  Holds prefix + chunk: 8x4 527,360 + 5,120 = 532,480; 4x4 527,360 + 2,560 = 529,920.
- Dispatch support for 532,480 rows, from code (`is_sparse_kv_dispatch_supported`,
  `ttnn/cpp/ttnn/operations/experimental/sparse_kv_dispatch/dispatch/sparse_kv_dispatch.cpp` @ `9618e753a0b`):
  stripe = chunk / SP / TP = 160 on both stages (`models/demos/deepseek_v3_d_p/tt/mla/mla.py:848,1070` @ `9618e753a0b`).

  | check | rule | 8x4 / 4x4 |
  |---|---|---|
  | rows limit | <= 2^22 (`kMaxRows`) | pass |
  | rows multiple | of chips x stripe: 5,120 / 2,560 | pass |
  | plan chunks | of 512; <= 16,384 x grid cores | pass |
  | plan word ranks | <= 65,536 | 640 / 640 |
  | links, mesh, routes | independent of rows | as today |

  Code reading only; milestone 7 confirms on device.
- Cache size, one layer: (576 KV + 128 index-K) values x 532,480 rows, ~0.75 GB bf16 before sharding.
- Accepted: per-iteration time grows with the prefix (the indexer scores every prefix key).

## 4. Stages

| `--stage` | Chips | Mesh | Chunk | How |
|---|---|---|---|---|
| `8x4` (default) | 32 | 8x4, SP 8 x TP 4, `sp_axis` 0 | 5,120 | full galaxy |
| `4x4 --half top\|bottom` (default top) | 16 | [LINE, RING] 4x4, SP 4 x TP 4, `sp_axis` 0, fabric TorusX | 2,560 | `TT_VISIBLE_DEVICES` + 4x4 graph descriptor, as `models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh:29-48` |
| `4x4-subtorus` (Q6) | 16 | [RING, RING] 4x4, SP 4 x TP 4, `sp_axis` 0 | 2,560 | `SUBTORUS_4X4_ENV` (`models/demos/deepseek_v3_d_p/tests/attn_res/model/harness.py:58-65` @ `d5fc245c609`): `TT_VISIBLE_DEVICES` 2,3,6,7,...,30,31 + `single_bh_galaxy_subtorus_xy4_graph_descriptor.textproto`; the runner holds a copy (`harness.py` imports ttnn), `tests/test_runner.py` fails on drift |

- Half -> devices per host: `models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py --layout 4x4` writes
  `models/demos/common/prefill/runners/topology_configuration/pipeline_prefill_request_intragalaxy_2rank_4x4.<host>.yaml`
  on an idle galaxy (`models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh:37-39`). The runner passes `--out <run dir>`, so no file
  under `models/` is written. top = rank 0 = 8x4
  mesh rows 0-3, bottom = rank 1 = rows 4-7. Mesh row order inside the bottom half is set by the topology mapper, not by the list order: read it from the chip map (`models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py:20-22,134`; `models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh:29-33`).
- Binding generation is device work: device runs only, after the reset, before the first 4x4 step; a missing
  half in it FAILs that step (`no 4x4 binding ...`). Collect needs no binding (ids do not depend on it). Sub-torus
  needs no binding (fixed device list).
- `TT_VISIBLE_DEVICES` = the integer device ids of rank 0 (top) / rank 1 (bottom) from that yaml, read as
  `models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh:41-47`. `TT_MESH_GRAPH_DESC_PATH` =
  `models/demos/common/prefill/runners/topology_configuration/single_4x4_sp1_mgd.textproto` (`:48`). The runner sets
  both itself and launches pytest (no shell script). The join to hardware is on BDF from the step's chip-map line.
- The tray half runs SP on axis 0 like every stage (`runner_utils.SP_AXIS`); the MGD's own comment says so. The test
  opens it with `FABRIC_2D_TORUS_X` (only the 4-wide X ring survives in a half).
- `chips[]` = host snapshot; not 32 -> exit 2 before any device work. Step chip map = 32 (8x4) or 16 (4x4); other
  counts: stop and flag.
- Mesh (0,0) is pinned to tray 1 ASIC 1 on 8x4 only (graph descriptor). On 4x4 the physical chip at mesh (0,0) is
  read from the run. In-process device ids are 0-15 over the narrowed set (tray half and sub-torus).
- 4x4 halves per-expert load on a hot chip: GLM-5.3 busiest hot expert 5,120 of 5,120 (8x4) vs 1,336 of 2,560.

## 5. Pass criteria

| Check | smoke | soak | Config key |
|---|---|---|---|
| Length | iterate until `duration_s` 300 | iterate until `duration_s` 3600 | `modes.<mode>.duration_s` |
| Step bound | `timeout_s` 1200 | `timeout_s` 4800 | `modes.<mode>.timeout_s` |
| Progress line | - | every `progress_s` 600 | `modes.soak.progress_s` |
| Hang | dispatch timeout -> tt-triage CSV | same | `hang_secs` (300) |
| PCC vs host reference | optional, only where a host reference exists (`kimi-k3.1-l1` today): iteration 0, >= 0.965 | same | `thresholds.pcc_min` |
| Determinism | every iteration bit-exact vs iteration 0; at least `determinism_reps` (3) iterations after iteration 0 | every iteration bit-exact vs iteration 0 | `modes.smoke.determinism_reps` |
| Load, hot | iteration 0: MoE share and indexer share (if steered) >= 0.99 | iteration 0 and last | `thresholds.hot_share_min` |
| Load, average | iteration 0: busiest chip max/mean <= 1.5 | iteration 0 and last | `thresholds.avg_max_over_mean` |

- Determinism is the correctness gate: new machines have no host reference. Every forward run (trace replay)
  is bit-exact vs forward run 0 on the same machine, as gwdt `with_determinism`. No pcc line = no PCC check.
- No CPU reference with a prefix (Q9): the indexer tests check correctness as bit-exact output over consecutive
  device iterations only.
- Traced (Q4), as production (`tt_prefill_runtime.py`):
  - A `SubDeviceTraceController` (`models/demos/deepseek_v3_d_p/utils/sub_device_trace.py`) is set on the model before
    the eager passes.
  - Two eager forwards (warm-up, then one that compiles the KV dispatch planner's replay program), then capture
    through the controller.
  - Sparse-MLA overlap at the model default (`auto`). The capture splits into segments at each sub-device manager
    load and clear; the test prints `FDC note trace_segments=<n>`.
  - The forward gets device metadata only: `ChunkMetadata` slot, start, end; `actual_start` / `actual_end` None.
  - Replays: `controller.replay(sync=False)` back to back, the last one synced.
  - Iteration 0 is the first replay. The eager passes are not iterations.
  - Not as production: no per-layer acks; no next-chunk metadata rewrite (the chunk stays fixed, so iteration 0 stays
    the reference); Kimi-K3.1 runs one layer; two eager passes before capture.
- Clocks: `duration_s` counts from the start of iteration 0 (setup, prefix load, warm-up and capture excluded);
  `timeout_s` counts from pytest launch (reset excluded).
- `determinism_reps` = minimum number of iterations after iteration 0, run even if `duration_s` has elapsed.
- Average-load indexer (GLM-5.3-L6-L7, Kimi-K3.1-L3: natural/random init inputs): per-chip pick max/min is printed
  and stored as info only (`idx_max_over_min`). No threshold; never changes the verdict.
- Achieved MoE load: `block.last_head.counts`, per-expert counts per device (`models/demos/deepseek_v3_d_p/tt/moe_block/moe_block.py:341`;
  `ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/moe_head.hpp:49-57`); per-chip sum as
  `models/demos/deepseek_v3_d_p/tests/kimi_k3/test_k31_prefill_packed.py:629-634`. The planner rewrites `counts` every call
  (`ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/README.md:22,61` @ `d5fc245c609`). Readers on main run eager;
  milestone 5 checks the read after a replay against the warm-up's counts. GLM-5.3-L6-L7: the counts are the MoE
  block's last call, layer 7.
- Achieved indexer load: the device's own top-k indices mapped to KV owner chips (`models/demos/deepseek_v3_d_p/scripts/indexer_inject_poc/patterns.py` `per_chip_counts`
  @ `75c1b4524a1`). GLM-5.3-L6-L7: layer 6's top-k (`last_indexer_indices`). For GLM-5.3-L6-L7 / Kimi-K3.1-L3 the
  read-back path for the device indices is unverified.
- Determinism compared on device, one scalar per chip read back, as `models/demos/deepseek_v3_d_p/tests/moe_block/test_moe_block_models.py:379`
  (DeterminismMarker) and `models/demos/deepseek_v3_d_p/tests/test_mla.py:301` (`--mla-determinism-reps`).
- `avg_max_over_mean` 1.5 covers the CPU worst case 1.48 with outlier-heavy inputs (`models/demos/deepseek_v3_d_p/scripts/routing_bias_experiment/README.md:144-154 @ aa62611c170`).

| Verdict | Rule |
|---|---|
| PASS | ran to `duration_s`, no hang, PCC >= `pcc_min` where logged, bit-exact, achieved load on target |
| WARN | clean (no hang, PCC ok where checked, bit-exact) but achieved load misses target. Nothing else is WARN |
| FAIL | PCC < `pcc_min` where logged; non-bit-exact output; exception; collect failure; `timeout_s` hit before `duration_s`; dispatch timeout with empty or missing triage CSV (reason `timeout, no triage data`) |
| HANG | dispatch timeout with a non-empty triage CSV only |

- Collect gate failure: that test's `<test>:collect` step FAIL (reason `collect failure`); that test's device steps
  SKIP (reason `collect failed`); other tests' steps still run; exit 1.
- Exit: 0 all selected steps PASS/WARN; 1 any FAIL or HANG; 2 config/usage error, chip snapshot failure or
  `chips[]` != 32 (as `tests/didt/didt_runner.py:94-118`, `tests/didt/runner/steps.py:1181`). A FAIL/HANG never
  stops other steps.

## 6. Architecture

```
tests/fdc/model_tier/
fdc_model_runner.py            CLI, chip snapshot, run dir, collect gate, reset, per-step pytest launch, exit code
 |-- config.json               shipped defaults; strict loader, all errors at once, before device work
 |-- load_plan.py              CPU only: placement, UBB map, physical pick, bias vector, hot experts, expected
 |                             shares, indexer targets
 |-- status.py                 fork of tests/didt/runner/status.py (Q1): atomic status.json + top `load`,
 |                             step `metrics` (C3)
 |-- verdict.py                section 5 rules applied to the step's log, triage CSV, chip_map.json, load.json
 |-- steer.py                  crafted indexer inputs; copied from indexer_steer_poc @ 75c1b4524a1 (not on main)
 |-- test_fdc_model_layers.py  3 cases x stage; reads FDC_* env; writes chip map, iteration, PCC (kimi-k3.1-l1),
 |                             determinism, per-chip count lines and load.json into FDC_OUT; FDC_MODE=map: chip
 |                             map only
 |-- tests/                    unit tests, --noconftest, no ttnn
 '-- imports from tests/didt/runner/ (stdlib only):
       chips.py    snapshot(), by_dev()         sysfs dev bdf tray asic asic_id kmd
       checks.py   Status                       PENDING RUN PASS WARN FAIL HANG SKIP
       devices.py  triage_hang_devices()        HANG devices[] from the triage CSV (devices.py:142)
       checks.py   classify_pytest(),           pytest summary verdict, collect-only id parsing
                   collected_node_ids()
       steps.py    sh(), triage_env(),          no-shell launch with wall timeout; tt-triage hook on dispatch
                   base_env(), DROPPED_ENV      timeout; step env (steps.py:125-143,195-238)
```

CLI:

```
python tests/fdc/model_tier/fdc_model_runner.py \
  [--config PATH] [--mode collect|smoke|soak] [--only KEYS] [--skip KEYS] [--list] [--co] \
  [--load average|hot-chip|hot-ubb] [--hot-chip R,C | --hot-asic TRAY,ASIC] [--hot-ubb U | --hot-tray TRAY] \
  [--stage 8x4|4x4|4x4-subtorus] [--half top|bottom] [--out DIR]
```

- `--stage 4x4 --half top|bottom`: the runner generates the binding into the run dir (`binding_4x4.yaml`) before the
  first 4x4 step; `--half` without `--stage 4x4` -> exit 2.
- The collect step of every test with a selected step always runs, also under `--skip <test>:collect`: no device
  step starts on an id that does not collect.
- `--mode` selects that mode's 3 steps (default `smoke`); `--skip` leaves keys out. `--co` = `--mode collect`: chip
  snapshot (exit 2 on failure), no device opened. `--out` = run-dir parent (default `generated/fdc_model/`).
- `--only`: comma-separated exact step keys; overrides `--mode`; keys of different modes may be mixed. Top-level
  `status.json` `mode` = the `--mode` value, or `custom` when `--only` spans more than one mode. Unknown keys in
  `--only`/`--skip` -> exit 2 (as `tests/didt/didt_runner.py:102-105`).
- Flag ranges: 8x4 `--hot-chip R,C` R 0-7, C 0-3, `--hot-ubb` 0-3; 4x4 R 0-3, C 0-3, U 0-1; sub-torus no `--hot-ubb`.
  `--hot-asic` TRAY 1-4, ASIC 1-8; `--hot-tray` 1-4. Out of range, a mesh and a physical flag together, a physical
  target not on the stage's chips, or a target flag not matching `--load` -> exit 2. A physical target is checked
  against this host's chip snapshot (sub-torus: the visible 16); step 0 resolves it to mesh coords (below); the test
  also writes them to `load.json` `requested.hot_mesh`.
- No args: collect gate, then step 0, then 3 smoke steps, average load, 8x4.
- Step 0, before the first device step (not with `--co`):
  - Fabric probe (8x4, section 4).
  - Chip map: reset; on 4x4 bind the tray half; run the first selected device test with `FDC_MODE=map`. The test
    opens the mesh, writes `chip_map.json` to `<run dir>/chip_map/` and returns.
  - `status.json` `chip_map`: `{status ok|failed, reason, log, map}`.
  - A physical target (`--hot-asic`, `--hot-tray`) resolves to mesh coords from that map: `load.hot_mesh` is set and
    each test's `load_plan.json` holds the full plan. A mesh target needs no map.
  - Map failed and the target is physical: every device step FAILs `physical hot target not resolved: <reason>`
    without running.
  - After every device step its own `chip_map.json` must equal step 0's (same bdf, tray, asic per mesh coord), else
    the step FAILs `chip map differs from step 0: ...` (added to `details` when the step already FAILed or HUNG).
- Runner -> pytest: exact node id from `config.json` `tests.<key>.id`, no `-k`/`-m`; env `FDC_MODE FDC_DURATION_S
  FDC_DETERMINISM_REPS FDC_PROGRESS_S FDC_LOAD FDC_HOT_CHIP FDC_HOT_UBB FDC_HOT_BIAS FDC_SEED FDC_STAGE
  FDC_PREFIX_TOKENS FDC_KV_CACHE_ROWS FDC_INDEXER FDC_HOT_ASIC FDC_HOT_TRAY FDC_OUT` (`FDC_OUT` = step dir).
- Metal env set by the runner: `TT_METAL_OPERATION_TIMEOUT_SECONDS` (= `hang_secs`) and
  `TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE` (tt-triage hook), from `triage_env` (`tests/didt/runner/steps.py:226-238`):
  this is how `hang_secs` takes effect. On 4x4 and sub-torus also `TT_VISIBLE_DEVICES` and `TT_MESH_GRAPH_DESC_PATH` (section 4).
- Step env starts from `base_env()`, which drops `DROPPED_ENV` from the caller's env (`tests/didt/runner/steps.py:195-204`):
  `TT_VISIBLE_DEVICES TT_METAL_VISIBLE_DEVICES TT_MESH_GRAPH_DESC_PATH TT_MM_THROTTLE_PERF
  TT_METAL_OPERATION_TIMEOUT_SECONDS TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE DIDT_DEVICE_ID DIDT_MIN_LOOP_SECONDS`.
  A caller's values never reach a step; the runner sets its own per step.

Test -> runner contract (`verdict.py`). The test measures and logs; the runner applies every threshold.

| Output | Form |
|---|---|
| `FDC iteration n=<i> elapsed_s=<s>` | after each iteration; elapsed from the start of iteration 0. Iteration 0 = the first replay; every later iteration = `replays` replays back to back, `replays` set so the read-back is at most 10% of an iteration (`FDC replays per_iteration=` line) |
| `FDC pcc value=<pcc>` | `kimi-k3.1-l1` only (no prefix): the MoE block's output in the eager warm-up vs the host MoE reference (`tests/moe_block/block_cases.py` `_k3_reference`, same biased router) on 64 strided rows. That reference's own floor is 0.965 (`MODELS["kimi_k3_1"]`) |
| `FDC determinism n=<i> result=match` / `result=differ mesh=<r>,<c>;... elements=<e>;... max_abs=<d>;...` | every iteration after 0: its last replay's output vs iteration 0's, raw bits per chip; per differing chip, the count of differing elements and the max abs difference (logged only, the gate stays bit-exact) |
| `FDC note trace_segments=<n>` | after capture: segments of the trace (split at sub-device manager load and clear) |
| `FDC done iterations=<n> duration_s=<s>` | last line of a run that reached `duration_s` |
| `FDC progress n=<i> elapsed_s=<s>` | soak, every `progress_s`; info |
| `FDC_OUT/load.json` | `{"requested": load_plan.plan(), "achieved": [{"iteration", "moe_rows": [[r,c,n]], "idx_picks": [[r,c,n]]}]}`: iteration 0, plus the last in soak |
| `FDC_OUT/chip_map.json` | `[{"mesh": [r,c], "bdf", "tray", "asic"}]` as the process opened the mesh |

- Verdict order: non-empty triage CSV -> HANG; metal's `Timeout detected` line without one -> FAIL `timeout, no
  triage data`; runner wall timeout -> FAIL `timeout after <timeout_s> s`; pytest not 1 passed -> FAIL (its reason);
  no done line, `duration_s` short, PCC, any `differ`, determinism count != iterations - 1 (smoke: also <
  `determinism_reps`), missing/short `load.json` -> FAIL; load miss -> WARN; else PASS. Then the step's chip map vs
  step 0's: differs -> FAIL (section 6, step 0).
- Steered test without `idx_picks` on a hot pattern: WARN `no indexer picks in load.json`.
- A `differ` line names mesh coords; `devices[]` joins them to host chips on BDF through `chip_map.json`.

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
  "thresholds": {"pcc_min": 0.965, "hot_share_min": 0.99, "avg_max_over_mean": 1.5},
  "kv_cache_rows": 532480,
  "tests": {
    "glm-5.3-l6-l7": {"id": "tests/fdc/model_tier/test_fdc_model_layers.py::test_fdc_layer[blackhole-glm-5.3-l6-l7]", "indexer": "crafted", "prefix_tokens": 527360},
    "kimi-k3.1-l1": {"id": "tests/fdc/model_tier/test_fdc_model_layers.py::test_fdc_layer[blackhole-kimi-k3.1-l1]", "indexer": "none"},
    "kimi-k3.1-l3": {"id": "tests/fdc/model_tier/test_fdc_model_layers.py::test_fdc_layer[blackhole-kimi-k3.1-l3]", "indexer": "crafted",  "prefix_tokens": 527360}
  }
}
```

- Fixtures: root `conftest.py:316,567` gives `device_params`, `mesh_device`. `variant` and `config_only`
  (`models/demos/deepseek_v3_d_p/tests/conftest.py:405,869`) do not reach `tests/fdc/`; the test builds its config itself.
- Model test helpers (`synthetic.py`, `glm_synthetic_weights.py`, `test_mla.py` prefix pattern) are imported as
  namespace packages (`models`, `models/demos/deepseek_v3_d_p/tests` have no `__init__.py` @ `d5fc245c609`). A move
  upstream breaks the import; the collect gate catches it.

| File (repo-relative) | Add / change | What |
|---|---|---|
| `tests/fdc/model_tier/fdc_model_runner.py` | add | CLI as above; flow of `tests/didt/didt_runner.py` |
| `.../model_tier/config.json` | add | shipped defaults; `tests.<key>.id` filled in milestone 4 |
| `.../model_tier/load_plan.py` | add | placement, UBB map, physical pick, bias, hot sets, expected shares; torch + stdlib |
| `.../model_tier/status.py` | add | fork of `tests/didt/runner/status.py` (78 lines) + `load`, `metrics` (Q1) |
| `.../model_tier/verdict.py` | add | section 5 verdicts from the test's log lines, triage CSV, `load.json` |
| `.../model_tier/steer.py` | add | copy of the POC code the tests need (not on main) |
| `.../model_tier/test_fdc_model_layers.py` | add | random init, bias override, indexer control, prefix, trace, checks |
| `.../model_tier/tests/test_load_plan.py` | add | pins table 3.4, UBB formula, physical pick, bias values |
| `.../model_tier/tests/test_config.py`, `test_runner.py` | add | config errors, step order, verdicts from saved logs |
| `.../model_tier/{PLAN,RULEBOOK,MOCKUP}.md` | add | this phase |
| anything under `models/` | none | rule: close to zero changes there |
| `tests/didt/` | none | `status.py` is forked, not changed |

Invariants kept from `tests/didt/runner/CLAUDE.md`:

- Model code stays under `models/demos/`; `tests/didt/runner/` imports nothing from it. This tier changes no file there.
- Exact node ids; every id passes the collect gate before device work.
- Reset (`config.json` `reset`, as `tests/didt/runner_configs/weekly.json:4-8`, key `timeout` there) before every
  device step.
- HANG only from a non-empty triage CSV; a FAIL/HANG never stops another step.
- A chip is never a number alone; missing identity data is omitted.
- `status.json` rewritten atomically after every change; commands without a shell (pytest, tt-smi only).
- Caller env never reaches a step (`DROPPED_ENV`, above); `TT_VISIBLE_DEVICES` set per step, 4x4 and sub-torus only.

## 7. Run dir, status.json, pages

- One run dir per invocation: `generated/fdc_model/LOG_YYYY_MM_DD_HH_MM_<host>_<commit>/`, UTC. The runner names it
  in UTC explicitly: a deliberate difference from `tests/didt/didt_runner.py:59-66`, which uses the galaxy's local
  clock. `_2` suffix on collision as there.
- Top: `status.json`, `collect_gate.log`. Step 0 chip map: `chip_map/` with `pytest.log`, `chip_map.json`.
  Per device step `<test>_<mode>/` (`:` -> `_`): `pytest.log`, `load.json`
  (requested vs achieved per chip), `chip_map.json`, `reset.log`, `crash_triage.csv` on HANG. Collect steps: `<test>_collect/` with `pytest.log`
  (collect output) and `load_plan.json` (plan only, no achieved).

```json
{
 "tool": "fdc_model_runner", "host": "bh-glx-...", "run": "LOG_...", "mode": "smoke", "commit": "d5fc245c609",
 "run_dir": "generated/fdc_model/LOG_...", "config": {"path": ".../config.json", "sha256": "..."},
 "chips": [{"dev": 0, "bdf": "0000:01:00.0", "tray": 1, "asic": 1, "asic_id": "0x...", "kmd": 0}],
 "load": {"pattern": "hot-chip", "hot_from": "mesh", "hot_chip": [0, 0], "stage": "8x4", "sp_axis": 0,
          "placement": "e//epc -> mesh (n//4, n%4), sp_axis 0"},
 "current": null,
 "steps": [{"key": "kimi-k3.1-l1:smoke", "status": "PASS", "reason": "", "details": [], "log": "kimi-k3.1-l1_smoke/pytest.log",
   "start": 1797932712.0, "end": 1797933178.0, "devices": [], "fallbacks": [],
   "metrics": {"iterations": 64, "duration_s": 303.6, "pcc": 0.999, "deterministic": true,
               "load_check": {"result": "ok", "moe_hot_share": 1.0, "limit": 0.99}}}]
}
```

- `load`: `pattern`, `hot_from` (`mesh` or `physical`), `hot_chip` or `hot_ubb`, `hot_asic` or `hot_tray` (physical only),
  resolved `hot_mesh` (list of mesh coords; a physical target's from the step 0 chip map),
  `stage`, `half` (4x4 tray half only), `sp_axis`, `placement`.
- `chip_map` (step 0): `{status ok|failed, reason, log, map}`; `map` = `[{"mesh", "device_id", "bdf", "tray", "asic"}]`.
- `metrics.load_check`: hot `{result, moe_hot_share, idx_hot_share (steered only), limit}`; average
  `{result, max_over_mean, limit, idx_max_over_min (indexer tests, info only)}`. `result` is `ok` or `miss`.
- `devices[]`: `dev bdf tray asic asic_id kmd` joined from `chips[]`, `hung` always, `mesh [r,c]`; missing = omitted.
- `start`/`end`: epoch seconds. Times printed for people: CET.
- Results matrix: joined over run dirs by host + commit + load + stage; input = LOG folder + dates.
- Page (Q8): a new results page for `tool: fdc_model_runner`, its own builder. The gwdt sweep and ND pages stay
  as they are (`build-nd-artifact` keeps `tool: didt_runner` only).

## 8. Implementation milestones

Builds on the CPU build sandbox only (`./build_metal.sh -c`). Galaxy runs via galaxy-sbatch, `--exclude=bh-glx-110-a01u02`.

1. **[done] Load plan, CPU.** `load_plan.py` + `tests/test_load_plan.py`. Done: passes with `--noconftest`, no ttnn; table 3.4
   reproduced (every stage row-major via `sp_axis` 0); physical
   pick resolved from a saved chip map.
2. **[done] Config.** `config.json` + strict loader + `tests/test_config.py`. Done: every bad key in one pass; exit 2.
3. **[done] Runner skeleton.** CLI, `--list`, `--only`/`--skip`, run dir, chip snapshot (exit 2 on failure), forked status.py,
   verdicts. Done: unit tests from saved log fixtures for every verdict row in section 5, including the timeout and
   empty-triage FAIL cases.
4. **[done] Pytest file, collect.** Ids carry the root conftest's arch param (`blackhole-`, from `ttnn.get_arch_name()`; `NOTSET-` on a host without chips). The stage is read from `FDC_STAGE` at collection, so one id per test serves every stage. 3 cases, exact ids per stage. Done: `fdc_model_runner.py --co` exit 0 on one galaxy;
   snapshot taken, no device opened; `collect_gate.log` and `<test>_collect/load_plan.json` written.
5. **[done] Smoke, hot-chip (0,0), traced, 8x4, one galaxy** (deck "Next"). Order: Kimi-K3.1-L1 (no indexer),
   GLM-5.3-L6-L7, Kimi-K3.1-L3. Done: per-chip counts put >= 0.99 of rows on mesh (0,0); counts
   read after a replay equal the warm-up's (Q4); placement (3.2) confirmed from per-chip counts on an off-origin hot
   chip, e.g. mesh (1,0), and on one 4x4 hot-chip run (Q10); PCC (`kimi-k3.1-l1`) and determinism logged; no hang.
6. **Smoke, average and hot-ubb; physical pick.** Done: 3 tests x 2 patterns; `load.json` written; achieved load
   within thresholds; `--hot-asic 1,1` resolves to mesh (0,0) on 8x4 (pinned by the graph descriptor).
7. **Indexer control.** GLM-5.3-L6-L7 (layer 6; layer 7 reuses its top-k inside the stage) and Kimi-K3.1-L3 crafted inputs (`steer.py`, copied
   from `models/demos/deepseek_v3_d_p/scripts/indexer_steer_poc/steer.py` @ `75c1b4524a1`); prefix 527,360, cache
   532,480 rows (C7). Done: `is_sparse_kv_dispatch_supported` true for 532,480 rows on 8x4 and 4x4, logged;
   `idx_hot_share` >= `hot_share_min` from the device's indices, hot-chip then hot-ubb; smoke still inside
   `modes.smoke.timeout_s`.
8. **Soak.** One sbatch per test. Done: 3 soak steps PASS or WARN on one healthy galaxy; progress lines every
   `progress_s`; every iteration bit-exact.
9. **4x4.** `--half top`, then `bottom`, then `--stage 4x4-subtorus` (Q6). Done: chip map 16 chips, BDF join correct,
   mesh (0,0) identity logged; sub-torus placement (`sp_axis` 0, row-major) confirmed from per-chip counts.
10. **Page (Q8).** New builder. Done: one page renders a smoke run and a soak run, joined over run dirs by host +
   commit + load + stage.

## 9. Risks

| Risk | Mitigation |
|---|---|
| Dispatch buffer, combine pool and arena never run with all 5,120 x k rows on one chip (deck limits) | milestone 5 starts with hot-chip; a plan/build error is a test fault, not hardware; `models/demos/deepseek_v3_d_p/tests/moe_block/test_moe_block_models.py:657` (`test_combine_landing_fit`) as reference |
| Bias reaching cached or traced runs not verified (deck limits) | random init, no weight cache entry; bias set before warm-up and capture; milestone 5 compares replay counts with the warm-up's (Q4) |
| Crafted-input steering proven on CPU only; hot-ubb steering not at all (deck limits) | milestone 7 measures `idx_hot_share` on device; a miss is WARN, not PASS |
| MoE head cached per layer (`models/demos/deepseek_v3_d_p/tt/moe_block/moe_block_ffn.py:506,554`) | one bias per process; never change the pattern inside a step |
| Prefix cost: 527,360 positions of KV + index-K per run | synthesized prefix, no prefill; slower iterations accepted (Q3) |
| CPU reference over a long prefix: "not worth its time" (`models/demos/deepseek_v3_d_p/tests/test_mla.py:786-787`) | no CPU reference with a prefix; bit-exact over consecutive iterations (Q9) |
| Random-init placement follows `sp_axis`; the deck's tables are column-major (checkpoint map) | rule logged per run in `load.placement`; counts check in milestone 5 (Q10) |
| Kimi-K3.1 random experts repeated per chip (`models/demos/deepseek_v3_d_p/tests/kimi_k3/synthetic.py:121-144`) | load and dispatch are real; accept for v1 |
| 4x4 device ids renumbered under `TT_VISIBLE_DEVICES` | join on BDF from the chip-map line, never on dev |
| Wrong `sp_axis` on 4x4: MoE placement and KV stripes wrong | `sp_axis` 0 from the runner's constant (C8); sub-torus hot (1,0) counts confirmed row-major |
| Soak over the partition time limit | one sbatch per soak test, worst case 4,800 s each |
| Imported model test helpers move or change upstream | collect gate fails first; no device time lost |
| Sub-torus `sp_axis` 0 and its tray coverage unverified on device | milestone 9 per-chip counts; `--hot-ubb` refused there |
| Physical pick needs mesh coord -> BDF in process (unverified) | milestone 6 `--hot-asic 1,1` -> mesh (0,0) check; step 0 chip map resolves it before any test; a step whose chip map differs from step 0's FAILs |

## 10. Decisions (Q1-Q11)

| # | Question | Decision |
|---|---|---|
| Q1 | reuse `tests/didt/runner/status.py` or fork | fork into `tests/fdc/model_tier/status.py`; `chips`, `checks`, `devices`, `steps` imported as is |
| Q2 | thresholds `pcc_min` 0.965 (optional), `hot_share_min` 0.99, `avg_max_over_mean` 1.5 | keep; retune after milestone 6 |
| Q3 | prefix or lowered cutoff | prefix 527,360, cache 532,480 rows, production cutoffs, all stages (section 3.7) |
| Q4 | soak traced or eager | traced; milestone 5 checks counts after a replay |
| Q5 | fallback on HANG | none in v1 |
| Q6 | sub-torus [RING, RING] 4x4 stage | yes, v1 (`--stage 4x4-subtorus`) |
| Q7 | hot target by mesh coord or physical tray/asic | both in v1 |
| Q8 | which page | a new page |
| Q9 | PCC reference with a long prefix | no CPU reference with a prefix; bit-exact over consecutive device iterations |
| Q10 | random-init placement | code's placement kept (`sp_axis` rule, section 3.2); device check in milestone 5 |
| Q11 | where the files live | `tests/fdc/model_tier/` |

No open questions. Unverified items are marked `(unverified)` / `(to verify)` and closed by the milestones.

## 11. Where code differs from the deck and earlier notes

| # | Deck / earlier notes say | Code says @ `1d91c72bf83` | Plan decision |
|---|---|---|---|
| C1 | expert placement `device_idx = e // epc`, column-major | random init: row-major on every stage (`sp_axis` 0, section 3.2). Column-major is the checkpoint path only | follow code; confirmed on device: 8x4, sub-torus and tray half hot (1,0) put every row on (1,0) |
| C2 | bias via a test adapter overriding `moe_block_nonrouted_weights` | with a state dict the adapter method is not called; bias from `state_dict["gate_weights"]["e_score_correction_bias"]` (`models/demos/deepseek_v3_d_p/tt/moe_block/moe_block_ffn.py:463-470,509,531-535`) | override the state-dict entry before the first MoE head build |
| C3 | status.json top `load`, step `metrics`, written by `tests/didt/runner/status.py` | `status.write` emits only `HEADER_KEYS` + `current` + `steps`; `_step` has fixed keys (`tests/didt/runner/status.py:15,53-67`) | fork status.py (Q1) |
| C4 | CI ids `k31-l1-moe-1044480`, `k31-l3-dsa-1044480` as single-layer reuse | component cases: MoE-only and DSA-only, real weights, FP64 golden (`models/demos/deepseek_v3_d_p/tests/long_context_accuracy/kimi_k3_1/cases.py:3-5,58-116`) | reuse the 4x4 launch only |
| C5 | 8x4 opens TorusXY (production) | wrap cabling varies per galaxy: bh-glx-110-c09u02 failed the K3 MoE block and hung GLM's `matmul_reduce_scatter_prefill` on TorusXY; a01u20 and a01u08 open TorusXY and pass GLM-5.3 layer 6, layer 7 and Kimi-K3.1-L3 smoke on it | a fabric probe picks the 8x4 fabric per galaxy: TorusXY, then TorusX, TorusY, FABRIC_2D |
| C7 | synthesized, seeded random prefix | a steered indexer needs +u/-u index keys in the device's own cache format (Hadamard basis, RoPE layout) | random preload where nothing is steered (Kimi KVPE stays zero: scaled FP8 needs scales); steered prefixes are written by eager forwards of crafted rows, then the last chunk is traced |
| C8 | 4x4 tray half `sp_axis` 1 (`moe_block_config.hpp:97-99`, MGD name `sp1`) | every prefill stage runs SP on axis 0 (`runner_utils.py:149-151`, the 4x4 MGD comment, Kimi `k31_stage.STAGE_LAYOUTS`) | `sp_axis` 0 on every stage |
| C9 | the layer returns its top-k | GLM's block does (`return_indexer_indices`); Kimi's attention drops it (`tt/kimi_k3/attention.py:176-180`) | GLM-5.3-L6-L7: layer 6's top-k from `TtPrefillTransformer.last_indexer_indices`; Kimi-K3.1: the test wraps that one ttMLA's `forward` to keep the top-k; Kimi's steered rows enter through a stand-in for the first rank's embedding (AttnRes reads the live stream at a rank's first layer) |
| C6 | one trace of the layer forward | Kimi KDA uploads host ints unless `metadata` is given; sparse-MLA overlap swaps sub-device managers inside the forward (`tt/mla/mla.py` `_select_and_gather_overlapped`) | pass device `metadata` (slot, start, end); capture through `SubDeviceTraceController`, set before the eager passes as `tt_prefill_runtime.py` does; overlap at the model default (`auto`); the capture splits into segments at each sub-device manager load and clear |
