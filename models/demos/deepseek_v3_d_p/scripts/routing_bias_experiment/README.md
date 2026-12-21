# Router-bias routing control (GLM-5.3 L6, Kimi K3.1 L1 / L3), CPU torch experiments

This experiment tests a claim from the Phase 2 spec: setting the router's `e_score_correction_bias`, a real checkpoint
weight (`tt/kimi_k3/weights.py:83`), can force routing.

- **hot:** a bias of +B on one chip's experts, or on one UBB's, sends every token only to those experts.
- **avg:** a seeded random router weight with zero bias spreads the tokens about evenly.

Everything here is CPU-only torch and changes no repo file. The code was read on origin/main `82007d7cce7`.

| File | What it is |
|---|---|
| `routing_bias.py` | The routing math, the expert-to-chip map and the seeded weights. Each copied piece cites its file:line. |
| `run_experiment.py` | Runs every experiment and writes `results.json`. Takes about 3.5 min on the sandbox. |
| `summarize.py` | Prints `results.json` as ASCII tables. |
| `test_routing_bias.py` | The key claims as pytest assertions. |

```
PYTHONPATH=<tt-metal root> python run_experiment.py            # -> results.json
python summarize.py results.json
PYTHONPATH=<tt-metal root> python -m pytest -q --noconftest -c /dev/null --rootdir . test_routing_bias.py
```

The venv needs torch (CPU), numpy, scipy, pytest, loguru and `transformers==4.56.2`. It does not need ttnn:
`--noconftest` skips the repo's root conftest, which imports ttnn.

## Router facts

| Model / layer | E | top-k | n_group / topk_group | Score | Bias in weights? | route_scale | Source |
|---|---|---|---|---|---|---|---|
| GLM-5.3 L6 | 256 | 8 | 1 / 1 | sigmoid, noaux_tc | no | 2.5 | `reference/glm_5_3_config.py:53-54,61-62,102`; `reference/glm_5_3/moe.py:39-69` -> `deepseek_v3/reference/modeling_deepseek.py:451-491` |
| K3.1 L1 (KDA+MoE) | 896 | 16 | 1 / 1 | sigmoid, noaux_tc | no | 1.0 | `reference/kimi_k3_config.py:65-70`; `reference/kimi_k3/modeling_kimi_moe.py:191-254` |
| K3.1 L3 (DSA+MoE) | 896 | 16 | 1 / 1 | sigmoid, noaux_tc | no | 1.0 | the same router; L1 and L3 differ only in their seeded weights |

**How the device does it.** The production MoE block computes the score as fp32 `sigmoid(logits)`. It adds an fp32 bias
(`moe_block_ffn.py:488-496`: "[E] fp32, added to every score before the top-k").

- **Top-k keys:** the top-k runs on keys made from the biased fp32 score. The key keeps the score but replaces its low 8
  bits (E=256) or 10 bits (E=896) with the block-order expert id (`router_compute.cpp:248-292`, `:68-84`;
  `router_common.hpp:99-101`).
- **Weights:** they use the unbiased score (`router_compute.cpp:250-252`).
- **No grouped top-k:** the block has none; `RouterSpec` has no group fields (`moe_block_config.hpp:44-51`). With
  `n_group = 1` in both models, the grouped-top-k trap cannot occur.
- **Tie order:** the device breaks ties by the id bits, which differs from torch. A near-tie can flip one pick. With zero
  bias, 98.4 to 100% of tokens get identical picks (`crosscheck_reference_gate`).

**Expert-to-chip map.** TtMoe places checkpoint expert `e` on `device_idx = e // epc`, column-major
(`init_helpers.py:283-312,478-517`). That is mesh row `device_idx % R`, column `device_idx // R` (SP on axis 0,
`runner_utils.py:149-152`). The MoE block permutes the gate rows and bias to match (`moe_block_ffn.py:140-176`). Chip `d`
in the tables is the row-major mesh index `row * C + col`.

**UBB map: measured.** The topology solver places the mesh at runtime; the descriptors pin only chip 0 to tray 1,
ASIC 1 (`single_bh_galaxy_torus_xy_graph_descriptor.textproto`). Measured with `get_device_ids()` and the UMD bus id on
4 galaxies (8x4, FABRIC_2D_TORUS_XY and FABRIC_2D give the same map):

- **8x4:** each UBB tray is a 4-row x 2-column block. Rows 0-3 and 4-7, columns 0-1 and 2-3.
  - Tray 1 is always rows 0-3, columns 0-1.
  - Which of trays 2 and 3 is top-right or bottom-left changes per galaxy. Read the tray from the galaxy when it matters.
- **4x4 tray half** (`run_4x4_stage_tests.sh`): two UBBs, columns 0-1 and 2-3.
- **Layout here:** `--ubb-layout tray` (default), `u = (row // 4) + (R // 4) * (col // 2)`. UBB 0 is the 8x4's
  rows 0-3, columns 0-1.
- **Old assumptions,** kept for comparison: `col` (one mesh column) and `rowpair` (mesh rows 2u, 2u+1). Both are wrong.

**Seeded weights.**

| Model | Gate weight |
|---|---|
| K3.1 | `create_gate_weights(896, 7168, seed=6078 + layer)` (`tests/kimi_k3/synthetic.py:138`) |
| GLM | the shared-experts gate of `glm_random_layer_state_dict` (`tests/glm_synthetic_weights.py:84-92`, seed 42 + 10*6 + 3) |

- **Other seeds:** the same generators at other seeds.
- **Cross-checks:** `create_gate_weights`, `create_global_expert_idx_table` and `block_order_perm` were compared with the
  repo's own functions, imported under a stub ttnn. All identical. The GLM and Kimi reference gates match the `ref` mode
  bit for bit, picks and weights.
- **Hidden states:** `normal` is standard normal. `rmsnorm` is a residual with lognormal channel scales and 8 channels at
  x20, RMSNorm'd and multiplied by a norm weight.

## Results (`summarize.py`)

### Where the claim holds

- **hot-chip and hot-UBB:** 100% of tokens pick only the hot experts for every chip, UBB, token count (5120 / 1024 /
  128), input kind and mode (fp32 ref, device key, bf16), once B is at least the exact minimum B*.
- **B\* is tight:** just below it, at least one token leaks.
- **B\* is always below 1:** sigmoid scores lie in (0, 1). So any B >= 1 works by construction, and B = 2 still works if
  sigmoid saturates to 0 or 1 in fp32.

| Shape | B* |
|---|---|
| GLM 8x4 hot-chip (8 experts = top-8, so every hot expert must beat every cold one) | 0.95-0.97 |
| GLM 4x4 hot-chip | 0.67-0.70 |
| K3.1 8x4 hot-chip | 0.69-0.71 |
| K3.1 4x4 hot-chip | 0.48-0.50 |
| hot-UBB (8 chips) | 0.16-0.33 |

### Weights

- **Bias-free:** the routing weights are the picks' unbiased scores. They sum to route_scale (2.5 for GLM, 1.0 for K3.1).
- **Single weights can grow:** a GLM hot-chip token's biggest single weight reaches 0.97, against a mean of 0.31.
- **If the bias entered the weights,** they would flatten to about 0.40.

### Spread inside the hot set

| Shape | In-chip spread (per-expert max/mean) |
|---|---|
| GLM 8x4 hot-chip | none to spread: 8 of 8 experts, each takes every token (5120 = capacity) |
| GLM 4x4 hot-chip | 1.04-1.09 |
| K3.1 hot-chip, 16 of 28 experts (8x4) | 1.02-1.03 |
| K3.1 hot-chip, 16 of 56 experts (4x4) | 1.05-1.09 |
| hot-UBB, per chip | 1.01-1.05 |

**The bias size matters for which experts get picked inside the hot set.** The device key drops 10 low mantissa bits
for K3.1, and bf16 drops more. A large B pushes the hot scores up to where those dropped bits are the differences
between experts. The picks then follow the expert id, not the router.

| B | K3.1 8x4 picks that match the router's own top-16 (device key) | bf16 |
|---|---|---|
| 1 | 99.8% | 91% |
| 2 | 99.7% | 84% |
| 16 | 98% | 28% |
| 1024 | 26% | 0%, 9 experts unused |

Keep B small.

### Capacity

The per-expert load never exceeds `max_tokens_per_expert = max(chunk, 256)` (`moe_block_ffn.py:282`). An expert sees a
token at most once (`moe_block.py:115-117`), so the load is at most the chunk size.

| Shape | Max expert load / capacity | Rows on the hot chip |
|---|---|---|
| GLM 8x4 hot-chip | exactly 5120 / 5120 | 40960 (5120 x 8) |
| K3.1 8x4 hot-chip | about 3000 / 5120 | 81920 (5120 x 16) |
| K3.1 4x4 hot-chip | about 800 / 2560 | 40960 |
| hot-UBB | at most 704 per expert | 8x4: about 5.2k (GLM) or 10.4k (K3.1) per chip; 4x4: about 2.7k or 5.2k |

top-k stays within `DISPATCH_FABRIC2D_MAX_TOPK = 16` (`init_helpers.py:125`). That limit is TtMoe's dispatch; the MoE
block has its own planner.

**Not verified:** whether the MoE block's dispatch buffer, combine landing pool and arena are planned for one chip
receiving all 5120 x k rows. The planner (`moe_block_plan`) is device-side and was not run here. A device smoke at
hot-chip is the check.

### avg

A zero bias with a seeded random router, max/mean per chip, worst of 5 seeds at the chunk size:

| Input | Per chip | Per UBB | Chi-square vs uniform |
|---|---|---|---|
| normal | 1.05-1.08 | at most 1.02 | p = 0.07-0.8 |
| rmsnorm with x20 outlier channels | 1.13-1.48 | at most 1.07 | rejects uniform: some experts are structurally preferred, from the random gate rows times the outlier channels |

So "roughly even" holds per UBB and for well-behaved inputs. Per chip, it is up to about 1.48x with outlier-heavy
activations. The per-expert maximum is far below capacity in every case.

### Where the claim breaks

The bias is one `[E]` vector added to every token's scores, so it has no per-token control. Put a bias on chip 0 and
chip 31 together:

- **What happens:** 100% of tokens split their picks across both chips. No token set can be sent to one chip and another
  set to the other.
- **What each token picks:** the token's own top-k among the hot experts, by raw score.

Per-token routing would need crafted router weight rows together with crafted hidden states, for example rows `+u` on
chip A's experts and `-u` on chip B's, with tokens carrying `+-u`. Not built.

### Recipe

| Shape | Recipe |
|---|---|
| hot-chip d | `bias[e] = 2.0` for the experts with `chip_of[e] == d`, else 0. Change only `e_score_correction_bias`; keep the gate weight. |
| hot-UBB u | `bias[e] = 2.0` on the UBB's experts: two runs of `4*epc` checkpoint experts. 8x4 UBB 0: GLM-5.3 `0-31, 64-95`; K3.1 `0-111, 224-335`. |
| avg | zero bias with the seeded `create_gate_weights` router |

- **Why 2.0:** it is a power of two, so it is exact in bf16 and fp32. It is at least 1, so it works by construction.
- **Avoid B >= 16:** it bends the picks inside the hot set on the device and bf16 paths.

## Unverified

- **UBB map per galaxy:** the block shape is measured; which tray (2 or 3) sits in which block is not fixed.
- **Device buffers:** whether the device planners and buffers accept all rows landing on one chip (see Capacity).
- **Cache and trace:** that a bias patched in the checkpoint reaches the device unchanged. The MoE block reads the bias
  through the adapter or the TTNN weight cache, so a cached run needs its router-bias entry rebuilt. Replay under trace
  was not checked either.
- **bf16 path:** it is modeled as a bf16 add of bf16 scores and a bf16 bias. The older TtMoEGatePrefill centres GLM's
  bias first; top-k is shift-invariant, but the rounding differs.
