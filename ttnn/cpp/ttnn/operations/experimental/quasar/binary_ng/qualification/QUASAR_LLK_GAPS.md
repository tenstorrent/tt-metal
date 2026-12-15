<!--
SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
SPDX-License-Identifier: Apache-2.0
-->

# Quasar ↔ Wormhole LLK support matrix — eltwise binary ops, fusable activations & subtile broadcast

**Audience: the LLK team.** **Wormhole is the baseline:** every row below is a binary op, fusable
activation, or broadcast primitive that `binary_ng` can emit/use and that **Wormhole supports**. The
**Quasar** column is the live status. This is a *matrix, not a gaps list* — the **rows are stable and do
not change as support lands; only the Quasar cell flips** (`kernel` → `bridge` → `✓`). A "gap" is simply
any Quasar cell that is not yet `✓`. Over time the WH and Quasar columns converge.

- **How to maintain:** when the LLK team lands a primitive, flip its Quasar cell — do **not** delete the
  row. A new op WH gains becomes a new row (WH `✓`, Quasar per its state). Re-derive by hand against the
  build tree.

## Legend

| Quasar cell | Meaning |
|---|---|
| `✓` | Supported — present at all 3 layers with an explicit Quasar branch **and it compiles**. |
| `✓*` | Supported **and sim-certified** on the QSR simulator (craq-sim before 2026-11-10, ttsim after). |
| `✓!` | LLK primitive **compiles**, but `binary_ng` cannot run the op end-to-end on Quasar (see Caveats). NOT a working claim. |
| `bridge` | **Tier-1, cheap.** The Quasar ckernel **and** `SfpuType` slot already exist; only the layer-1 compute-API gate and/or the layer-2 `calculate_<op>` bridge is missing. |
| `kernel` | **Tier-2, real LLK work.** No Quasar `_calculate_<op>_` ckernel and/or no `SfpuType` slot. |
| `broken` | The Quasar bridge/ckernel EXISTS but **fails to JIT-compile** — a bug to fix, not a port. |
| `format` | Op exists, but a dtype (uint16/uint32/int32/block-float) is `static_assert`-blocked. |
| `—` | Not applicable (op/dtype not defined on that target). |

> **Static 3-layer presence is necessary but NOT sufficient — only a compile/sim run confirms `✓`.**
> An op can have all three layers present yet still fail to compile, so a static `✓` can be wrong until a
> sim run confirms it. Prefer `✓*` (sim-certified) claims over static-inspection `✓`.

WH column is `✓` throughout by construction (it is the baseline); a non-`✓` WH cell would flag an op WH
itself lacks.

## Scope & method

- **Binary rows** = every `BinaryOpType` `binary_ng`'s `OpConfig` ctor routes (FPU `add/sub/mul`, the
  activation-decomposed "derived" ops, and the `is_binary_sfpu_op` SFPU subset). `ADDALPHA`/`SUBALPHA` are
  the only two enum members `binary_ng` does **not** route (the ctor `TT_THROW`s — separate composite
  ops), so they are out of scope.
- **Activation rows** = every `UnaryOpType` `binary_ng` can fuse as an lhs/rhs/post activation — i.e.
  every op `unary_op_utils.cpp::get_op_init_and_func` handles (nearly the whole enum).
- **Broadcast rows** (Table 3) = the `unary_bcast<BroadcastType>` primitive `binary_ng`'s Quasar DFB
  factory uses to realize `SubtileBroadcastType != NONE` for a **single** operand
  (`SCALAR`/`ROW`/`COL`). The mixed types need **no new primitive** — both `ROW_B_COL_A` and `ROW_A_COL_B`
  are op-wired and sim-certified with the single-operand bodies: the COL operand of a mix is held and expanded
  once by the compute (native factory); the Metal 2.0 factory fills it in the reader. So they add no row here.
  Do not read their absence from Table 3 as an LLK gap. Tracked in `../QUASAR_PARITY_GAPS.md` §6.
- **Which `tt_llk_quasar` tree is authoritative** — there are **two** and they disagree. The build uses
  **`tt_metal/tt-llk/tt_llk_quasar/`** (on the kernel `-I` path — `tt_metal/hw/CMakeLists.txt`). The other,
  `tt_metal/third_party/tt_llk/tt_llk_quasar/`, is **NOT** on the include path (IDE glob only) and is
  staler-but-richer → inventorying it gives **false positives**. Classified against the build tree only.
- **3-layer test for `✓`** (all present, none behind a bare `#ifndef ARCH_QUASAR`):
  1. Compute API `tt_metal/hw/inc/api/compute/…` — the `<op>_tile()` the kernel calls. **Available** =
     the compute-API function compiles for Quasar: an `ARCH_QUASAR` arm, or an arch-neutral body that calls a
     Quasar `llk_api` entry point of the same name. Only a compile run shows it. **Gated out** = a bare
     `#ifndef ARCH_QUASAR` with no `#else`. The big gated blocks in `compute_kernel_api.h` are
     ~`263-671` and ~`828-1273`.
  2. Quasar LLK-API bridge `tt_metal/hw/ckernels/quasar/metal/llk_api/llk_sfpu/` — `ckernel::sfpu::calculate_<op>`.
  3. Quasar ckernel `tt_metal/tt-llk/tt_llk_quasar/common/inc/{sfpu,experimental}/` — `_calculate_<op>_`,
     plus a `SfpuType` entry in `…/llk_lib/llk_defs.h`.
- `bridge` vs `kernel` is decided by layers 2-3: ckernel + `SfpuType` present ⇒ at worst `bridge`.

## Table 1 — Binary ops (WH baseline)

Dtype is called out in the Quasar cell where it differs (bf16 is the model-relevant path).

### Arithmetic
| Op | Route | WH | Quasar | Evidence / to-close |
|---|---|:--:|---|---|
| `add` | FPU (bf16) · SFPU (fp32/int) | ✓ | `✓*` bf16 · `✓!` int32 · `✓*` fp32 | bf16/fp32 sim-certified via `binary_ng`'s no-bcast AND tensor-scalar suites; int32 `ckernel_sfpu_add.h` compiles, but binary_ng cannot run it on Quasar: the Metal 2.0 factory sets unpack-to-Dest only for `Float32`, so Int32 would unpack through SrcA, which Quasar does not support. Both gates refuse int32 — see Caveats |
| `sub` | FPU (bf16) · SFPU (fp32/int) | ✓ | `✓*` bf16 · `✓` int32 · `✓*` fp32 | bf16/fp32 sim-certified via `binary_ng`'s no-bcast AND tensor-scalar suites; fp32 `sub_binary_tile` (Quasar branch) + `calculate_sfpu_binary` SUB; int32 static (2026-12-15, compile pending): `sub_int_sfpu.h` → `_sub_int_` (`ckernel_sfpu_sub_int.h`, #58555); binary_ng does not admit int32 |
| `mul` | FPU (bf16) · SFPU | ✓ | `✓*` bf16 · `✓*` fp32 · `✓!` int32 | bf16/fp32 sim-certified via `binary_ng`'s no-bcast AND tensor-scalar suites; `mul_binary_tile` (Quasar branch); int32 `ckernel_sfpu_mul_int32.h` compiles, but binary_ng cannot run it on Quasar: the Metal 2.0 factory sets unpack-to-Dest only for `Float32`, so Int32 would unpack through SrcA, which Quasar does not support. Both gates refuse int32 — see Caveats |
| `div` | SFPU | ✓ | `✓*` bf16/fp32 · `✓` int32 | bf16/fp32 also sim-certified via the tensor-scalar suite; `div_binary_tile` ✓; int32 static (2026-12-15, compile pending): `div_int32_sfpu.h` → `ckernel_sfpu_div_int32.h` (#58209), fuser test `sfpu_int32_div.yaml`; binary_ng does not admit int32 |
| `rsub` | FPU+`NEG` (bf16) · SFPU | ✓ | `✓*` bf16 · `✓*` fp32 | bf16 `NEG` then the FPU add; fp32 `rsub_binary_tile`. Sim-certified on ttsim v1.17.0 by `test_native_op_chains_match_the_model` (exact). int32 not checked |

### Comparison
| Op | Route | WH | Quasar | Evidence / to-close |
|---|---|:--:|---|---|
| `gt` | SFPU (int) / post-`GTZ` | ✓ | `✓*` float/bf16 · `✓` int32 | float/bf16: `gt_binary_tile`, sim-certified on ttsim v1.17.0 by `test_native_op_chains_match_the_model` (exact); int32: `calculate_binary_comp_int32` (PR #63995); binary_ng does not admit int32 |
| `lt` `le` `ge` | SFPU (int) / post-`{L,LE,GE}TZ` | ✓ | `✓*` float/bf16 · `✓` int32 | float/bf16: `lt/le/ge_binary_tile`, sim-certified on ttsim v1.17.0 by `test_native_op_chains_match_the_model` (exact); int32: `calculate_binary_comp_int32` (PR #63995); binary_ng does not admit int32 |
| `eq` `ne` | SFPU (fp) / post-`{EQ,NE}Z` | ✓ | `✓*` float/bf16 · `✓` int32 | float/bf16: `eq/ne_binary_tile`, sim-certified on ttsim v1.17.0 by `test_native_op_chains_match_the_model` (exact); int32: `calculate_binary_comp_int32` gains eq / ne (PR #63995); binary_ng does not admit int32 |

### Integer arithmetic (int32; uint16/uint32 → `format`)
| Op | Route | WH | Quasar | Evidence / to-close |
|---|---|:--:|---|---|
| `add_int` | SFPU | ✓ | `✓!` | `ckernel_sfpu_add.h` compiles, but binary_ng cannot run it on Quasar: the Metal 2.0 factory sets unpack-to-Dest only for `Float32`, so Int32 would unpack through SrcA, which Quasar does not support. Both gates refuse int32 — see Caveats |
| `mul_int` | SFPU | ✓ | `✓!` | `ckernel_sfpu_mul_int32.h` compiles, but binary_ng cannot run it on Quasar: the Metal 2.0 factory sets unpack-to-Dest only for `Float32`, so Int32 would unpack through SrcA, which Quasar does not support. Both gates refuse int32 — see Caveats |
| `sub_int` / `rsub_int` | SFPU | ✓ | `✓` | static (2026-12-15, compile pending): `sub_int_sfpu.h` → `_sub_int_` (`ckernel_sfpu_sub_int.h`, #58555) and `calculate_rsub_int` (`ckernel_sfpu_rsub_int32.h`); LLK test `SubInt32`, scalar form only |
| `gcd` / `lcm` | SFPU | ✓ | `✓` | static: compute API plumbed by PR #61879; bridges `ckernel_sfpu_gcd.h`, `ckernel_sfpu_lcm.h` |
| `div_int` / `floor_div` / `trunc_div` | SFPU | ✓ | `✓` | static (2026-12-15, compile pending): `div_int32_sfpu.h`, `div_int32_floor.h` → `ckernel_sfpu_div_int32.h`, `ckernel_sfpu_div_int32_floor.h` (#58209); fuser test `sfpu_int32_div.yaml` |
| `remainder` / `fmod` | SFPU | ✓ | `broken?` | Suspected `broken`. The LLK is present (2026-12-15): `binary_remainder.h`, `binary_fmod.h` → `ckernel_sfpu_binary_remainder.h`, `ckernel_sfpu_binary_fmod.h`; fuser tests `sfpu_binary_fmod_remainder_*.yaml`. But binary_ng did not build fmod, or remainder beside a tensor b, in the census at `5a3f5aece3a` (2026-11-17), and the code does not show why. Both ckernels changed after the census (#65383, #66855). A Quasar compile settles the cell |
| `bitwise_and` / `or` / `xor` | SFPU | ✓ | `✓` | static (2026-12-15, compile pending): `binary_bitwise_sfpu.h` (Quasar init branch) → `ckernel_sfpu_binary_bitwise.h`; fuser tests `sfpu_int32_binary_bitwise_*.yaml` |
| `left_shift` / `right_shift` / `logical_right_shift` | SFPU | ✓ | `✓` | static (2026-12-15, compile pending): `binary_shift.h` → `ckernel_sfpu_shift.h`; fuser tests `sfpu_int32_binary_shift_left.yaml`, `sfpu_int32_binary_shift_right.yaml` |

### Reductions
| Op | Route | WH | Quasar | Evidence / to-close |
|---|---|:--:|---|---|
| `maximum` / `minimum` | SFPU | ✓ | `✓` float+int32 · `format` uint | `ckernel_sfpu_binary_max_min.h` bridge; uint `static_assert` |

### Transcendental / misc binary (fp32 SFPU)
| Op | Route | WH | Quasar | Evidence / to-close |
|---|---|:--:|---|---|
| `power` | SFPU | ✓ | `✓*` bf16/fp32 | sim-certified on ttsim by `test_native_op_chains_match_the_model` (bf16 1 ULP, fp32 3 ULP from `torch.pow`) |
| `xlogy` | SFPU | ✓ | `kernel` | no XLOGY branch in Quasar `calculate_sfpu_binary` (needs the `log` helper) |
| `atan2` | SFPU | ✓ | `✓*` bf16/fp32 | sim-certified on ttsim v1.17.0 by `test_native_op_chains_match_the_model` (bf16 2 ULP, fp32 3 ULP from `torch.atan2`) |
| `isclose` | SFPU | ✓ | `broken?` | Suspected `broken`. The LLK is present (2026-12-15): `isclose.h` → `calculate_sfpu_isclose` (`ckernel_sfpu_isclose.h`); fuser tests `sfpu_isclose_*.yaml`. But binary_ng did not build it in the census at `5a3f5aece3a` (2026-11-17), and the code does not show why. A Quasar compile settles the cell |

### Quantization
| Op | Route | WH | Quasar | Evidence / to-close |
|---|---|:--:|---|---|
| `quant` / `requant` / `dequant` | SFPU | ✓ | `✓` | static (2026-12-15, compile pending): `quantization.h` → `ckernel_sfpu_quant.h` (#48208); LLK tests `SfpuQuant`, `SfpuRequant`, `SfpuDequant` |

### Ternary
| Op | Route | WH | Quasar | Evidence / to-close |
|---|---|:--:|---|---|
| `where` (`tst` / `tts`) | SFPU | ✓ | `✓` | `ckernel_sfpu_where.h` bridge |

### Derived (FPU + fused activation — Quasar status follows the activation pieces, see Table 2)
| Op | Decomposition | WH | Quasar (bf16) | Blocking piece |
|---|---|:--:|---|---|
| `squared_difference` | `SUB` + post `SQUARE` | ✓ | `✓` | `SQUARE` ✓ |
| `bias_gelu` | `ADD` + post `GELU` | ✓ | `✓` | `ADD` + post `GELU`, both supported |
| `hypot` | `SQUARE`·`SQUARE`·`ADD`·post `SQRT` | ✓ | `✓` | all ✓ |
| `logical_and` / `or` / `xor` | `NEZ`·`NEZ`·(`MUL`/`ADD`)·post `NEZ` | ✓ | `✓` | `NEZ` ✓ |
| `logaddexp` | `EXP`·`EXP`·`ADD`·post `LOG` | ✓ | `✓*` | none: sim-certified on ttsim v1.17.0 through binary_ng's op chains (`test_native_op_chains_match_the_model`). But the chain overflows: the native factory returns +inf for an input above about 88.7, in bf16 and fp32 (ttsim v1.18.0, 2026-12-15). Production runs the fused kernel, which Quasar has too (`ckernel_sfpu_logaddexp.h`); see `../QUASAR_PARITY_GAPS.md` §5 |
| `logaddexp2` | `EXP2`·`EXP2`·`ADD`·post `LOG2` | ✓ | `✓*` | none: sim-certified on ttsim v1.17.0 through binary_ng's op chains (`test_native_op_chains_match_the_model`). But the chain overflows: the native factory returns +inf for an input above about 128, in bf16 and fp32 (ttsim v1.18.0, 2026-12-15). Production runs the fused kernel, which Quasar has too (`ckernel_sfpu_logaddexp2.h`); see `../QUASAR_PARITY_GAPS.md` §5 |
| `ldexp` | rhs `EXP2` · `MUL` | ✓ | `✓*` | none: sim-certified on ttsim v1.17.0 through binary_ng's op chains (`test_native_op_chains_match_the_model`) |

## Table 2 — Fusable activations (WH baseline)

Rows grouped by family (fixed). Sim-certified on Quasar (`✓*`): **relu, gelu, sigmoid, silu, tanh, square, exp2,
log, log2, neg**. On main (2026-12-15) every other row is `✓`, except the `format` row `abs_int32`, and
hardswish, logit, lgamma and logsigmoid (`—`: no fusable tile call on any arch; each has a kernel of its own). In
Table 1 the only `kernel` cell left is `xlogy`; `remainder`, `fmod` and `isclose` are `broken?`. The cells that
were `kernel` or `bridge` until 2026-12-15 are static `✓`: the compute API is
not gated on Quasar, and the Quasar ckernel defines what it calls. A Quasar compile sweep of their tile calls must
still confirm them.

### relu family
| Activation | WH | Quasar | Evidence / to-close |
|---|:--:|---|---|
| `relu` | ✓ | `✓*` | `eltwise_unary/relu.h` Quasar branch; ResNet50-certified |
| `relu_max` | ✓ | `✓` | static: Quasar compute API added by PR #56489 |
| `relu_min` | ✓ | `✓` | static: Quasar compute API added by PR #56489 |
| `leaky_relu` | ✓ | `✓` | static (2026-12-15, compile pending): `leaky_relu_tile` (`eltwise_unary/relu.h`) is not gated → `_calculate_lrelu_` (`ckernel_sfpu_relu.h`); LLK test `Lrelu` |
| `relu6` | ✓ | `✓` | static (2026-12-15, compile pending): RELU6 emits `relu_max_tile` (`eltwise_unary/relu.h`, not gated; float only on Quasar); LLK test `ReluMax` |

### gelu / sigmoid / silu / tanh / square
| Activation | WH | Quasar | Evidence / to-close |
|---|:--:|---|---|
| `gelu` | ✓ | `✓*` | bridge + `#else` branch (`gelu.h:42-55`) + `SfpuType::gelu`; compiles and sim-certified (interleaved/height × post/lhs). |
| `gelu_tanh` | ✓ | `✓` | static (2026-12-15, compile pending): the `gelu.h` tanh-GELU tile calls are not gated (only `*_pack` is) → `calculate_gelu_tanh` (`ckernel_sfpu_gelu.h`); fuser tests `sfpu_gelu_tanh_*.yaml` |
| `sigmoid` | ✓ | `✓*` | `compute_kernel_api.h:133` `#ifdef ARCH_QUASAR` branch; sim-certified |
| `silu` | ✓ | `✓*` | `:162` branch; Llama SwiGLU-certified |
| `tanh` | ✓ | `✓*` | `:215-228` `#else` branch + `ckernel_sfpu_tanh.h` + `SfpuType::tanh`; sim-certified |
| `square` | ✓ | `✓*` | `:244-250` `#else` branch + `ckernel_sfpu_square.h` + `SfpuType::square`; sim-certified |

### exp / log
| Activation | WH | Quasar | Evidence / to-close |
|---|:--:|---|---|
| `exp` | ✓ | `✓` | `eltwise_unary/exp.h` Quasar path |
| `exp2` | ✓ | `✓*` | sim-certified on ttsim v1.17.0 through binary_ng's op chains (`test_native_op_chains_match_the_model`), in `ldexp` and `logaddexp2`; bridge `ckernel_sfpu_exp2.h` |
| `expm1` | ✓ | `✓` | static (2026-12-15, compile pending): `expm1_tile` (`compute_kernel_api.h`) → `ckernel_sfpu_expm1.h`; fuser test `Expm1` |
| `log` | ✓ | `✓*` | sim-certified on ttsim v1.17.0 through binary_ng's op chains (`test_native_op_chains_match_the_model`), in `logaddexp`; bridge `ckernel_sfpu_log.h` |
| `log2` | ✓ | `✓*` | sim-certified on ttsim v1.17.0 through binary_ng's op chains (`test_native_op_chains_match_the_model`), in `logaddexp2`; bridge `ckernel_sfpu_log.h` |
| `log10` | ✓ | `✓` | static (2026-12-15, compile pending): `log_with_base_tile` (`compute_kernel_api.h`) → `ckernel_sfpu_log.h`; LLK tests `Log10`, `LogWithBase` |
| `log1p` | ✓ | `✓` | static (2026-12-15, compile pending): `eltwise_unary/log1p.h` → `ckernel_sfpu_log1p.h`; fuser tests `sfpu_log1p_*.yaml` |

### reciprocal / roots
| Activation | WH | Quasar | Evidence / to-close |
|---|:--:|---|---|
| `reciprocal` | ✓ | `✓` | `ckernel_sfpu_recip.h` |
| `sqrt` | ✓ | `✓` | `ckernel_sfpu_sqrt.h` |
| `rsqrt` | ✓ | `✓` | `ckernel_sfpu_rsqrt.h` |
| `cbrt` | ✓ | `✓` | static (2026-12-15, compile pending): `eltwise_unary/cbrt.h` → `ckernel_sfpu_cbrt.h`; fuser test `Cbrt` |

### compare-to-zero  (SUPPORTED) / scalar-compare (gap)
| Activation | WH | Quasar | Evidence / to-close |
|---|:--:|---|---|
| `eqz` `nez` `gtz` `ltz` `gez` `lez` | ✓ | `✓` | `eltwise_unary/comp.h` `#else` branches |
| `unary_eq/ne/gt/lt/ge/le` (vs a scalar) | ✓ | `✓` | static (2026-12-15, compile pending): `eltwise_unary/comp.h` → `ckernel_sfpu_unary_comp.h`; fuser tests `UnaryEq` … `UnaryNe` |

### trig (full family)
| Activation | WH | Quasar | Evidence / to-close |
|---|:--:|---|---|
| `sin` `cos` `tan` `asin` `acos` `atan` `sinh` `cosh` `asinh` `acosh` `atanh` | ✓ | `✓` | static (2026-12-15, compile pending): `trigonometry.h` has no `ARCH_QUASAR` gate → `ckernel_sfpu_trigonometry.h` (#43031); all 11 have LLK tests |

### error / bessel / gamma
| Activation | WH | Quasar | Evidence / to-close |
|---|:--:|---|---|
| `erf` `erfc` `erfinv` | ✓ | `✓` | static (2026-12-15, compile pending): `erf_erfc.h`, `erfinv.h` → `ckernel_sfpu_erf.h`, `ckernel_sfpu_erfc.h`, `ckernel_sfpu_erfinv.h`; LLK tests `Erf`, `Erfc`, `Erfinv`. In binary_ng an fp32 op runs the bf16 erf: the Quasar copy does not define `INP_FLOAT32` |
| `i0` `i1` | ✓ | `✓` | static (2026-12-15, compile pending): `i0.h`, `i1.h` → `ckernel_sfpu_i0.h`, `ckernel_sfpu_i1.h`; fuser tests `sfpu_bessel_i0_i1_*.yaml` |
| `lgamma` `digamma` `polygamma` | ✓ | `✓` digamma, polygamma · `—` lgamma | digamma, polygamma static (2026-12-15, compile pending): `digamma.h`, `polygamma.h` → `ckernel_sfpu_digamma.h`, `ckernel_sfpu_polygamma.h`; fuser tests `sfpu_lgamma_digamma_polygamma_*.yaml`. lgamma is not fusable on any arch: `get_op_init_and_func` has no tile call for it, as it has a kernel of its own. Native binary_ng ignores it as a fused activation, silently (ttsim v1.18.0). Its LLK is present (`lgamma.h`, `ckernel_sfpu_lgamma.h`) |

### activation shapes
| Activation | WH | Quasar | Evidence / to-close |
|---|:--:|---|---|
| `elu` `celu` `selu` | ✓ | `✓` | static (2026-12-15, compile pending): `elu.h`, `activations.h` (celu), `selu.h`; fuser tests `Elu`, `Celu`, `Selu` |
| `hardsigmoid` `hardswish` `hardtanh` `hardshrink` `softshrink` `softsign` | ✓ | `✓` all but hardswish · `—` hardswish | static (2026-12-15, compile pending): `activations.h` (hardsigmoid, hardshrink, softshrink, softsign), `hardtanh.h`; all five have LLK tests. hardswish is not fusable on any arch: it has a kernel of its own (`hardswish_kernel.cpp`). Native binary_ng ignores it as a fused activation, silently (ttsim v1.18.0) |
| `softplus` `tanhshrink` `mish` `hardmish` `logsigmoid` `xielu` | ✓ | `✓` all but logsigmoid · `—` logsigmoid | static (2026-12-15, compile pending): `softplus.h`, `tanhshrink.h`, `mish.h`, `hardmish.h`, `xielu.h`; all five have LLK tests. logsigmoid is not fusable on any arch: it has a kernel of its own. Native binary_ng ignores it as a fused activation, silently (ttsim v1.18.0). Its LLK is present (`logsigmoid.h`, `ckernel_sfpu_logsigmoid.h`) |

### sign / misc math
| Activation | WH | Quasar | Evidence / to-close |
|---|:--:|---|---|
| `abs` | ✓ | `✓` | static (2026-12-15, compile pending): `abs_tile` (`compute_kernel_api.h`) is not gated → `ckernel_sfpu_abs.h`; LLK test `Abs` |
| `abs_int32` | ✓ | `format` | int32 abs path inside the gated int block (~`:462`) |
| `neg` | ✓ | `✓*` | sim-certified on ttsim v1.17.0 through binary_ng's op chains (`test_native_op_chains_match_the_model`), in bf16 `rsub`; bridge `ckernel_sfpu_negative.h` |
| `sign` `signbit` | ✓ | `✓` | static: plumbed by PR #61879; bridges `ckernel_sfpu_sign.h`, `ckernel_sfpu_signbit.h` |
| `heaviside` | ✓ | `✓` | static (2026-12-15, compile pending): `heaviside_tile` (`compute_kernel_api.h`) → `ckernel_sfpu_heaviside.h`; LLK test `Heaviside` |
| `power` `power_iterative` `rpow` `rdiv` | ✓ | `✓` | static (2026-12-15, compile pending): `power_tile`, `power_iterative_tile` (`compute_kernel_api.h`), `rpow.h`, `rdiv.h`; LLK tests `UnaryPower`, `UnaryPowerIterative`, `Rpow`, `Rdiv` |
| `logit` | ✓ | `—` | Not fusable on any arch: `get_op_init_and_func` has no tile call for it, as it has a kernel of its own (`logit_kernel.cpp`). Native binary_ng refuses it as a fused activation with an error (ttsim v1.18.0) |

### rounding / rem-mod
| Activation | WH | Quasar | Evidence / to-close |
|---|:--:|---|---|
| `floor` `ceil` `round` `trunc` `frac` | ✓ | `✓` | static (2026-12-15, compile pending): `rounding.h` → `ckernel_sfpu_rounding_ops.h` (#56540); all five have LLK tests |
| `remainder` `fmod` | ✓ | `✓` | static (2026-12-15, compile pending): `remainder.h`, `fmod.h` → `ckernel_sfpu_remainder.h`, `ckernel_sfpu_fmod.h`; fuser tests `Remainder`, `Fmod` |

### is-checks / logic
| Activation | WH | Quasar | Evidence / to-close |
|---|:--:|---|---|
| `isinf` `isposinf` `isneginf` `isnan` `isfinite` | ✓ | `✓` | static (2026-12-15, compile pending): `isinf_isnan.h` → `ckernel_sfpu_isinf_isnan.h`; all five have LLK tests |
| `logical_not` | ✓ | `✓` | static (2026-12-15, compile pending): `logical_not.h` → `ckernel_sfpu_logical_not.h`; fuser test `LogicalNotUnary` |

### bitwise / shift (int dtype)
| Activation | WH | Quasar | Evidence / to-close |
|---|:--:|---|---|
| `bitwise_and` `or` `xor` `not` | ✓ | `✓` | static (2026-12-15, compile pending): `bitwise.h` → `ckernel_sfpu_bitwise.h`, `bitwise_not.h` → `ckernel_sfpu_bitwise_not.h`; fuser tests `UnaryBitwise*` (none for not) |
| `left_shift` `right_shift` | ✓ | `✓` | static (2026-12-15, compile pending): `shift.h` → `ckernel_sfpu_unary_shift.h`; fuser tests `LeftShift`, `RightShift` |

### scalar-parameterized arithmetic
| Activation | WH | Quasar | Evidence / to-close |
|---|:--:|---|---|
| `mul_unary_sfpu` (`× const`) | ✓ | `✓` | static (2026-12-15, compile pending): `mul_unary_tile` (`binop_with_scalar.h`) → `calculate_binop_with_scalar` (`ckernel_sfpu_binop_with_unary.h`, which now takes ADD, SUB, MUL, DIV and RSUB); LLK test `ScalarMul`. `MUL_UNARY_SFPU` is in the Quasar ttnn tests |
| `add_/sub_/div_unary_sfpu`, scalar `rsub` | ✓ | `✓` | static (2026-12-15, compile pending): `binop_with_scalar.h`, `rsub.h` → `calculate_binop_with_scalar`, which now takes ADD, SUB, MUL, DIV and RSUB (`ckernel_sfpu_binop_with_unary.h`); LLK tests `ScalarAdd`, `ScalarSub`, `ScalarDiv`, `ScalarRsub` |
| `maximum` / `minimum` (vs a scalar) | ✓ | `✓` | static: `unary_max`/`unary_min` (+ int32) plumbed by PR #61879; bridge `ckernel_sfpu_unary_max_min.h` |

### infra (not math activations — out of scope)
`identity`, `fill`, `typecast`, `bitcast`, `where_tss`, `clamp_tss`, `threshold`, `prelu_sfpu`,
`alt_complex_rotate90`, `tiled_prod`. (`where` and `typecast` do have Quasar LLK paths + bridges, but they
are ternary-select / dtype-cast infra, not activations.)

## Table 3 — Subtile broadcast primitive (`unary_bcast`)

Unlike Table 1/2 (`BinaryOpType` / `UnaryOpType` rows), this tracks the **single-operand broadcast
primitive** `unary_bcast<BroadcastType::{SCALAR,ROW,COL}>` (`tt_metal/hw/inc/api/compute/bcast.h`) that
`binary_ng`'s Quasar DFB factory uses to pre-broadcast the smaller operand into DST before the FPU/SFPU
binary op runs on it. WH/BH carry the same header's non-Quasar branch. An op-level `SubtileBroadcastType`
(e.g. `SCALAR_A` vs `SCALAR_B`) picks which operand feeds this primitive; the primitive itself only cares
about the broadcast dimension, hence one row per dimension.

| Broadcast dimension | WH | Quasar | Evidence / to-close |
|---|:--:|---|---|
| `unary_bcast<SCALAR>` | ✓ | `✓*` | Quasar `#else` branch (`bcast.h`) + `llk_unpack_unary_broadcast_operands.h` / `llk_math_unary_broadcast.h` SCALAR body; sim-certified standalone (`test_unary_broadcast_quasar.py`) **and** through `binary_ng` (`test_binary_ng_bcast.py`, `SubtileBroadcastType::SCALAR_A/B`) |
| `unary_bcast<ROW>` | ✓ | `✓*` | same evidence, ROW body; op-certified via `SubtileBroadcastType::ROW_A/B` |
| `unary_bcast<COL>` | ✓ | `✓*` | same evidence, COL body; op-certified via `SubtileBroadcastType::COL_A/B` |

All three dimensions lower to the same Quasar LLK path — the MOVB2D srcB→dest datacopy
(`llk_math_eltwise_unary_datacopy<DataCopyType::B2D, ...>`), differentiated only by broadcast constants
(`dst_lo`/`bcast0`/`srcb_col_inc`). This is a different mechanism from the two-operand
`add_tiles_bcast_rows`/`mul_tiles_bcast_cols`/etc. shorthand family further down `bcast.h` (`ELWADD`-style,
`llk_unpack_AB<BroadcastType>`), which is WH/BH-only and not used by the Quasar DFB kernels.

**Mixed broadcast types need no row of their own.** `ROW_B_COL_A` and `ROW_A_COL_B` are both op-wired and
sim-certified with the rows above. The COL operand of a mix is held and expanded once by the compute (native
factory); the Metal 2.0 factory fills it in the reader instead, not with a second `unary_bcast` pass (a
reader/compute load-balance that keeps compute at 2 LLK passes). The LLK side is `✓*` for both directions.

- **32-bit formats:** since PR #63990 `unary_bcast` takes a Float32 or Int32 operand that unpacks to a 32-bit
  Dest. binary_ng still fills an fp32 broadcast operand in the reader (tt-metal#69203, open).
- There is no mid-program bcast-type/format switch API (the WH/BH-only `reconfigure_unary_bcast` was
  removed); Quasar re-`init`s per broadcast type, as WH/BH now do.
- No sim/LLK bug surfaced while certifying SCALAR/ROW/COL through the op — all 134 broadcast cases in
  `test_binary_ng_bcast.py` pass on ttsim (0 skipped) alongside the no-bcast regression suite (125 passed and 2
  expected failures, week of 2026-12-07).
  The one race that DID surface was in the mixed `ROW_A_COL_B` composition and was a **simulator**
  credit-attribution bug (fixed by craq-sim #218), never an LLK or op defect — no single-operand dimension
  above was implicated; see the mixed-type note under Table 3.

## Priorities (by model impact)

1. **`abs`, `leaky_relu`** (activations) — static `✓` since 2026-12-15 (compute API not gated, ckernel present);
   a Quasar compile sweep and an op test remain.
2. **`gelu_tanh`** — transformer MLPs using tanh-GELU (static `✓` since 2026-12-15, compile pending; plain `gelu` is
   sim-certified).
3. Everything else as op/model demand arises.

**Already done — no LLK work:** `relu` (ResNet50), `silu` (Llama SwiGLU), `sigmoid`, `tanh`, `square`, `gelu`
— all sim-certified — plus the arithmetic/`where`/compare-to-zero core (bf16/fp32 add/sub/mul/div now
sim-certified through both `binary_ng`'s tensor-tensor no-broadcast path AND its tensor-scalar path, the
latter via a reader-filled `in1`) and subtile broadcast `unary_bcast` SCALAR/ROW/COL — single-operand
plus BOTH mixed compositions, `ROW_B_COL_A` and `ROW_A_COL_B` (Table 3) — sim-certified through
`binary_ng` itself.

## Closing a gap — the pattern

- **`bridge` → `✓`:** add `ckernel::sfpu::calculate_<op>` in `hw/ckernels/quasar/…/llk_sfpu/ckernel_sfpu_<op>.h`
  (copy `ckernel_sfpu_silu.h` / `ckernel_sfpu_gelu.h`), then change the compute-API bare `#ifndef ARCH_QUASAR`
  around `<op>_tile()` into an `#ifndef … #else … #endif` branch (mirror `gelu.h:42-55`).
- **`kernel` → `bridge`:** add `_calculate_<op>_` in `tt_llk_quasar/common/inc/sfpu/` + a `SfpuType` entry
  (`tt_llk_quasar/llk_lib/llk_defs.h`).
- **No ops-side change needed:** `binary_ng` already emits the correct `<op>_tile()` / `<op>_binary_tile()`
  calls; every gap here is below the compute-API line.
- **Verify:** add the op to the Quasar LLK test, run on the QSR sim (`run_test.sh`), then run the binary_ng op
  test that uses the op.

## Key files

- Op routing / SFPU-fn map: `ttnn/cpp/ttnn/operations/experimental/quasar/binary_ng/device/binary_ng_utils.cpp`
  (`OpConfig` ctor, `get_sfpu_init_fn`, `add_activation_defines`),
  `…/binary_ng_device_operation.cpp` (`is_binary_sfpu_op`).
- Activation emit: `binary_ng_utils.cpp::add_activation_defines` → `unary/common/unary_op_utils.cpp::get_op_init_and_func`.
- Compute-API gates: `tt_metal/hw/inc/api/compute/eltwise_binary_sfpu.h` (binary SFPU),
  `compute_kernel_api.h` (gated blocks ~`:263-671`, ~`:828-1273`), `eltwise_unary/*.h`, per-op SFPU headers.
- Quasar LLK-API bridges: `tt_metal/hw/ckernels/quasar/metal/llk_api/llk_sfpu/`.
- Quasar ckernels + `SfpuType`: `tt_metal/tt-llk/tt_llk_quasar/common/inc/{sfpu,experimental}/`,
  `…/llk_lib/llk_defs.h`. **(Authoritative build tree — NOT `third_party/tt_llk/tt_llk_quasar/`.)**
- Quasar LLK tests: `tt_metal/tt-llk/tests/python_tests/quasar/test_eltwise_{binary,binary_sfpu,unary_sfpu}_quasar.py`
  (WH baselines: `tests/python_tests/test_eltwise_binary.py`, `test_eltwise_unary_sfpu.py`).
- Broadcast primitive (Table 3): `tt_metal/hw/inc/api/compute/bcast.h` (`unary_bcast`/`_init`/`_uninit`) ·
  Quasar LLK-API bridges `tt_metal/hw/ckernels/quasar/metal/llk_api/{llk_unpack_A_api.h,
  llk_math_unary_datacopy_api.h}` · core LLK
  `tt_metal/tt-llk/tt_llk_quasar/llk_lib/{llk_unpack_unary_broadcast_operands.h,
  llk_math_unary_broadcast.h}`.
- Broadcast tests: standalone LLK `tt_metal/tt-llk/tests/python_tests/quasar/test_unary_broadcast_quasar.py`;
  through the op `tests/ttnn/nightly/unit_tests/operations/experimental/quasar/test_binary_ng_bcast.py`.

## Caveats

- Quasar cells are static compile-availability, except `✓*` (sim-certified correct) and `✓!` (compiles, but the op does
  not run end-to-end on Quasar).
- **Two `tt_llk_quasar` trees** — classify against `tt_metal/tt-llk/tt_llk_quasar/` (build path), not
  `tt_metal/third_party/tt_llk/tt_llk_quasar/` (IDE-only, staler-but-richer → false positives).
- `format` cells (block-float / uint16 / uint32 / int32) may be intentional Quasar arch choices (MX) —
  confirm with the arch team before porting.
- **`add`/`mul` int32 are the `✓!` exception:** both compile, but `binary_ng` cannot run them on Quasar. The
  Metal 2.0 factory sets unpack-to-Dest only for `Float32`, so Int32 would unpack through SrcA, which Quasar does
  not support (32-bit data unpacks only to Dest or SrcS). With the int32 refusal lifted, ttsim v1.18.0 stops every
  int32 add and multiply, tensor and scalar, with `UnimplementedFunctionality: check_unpack_formats` (2026-12-15).
  This is an op-factory gap, not a compile or LLK-primitive gap. The tensor-**scalar** and tensor-**tensor**
  no-broadcast branches of the Metal 2.0 gate both exclude int32, and the native gate refuses int32 by dtype, so
  `select_program_factory` raises a clean "not supported" error (see `../QUASAR_PARITY_GAPS.md` §2 and §7). Do not
  read the `✓!` cells as a working claim.
- Keep current on tt-llk pin and `tt_metal/ttsim-version` bumps.
