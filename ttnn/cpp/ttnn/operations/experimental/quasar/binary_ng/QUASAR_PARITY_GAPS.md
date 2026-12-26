# Quasar ↔ Wormhole parity gaps — experimental-quasar `binary_ng`

Scope: the TILE binary op in `ttnn/cpp/ttnn/operations/experimental/quasar/binary_ng/` — tensor-tensor
`SubtileBroadcastType::NONE`, the single-operand subtile broadcast types (`SCALAR_A/B`, `ROW_A/B`,
`COL_A/B`), both mixed types (`ROW_B_COL_A`, `ROW_A_COL_B`) (§6), and tensor-scalar (§7). "Gap" = works on Wormhole but does
**not** (yet) work / is not validated on **Quasar**.

This is the **op-author's view** (gate / structural / arch / test-coverage). For **which LLK primitive
is available on Quasar**, the authoritative source is the WH-baseline matrix
`qualification/QUASAR_LLK_GAPS.md` — this doc **references** it
rather than duplicating per-op LLK status (that duplication is what previously drifted). The runbook
`qualification/QUASAR_BINARY_QUALIFICATION.md` documents the localize / verify-on-bump process. Its driver,
`qualify_quasar_binary.py`, was removed from the repo (PR #66910), so the matrix is kept by hand.
(`METAL2_PORT_REPORT.md` remains a local, unstaged working note.)

**Keep current** as Quasar, LLK or ttsim development closes or opens gaps.

## Framing (why the gate is the boundary)

The op has two factories, the Quasar-native factory and the Metal 2.0 (DFB) factory, and
`select_program_factory` throws for an op outside both slices, on every arch. On Wormhole/Blackhole,
`matches_metal_v2_slice` (the DFB/v2 gate in `binary_ng_device_operation.cpp`) **is** the op's capability boundary.
On Quasar the native gate is: `matches_metal_v2_slice` admits nothing there unless `TTNN_QSR_NATIVE=0` (the
reference arm). Anything that the boundary rejects has no working path. Quasar DFB runs are not
slow-dispatch-only: with a soc descriptor that lists the dispatch-engine cores (`quasar_32_arch.yaml`, its
`dispatch:` list), binary_ng runs with fast dispatch (ttsim v1.18.0, 2026-12-15; ttsim models the dispatch engines
since v1.17.0, #69484). With `quasar_32_arch_ttsim.yaml`, which has no such list, the runtime refuses fast dispatch.
(Line-number citations were dropped on purpose — they rot on rebase; grep the symbol.)

## The Metal 2.0 factory on Quasar (fenced)

With the native factory on, the Metal 2.0 factory runs nothing on Quasar. Before the fence, a census of 500 cases
found the classes that only it ran. Each class that it ran correctly runs native now. The classes that it computed
wrong or could not build on Quasar raise "not supported" now:

| Class | On the Metal 2.0 factory on main `b8af3ccc3fc` (ttsim v1.17.0) |
|---|---|
| fmod, isclose and xlogy (bf16 and fp32); remainder beside a tensor b | the kernel does not build on Quasar |
| hypot and bias_gelu in fp32 | wrong results |
| logaddexp, logaddexp2 and bias_gelu with bf16 inputs and an fp32 output | wrong results |

On Quasar the composites nextafter and floor_div raise in these cases. They call the compares, which run native,
and their results are wrong:
- nextafter, in every format: "nextafter is not supported on Quasar". It steps away from b, by a fixed
  `sfpu_eps()` (2^-23) that is not one ULP of each value, so no element is right. In bf16 the step rounds away and
  the result is a; the census scored that within 1 ULP, which a nextafter always is, so it counted bf16 nextafter as
  passing on both factories.
- floor_div with an fp32 operand: "floor_div: float32 is not supported on Quasar". Its results are wrong, and many
  wrong values are 0: with the refusal lifted, 2,900 of 4,096 elements are wrong (-3.7682 / 3.4683 gives 0, not -2).
  The count is the same when floor_div runs alone and when it runs after multiply, divide, maximum and subtract
  (ttsim v1.18.0, 2026-12-15). On ttsim v1.17.0 the count changed with the kernels that ran before it; v1.18.0 does
  not show that. On v1.17.0 each step of the chain, run on its own, was right: the divide, the floor, the compares
  with NaN and infinity, logical_or and where. The cause is not isolated.

floor_div in bf16, and floor_div with a scalar b in fp32, run.

At the fence's base `5a3f5aece3a`, the compares (eq, ne, lt, le, gt, ge), atan2 and fp32 rsub did not build on Quasar
either. Main then added them to the Quasar SFPU. A second census, on the branch rebased onto `b8af3ccc3fc`, found 72
cases of them that the Metal 2.0 factory passes: the compares in bf16 and fp32, atan2, fp32 rsub, and nextafter and
floor_div in bf16, which call the compares. They run native now, except nextafter, which raises (above). The native gate admits the compares,
atan2 and fp32 rsub, and the native SFPU kernel includes `atan2.h`. In fp32 the native factory also runs them beside a
ROW, COL or SCALAR b, which the Metal 2.0 factory refuses.

`TTNN_QSR_NATIVE=0` still runs them on the Metal 2.0 factory, with the results above. The census also marks 13 cases
of admitted classes WRONG (bf16 bias_gelu, logaddexp and logaddexp2, fp32 logaddexp and logaddexp2, pow with a dropped
fp32 dtype): it compares with exact math, and the native factory gives the same max ULP, error count and PCC as the
Metal 2.0 factory.

## Three ways a config can be a "gap" (read this first)

Separating these tells you **who** must act — and, per the request, surfaces what **Quasar LLK can
already do that the op has simply not exercised.**

- **(A) LLK-incapable** — the primitive isn't on Quasar (matrix cell `kernel` / `bridge`). Needs an LLK
  port. *Not* fixable in this op.
- **(B) LLK-capable, but the gate blocks it** — Quasar LLK could run it (matrix cell `✓`), but the gate
  rejects the config (`matches_quasar_native_slice` on Quasar, `matches_metal_v2_slice` on WH/BH). **Op-side
  work only** (relax the gate + factory/kernel wiring); no LLK port needed. → §1 rows marked *capable*.
- **(C) LLK-capable, gate admits, but no Quasar op test** — it should work today; it just isn't
  validated. **Just add a test.** → §5 (the coverage headroom).

(B) and (C) are the "LLK is capable but the op didn't test/enable it" set — the cheap wins.

## What works on Quasar today (the validated slice)

No broadcast, subtile broadcast, outer-dim broadcast and tensor-scalar run on the native factory. Its gate
(`matches_quasar_native_slice`) sets the slice:

- **Formats:** bf16, fp32 or one of the 8 MX formats for a and b; one bf16 and one MX operand, either way round; one
  fp32 and one bf16 operand, either way round (the six base ops, no activation; §3).
- **Ops:** add, subtract, multiply, divide, maximum and minimum; rsub, the logical ops, ldexp, logaddexp and
  logaddexp2, squared_difference, pow, atan2 and the six compares; bias_gelu and hypot in bf16; remainder with a
  scalar b. MX takes the six base ops only.
- **Placement:** each operand interleaved (L1 or DRAM), an L1 shard or a DRAM shard with a 2D spec, in any mix of a,
  b and output.
- **Activations:** lhs/rhs + post activations — `relu`/`silu`/`tanh`/`square`/`sigmoid`/`gelu` all sim-certified.
  None beside one fp32 and one bf16 operand, into a widening output, or with MX and a subtile broadcast.
- **Subtile broadcast:** all 8 types. In bf16 and MX the compute expands the operand with `unary_bcast`; in fp32 the
  reader expands it in software (see §6).
- **Tensor-scalar:** the reader fills one full tile of `in1` per compute thread from the packed scalar (see §7).
- **Row-major:** through the front end, which tilizes each operand and untilizes the result: 4 programs, 3 for
  tensor-scalar (§1).

## 1. Structural — gate rejects → no Quasar path via this op  [STRUCTURAL]

Each is a `return false` in the gate (`matches_quasar_native_slice` on Quasar, `matches_metal_v2_slice` on WH/BH);
the op throws for it on every arch. The **LLK on
Quasar** column is the key per-request signal: *capable* = Quasar LLK could do it, so closing the gap is
**op-side work only** (class B); otherwise it also needs an LLK port (A) or is an arch wall.

| Config | LLK on Quasar | Class |
|---|---|---|
| Tensor-scalar, int32 (`add(t_int32, 5)`) | **capable** in the LLK (int32 add/mul compile, matrix `✓!`), but the Metal 2.0 factory would unpack Int32 through SrcA, which Quasar does not support — see §2 and §7 | **B** — op-side work: the factory needs unpack-to-Dest for `Int32`. Until then the `is_scalar` branch excludes every int32 op, and the native gate admits int32 only as a plain tensor-tensor add (§2) |
| where with two tensors and one scalar (WHERE_TST, WHERE_TTS), outside its admitted slice | **capable** — `where` bridge is `✓` in the matrix | **B** — the native gate admits `ttnn.experimental.quasar.where(c, s, t)` and `where(c, t, s)` only for a bf16 condition, tensor value and output of one shape, each interleaved in L1 or DRAM, with no activation; it refuses fp32, block floats, mixed dtypes, broadcasts, shards and row-major. The forms of three tensors and of one tensor and two scalars run the mainline `ttnn.where` |
| Row-major (non-TILE) in/out | capable — the front end tilizes | **runs through the front end**: a `ttnn.experimental.quasar` binary op tilizes each row-major operand (the Quasar `to_layout`), runs the TILE op, and untilizes the result when both operands are row-major (a scalar counts as row-major). That is 4 programs for tensor-tensor and 3 for tensor-scalar. A preallocated output beside row-major inputs stays refused, as in production. The device op takes TILE operands only; native row-major kernels are a follow-up |
| Non-32×32 tile | — | not a gap: production `binary_ng` refuses it too |
| ND-only shard (no 2D spec) | op work | op — the native gate refuses it. Every interleaved operand and every L1 or DRAM shard with a 2D spec runs native, in any mix of a, b and output |
| Mixed lhs/rhs dtype (e.g. bf16 + fp32) | **capable** — the per-operand switch works (§4) | op, not arch — fp32 with bf16, either way round, runs native for add, subtract, multiply, divide, maximum and minimum on the SFPU kernel, where each operand takes the route its width allows (§4). A subtile broadcast (ROW, COL, SCALAR) of the bf16 operand, an activation, and an output other than fp32 or bf16 stay refused. Of the other mixes, only one bf16 and one MX operand runs native; it takes an activation since tt-metal#69692. The rest stay refused |
| Quantization (quant/dequant/requant) | **capable** — the LLK is present (matrix static `✓`, 2026-12-15, compile pending) | **B** — the gate rejects it; quantization needs kernels of its own |
| Zero-volume (degenerate) | — | moot; `skip_launch` no-ops volume==0 |

## 2. Admitted by the gate but hard-errors on Quasar  [ARCH] / [PORT]

With `TTNN_QSR_NATIVE=0`, these pass `matches_metal_v2_slice` → route to the DFB factory → fail deep on Quasar
while WH runs them. The failure is **loud** (host throw or JIT compile error), not silent-wrong. On the default
Quasar path the native gate refuses them, so they raise "not supported" first (see "The Metal 2.0 factory on
Quasar"). Per-op LLK status is in the **matrix** (Table 1) — not re-listed here; this section is about op
*behavior*.

| Class of config | Failure on Quasar | Matrix cell |
|---|---|---|
| bf8_b / bf4_b (block-float), uint32 / uint16 | host format validator throws — not in Quasar's format set (MX/microscaling) | `format` |
| Integer / float SFPU ops outside the native slice (bitwise, shift, sub_int, int-div, remainder beside a tensor b, fmod, gcd/lcm, xlogy, isclose, quant) | xlogy: the JIT compile fails (the Quasar `calculate_sfpu_binary` has no XLOGY). fmod, isclose and remainder beside a tensor b: the kernel did not build on the Metal 2.0 factory (the census above); the cause is not found. The int32 ops and quant never reach the factory: the gate refuses int32 (below) and quantization | `kernel` (xlogy) · `broken?` (fmod, isclose, remainder) · static `✓` (the others) |

int32 add/mul, SFPU compare-to-zero, the float compares, atan2, and max/min **do** compile (matrix `✓!`/`✓`/`✓*`). One int32
config runs: a plain tensor-tensor add (no broadcast, no scalar, no activation) passes the native gate and runs as
an SFPU op type on SrcS, L1 to L1, so nothing unpacks through SrcA (`test_int32_add_route`). Every other int32
add and every int32 multiply still cannot run: the Metal 2.0 factory's `set_unpack_mode` sets unpack-to-Dest only
for `Float32`, so Int32 would unpack through SrcA, which Quasar does not support (32-bit data unpacks only to Dest
or SrcS). With the int32 refusal lifted, ttsim v1.18.0 stops every int32 add and multiply on that factory, tensor
and scalar, with `UnimplementedFunctionality: check_unpack_formats` (2026-12-15). **Both Metal 2.0 gate branches
exclude int32** — the tensor-tensor no-broadcast branch and the tensor-scalar `is_scalar` branch (§7) — and the
native gate refuses every int32 config but the plain add, so those raise a clean "not supported" error. They stay
refused until the factory sets unpack-to-Dest for `Int32`.
**Gate hygiene is done:** on Quasar the native gate is the
boundary, so a refused op raises "not supported" before any build (PR #67698).

## 3. fp32 (Float32)

fp32 routes the SFPU kernel for **every** op (`is_binary_sfpu_op` is true for any fp32 op, incl. add);
the factory sets `fp32_dest_acc_en=true` + `unpack_to_dest_mode=UnpackToDestFp32`.

- fp32 **multiply / divide / add / sub** → **WORK** (PCC 1.0); the op test covers all four.
  (bf16 add/sub are unaffected — they use the FPU kernel.)
- **fp32 with bf16**, either way round → **WORK** for add, subtract, multiply, divide, maximum and minimum, also in
  fast and approximate mode: the SFPU kernel computes in fp32, exactly, and the output is fp32 or bf16. The output
  dtype follows a, as in production (`dtype.value_or(a's dtype)`). The torch-style promotion rule is open upstream
  (tt-metal#47177, #20432), and the Quasar copy takes it when it lands (dchen, 2026-12-08).

## 4. Arch / HW constraints  [ARCH]

| Constraint | Effect |
|---|---|
| Quasar worker grid **8×4 (32 cores)** vs WH **8×8 (64)** (`soc_descriptors/quasar_32_arch.yaml`) | caps shard/core configs needing >4 rows (tall height-shards, block grids taller than y=3) |
| Format family: bf8_b/bf4_b/uint16/uint32 unsupported (`is_supported_quasar`) | see §2 |
| `copy_tile_to_dst_init_short_with_dt` (since removed) was a **no-op** on Quasar; `pack_reconfig_data_format` is **gasket-only** | forced 2 of this session's 3 op fixes (operand switch via `reconfig_data_format_srca` + `copy_init`, pack retarget via `pack_init`). The per-operand switch works, so it does not block a mixed pair (§1). On a 32-bit Dest, `copy_init` sends an operand to Dest only when its width matches the Dest's (`operand_fits_unpack_to_dest`, tt-metal#63990): the fp32 operand unpacks to Dest, and the bf16 operand goes through SrcA and the datacopy. Two generic fixes let one kernel mix the two routes: `llk_unpack_A_init_route` sets unpacker 1 to the copied operand's format on the SrcA route, in a kernel that unpacks to Dest, because the 32-bit-Dest datacopy retags SrcB through unpacker 1; and `expand_dfb` puts SrcA back in the physical-LHS format after it expands a held operand |
| **[OPEN]** The 32-bit-Dest datacopy is an ELWADD with a cleared SrcB, which turns a bf16 -0.0 into +0.0 | On the fp32/bf16 pair, x / (bf16 -0.0) gives the result of x / +0.0: a finite value or an inf gives the inf of the wrong sign, and NaN gives inf, not NaN. A strict xfail in the native tests asserts the differing elements. An LLK datacopy into a 32-bit Dest that keeps -0.0 would fix it. The pair is validated on ttsim only |
| DM cores have a **write-back L1 D$ (+ shared L2) that is INCOHERENT with TL1** — the SRAM the Tensix consumer and the NOC engine read (`internal/tt-2xx/risc_common.h`) | any DM-side *software fill* of a DFB entry needs COHERENT delivery, else the consumer unpacks stale TL1 and the dirty line later evicts over a neighbor DFB. Two equivalent idioms: write through the non-cacheable L1 alias (`MEM_L1_UNCACHED_BASE`, what this op's fills use) or `flush_l2_cache_range` on the cacheable address (what `kernel_lib/reduce_helpers_dataflow.inl` uses). NOC-written tiles are exempt — the NOC engine writes TL1 directly. |
| **[OPEN — #51291, Metal 2.0 kernels only]** Uncached-alias stores are **not ordered** without an explicit fence — "only plain loads/stores WITH FENCES work uncached" (`quasar/dev_mem_map.h`), and `DataflowBuffer::push_back` posts the credit via an overlay register write with no fence of its own | The credit can overtake the in-flight fill stores → the consumer reads a stale/partial tile on silicon. The native factory, the default on Quasar, does each software fill inside `scoped_write_lock`, whose release flushes L2 between two bare `fence`s before `push_back`. The unfenced fills stay in the deprecated Metal 2.0 kernels (the mixed-broadcast COL fill, §6, and the tensor-scalar `in1` fill, §7), which run on Quasar only with `TTNN_QSR_NATIVE=0`. They are not fixed at those call sites, deliberately: (a) **no simulator run has reproduced the hazard** — craq-sim (retired 2026-11-13) modeled cache *coherence* functionally (the `data_movement/quasar_cache` suite is `TT_METAL_SIMULATOR`-gated and asserts stale-vs-alias semantics, which is how the D$/TL1 incoherence above was found) but applied every store synchronously with **no store-buffer state at all**, so a fix there was untestable and unregressable — 13 repeat runs gave a bit-identical simulated clock; (b) **it is a platform-wide contract gap, not ours** — `Semaphore::up()` (`hw/inc/api/dataflow/noc_semaphore.h`) publishes through the same uncached alias with no fence, and DFB sites that publish *before* filling (DFB-as-L1-scratch) mean a fence inside `push_back` would order the wrong side. Tracked as a platform issue asking for a stated producer contract + a supported barrier; `quasar_dm_cache_management.md`'s ops table documents no ordering primitive at all (only `FENCE.I` for the I$). **Stopgap if this reaches HW before the platform fix:** one bare `fence` (= `iorw,iorw`; `__atomic_thread_fence(RELEASE)` emits only `fence rw,w`, which does **not** order I/O-region accesses such as the overlay write) before each `push_back` — but note that on craq-sim a bare `fence` mapped to a full DM L1 D$ flush-all, so it is not the free +4 bytes it looks like. |

## 5. LLK-capable but op-untested — coverage headroom  [COVERAGE]

The matrix says Quasar LLK supports these (`✓`); the Metal 2.0 gate admits them (with `TTNN_QSR_NATIVE=0` on
Quasar); **the op has no Quasar test.** These should pass today — the work is *a test case*, not a port (class C). This is the
direct "what Quasar LLK can do that the op didn't exercise" list.

**Fusable activations** — the op tests `tanh`/`square`/`sigmoid`/`gelu` fusion
(`test_no_bcast_activation_supported`, post + lhs, bf16), all **sim-certified `✓`** on Quasar (`gelu`:
interleaved/height × post/lhs). `bias_gelu` (`ADD` + post `GELU`) works too.
- Run only inside op chains: `exp`, `sqrt`, `nez` and `reciprocal`, in logaddexp, hypot, the logical ops and fast
  divide; no test fuses them as a user activation. `rsqrt` and `eqz`/`gtz`/`ltz`/`gez`/`lez` are not exercised.

**Binary ops** (bf16, gate-admitted, matrix `✓`) — op tests cover add/sub/mul/div everywhere, plus
**`maximum` and `minimum`** on the broadcast path (`test_binary_ng_bcast.py`, all 4 broadcast families) and on
the no-broadcast path (`test_binary_ng_quasar_native.py`).
The max/min pair is deliberately kept symmetric in the test table: they share one ckernel
(`binary_max_min.h`), are both always-SFPU, and get identical gate treatment, so covering one and not the
other would leave a gate-admitted op silently unvalidated. Still uncovered:
- `add_int` / `mul_int` (int32) — beyond the plain tensor-tensor add (§2), blocked because the factory cannot
  unpack Int32 on Quasar (§2), not by coverage.
- `where` with two tensors and one scalar runs native for bf16 operands of one shape, interleaved; the rest is
  gate-blocked → §1, class B.

**MX beside a bfloat16 operand** — admitted, not yet exercised (tt-metal#69692 tested RELU and SQUARE only):
- an activation other than RELU or SQUARE beside one bfloat16 and one MX operand (the gate admits any);
- the pair on the SFPU kernel (multiply, divide, maximum, minimum) without an activation.

**MX refusals with no test:** MX (one format or the pair) with a subtile broadcast and an activation; the pair with
an output outside the rule (a's format, bfloat16 from an MX input, or MX from a bfloat16 a).

**Config coverage** (within the validated slice): divide **+** activation · larger / nD interleaved shapes
(group-2 / nD stride path). (Uneven height/block shards ARE covered by the resnet canary.)

**Open issues: the native gate admits these, but the results are wrong** (ttsim v1.18.0, 2026-12-15):
- **logaddexp and logaddexp2 overflow to +inf.** The Quasar copy of `OpConfig` builds log(exp(a) + exp(b)), with
  exp2 and log2 for logaddexp2. Production runs a fused SFPU kernel, max(a, b) + log1p(exp(-|a - b|)). So native
  returns +inf where exp overflows: an input above about 88.7, or 128 for logaddexp2. a = 100 in logaddexp and
  a = 200 in logaddexp2 give +inf in all 1,024 elements, in bf16 and fp32. From the code, the chain also returns
  -inf where both exps underflow (not run). Quasar has the fused kernel (`logaddexp.h`, `ckernel_sfpu_logaddexp.h`):
  copy production's routing and admit bf16 SFPU logaddexp in the gate. The native op-chain test does not see the
  overflow, because its operands are in [-2, 2]. Issue to be filed.
- **An fp32 op with an erf, i1, digamma, elu, celu or selu activation gets bf16-level accuracy.** Production's
  `add_activation_defines` adds `INP_FLOAT32` for an fp32 operand, and the Quasar copy does not. The Quasar
  ckernels select the fp32 algorithm only under `INP_FLOAT32`, so native runs the bf16 algorithm on fp32 data. An
  fp32 op with an ERF activation has a maximum error of 3.2e-3. Issue to be filed.
- **HARDSWISH, LGAMMA and LOGSIGMOID as fused activations are dropped silently.** `get_op_init_and_func` returns
  no tile call for them, because each has a kernel of its own, and the native gate does not filter activations by
  type. So the output equals the result without the activation. LOGIT raises an error. Issue to be filed.

## 6. Subtile broadcast (`unary_bcast`) — validated on Quasar

Single-operand subtile broadcast (`SCALAR_A/B`, `ROW_A/B`, `COL_A/B`) **and** both mixed types
(`ROW_B_COL_A`, `ROW_A_COL_B`) run on the native factory and are sim-certified **through the op itself**
(`test_binary_ng_bcast.py`), not just the standalone LLK test — see
`qualification/QUASAR_LLK_GAPS.md` Table 3 for the primitive-level (`unary_bcast`) status. On Quasar the Metal 2.0
factory runs them only with `TTNN_QSR_NATIVE=0`.

- **Mechanism (native factory):** a ROW operand is expanded per tile; a COL or SCALAR operand is expanded once into
  a held ring. In a mix, the ROW operand is expanded per tile and the COL operand is held. In bf16 and MX the
  compute expands the operand with `unary_bcast`. In fp32 the reader expands it in software inside
  `scoped_write_lock`, and the compute copies it.

- **Mechanism (single-operand):** `unary_bcast<BroadcastType::{ROW,COL,SCALAR}>` all lower to the MOVB2D
  srcB→dest datacopy, differentiated only by broadcast constants (`dst_lo`/`bcast0`/`srcb_col_inc`); there
  is no `ELWADD` on the `unary_bcast` path.
- **Mechanism (mixed, both directions) on the Metal 2.0 factory (`TTNN_QSR_NATIVE=0`):** a HYBRID, deliberately
  NOT a third `unary_bcast` pass. The ROW
  operand goes through compute `unary_bcast<ROW>`; the COL operand is software-filled by the reader
  (`FILL_TILE_WITH_FIRST_COLUMN`, `reader_row_col_mixed_bcast_dfb.cpp`), delivered once per tile-row and
  reused across the row — a reader/compute load-balance that keeps compute at 2 LLK passes. The reader fill
  must use a COHERENT store (the non-cacheable L1 alias): the Quasar DM core's write-back L1 D$ is
  incoherent with the TL1 SRAM the compute consumer reads, so a plain cacheable fill is invisible to the
  consumer and can later evict over the neighbor DFB. **Open gap (Metal 2.0 kernels only):** that store is
  coherent but **not ordered** against the credit `push_back` publishes — known, unmitigated, `TODO(#51291)` (§4).
- **Design constraint:** there is no mid-program bcast-type/format switch API (the WH/BH-only
  `reconfigure_unary_bcast` was removed) — each broadcast type is brought up via its own `unary_bcast_init`,
  not a runtime reconfigure.
- **Ops:** add/subtract (FPU) + multiply/divide/maximum/minimum (SFPU).
- **Layouts:** interleaved **and** sharded operands **and** mixed a/b/out layouts — full per-operand layout
  independence. The native factory borrows each operand where it sits; the Metal 2.0 factory reads a sharded
  broadcast operand over the NoC (sharding-aware `TensorAccessor`), not by borrowing.
- **Activation fusion:** lhs/rhs/post × `relu`/`gelu`/`tanh`/`sigmoid` compose with broadcast (`relu` uses
  the SFPU post chain; the PACK_RELU fast path is disabled under subtile broadcast).
- **Validation (ttsim, week of 2026-12-07):** 134 broadcast cases passed, 0 skipped (`test_binary_ng_bcast.py`);
  125 no-bcast regression cases passed and 2 expected failures (`test_binary_ng_no_bcast.py`).
- **Two facts that make this work:** the `bcast.h` Quasar `unary_bcast` branch does not reference
  `DataFormat::UInt32` (Quasar has no uint32 device format — its 32-bit formats are `Float32`/`Int32`; the
  enum slot WH/BH use for `UInt32` is `MxFp4_2x_B` on Quasar) · the Quasar bcast compute inserts
  `pack_init` under `#ifdef ARCH_QUASAR` after `pack_reconfig_data_format`, which is gasket-only on Quasar
  (§4).
- **Both mixed directions ship.** On the Metal 2.0 factory, `ROW_A_COL_B` and `ROW_B_COL_A` use the same
  primitives and the same hybrid kernel pair, differing only in which operand the `unary_bcast<ROW>` result (`llk_post`)
  feeds — the binary `srcA` for `ROW_A_COL_B`, `srcB` for `ROW_B_COL_A`.
- **Still deferred:**
  - Tensor-scalar (`add(t, 5.0)`) is a separate, now-supported path (§7) — a scalar operand is always
    `SubtileBroadcastType::NONE`, so it never engages subtile broadcast and has no interaction with this
    section.
  - fp32 subtile broadcast runs native: the reader expands the operand in software. Since PR #63990 the LLK
    `unary_bcast` takes a 32-bit operand that unpacks to Dest; tt-metal#69203 (open) tracks the switch. int32 is
    not admitted.
  - On the Metal 2.0 factory, natively-borrowed all-sharded subtile broadcast is **unreachable** (the native
    factory borrows each operand where it sits): `is_native_L1_sharding`
    requires the broadcast operand to be *unsharded*, so `all_borrowed` can't hold for a broadcast pair
    (the `num_tiles_per_cycle == 1` guard on the bcast branch is therefore never exercised for
    broadcast). A borrowed sharded-broadcast path needs `is_native_L1_sharding` to recognize "both
    operands sharded, one a subtile broadcast" — structurally different for the `_A` vs `_B` families. A
    sharded broadcast operand already works today via the NoC-read path (see layouts, above).
  - WH/BH execution of this broadcast path is unverified — validated on the QSR sim only; the v2 kernels
    are ports of the WH/BH `kernels_ng` reference.
  - Other `DataFormat::UInt32` references under `hw/inc/api/compute/**` should be audited for
    `!ARCH_QUASAR` guarding — `bcast.h` was the only offender in this op's include closure.

## 7. Tensor-scalar (`add(t, 5.0)`) — validated on Quasar

On Quasar tensor-scalar runs native. The gate takes a missing b as one value for the whole op (VALUE). The reader
fills one full tile of `in1` per compute thread from the packed scalar, inside `scoped_write_lock`. The Metal 2.0
`is_scalar` branch below runs only with `TTNN_QSR_NATIVE=0`.

On the Metal 2.0 factory, tensor-scalar (`ttnn.experimental.quasar.<op>(tensor, python_scalar)`) is wired via
a dedicated `is_scalar` early-return in `matches_metal_v2_slice` (`binary_ng_device_operation.cpp`) — a
different admission path from the tensor-tensor / subtile-broadcast one above, since there is no `b`
tensor and a scalar never subtile-broadcasts (`SubtileBroadcastType::NONE` always).

- **Mechanism (Metal 2.0 factory):** with no `b` tensor, the writer becomes the producer of the RHS input DFB
  (`in1`) and fills it ONCE with the packed scalar via a coherent store — the non-cacheable L1 alias on Quasar DM
  cores, because the DM core's write-back L1 D$ is incoherent with the TL1 SRAM the compute consumer
  reads, so a plain cacheable fill would leave the consumer reading zeros or corrupt a neighbor DFB (WH/BH
  keep the plain fill; the alias offset is 0 there — the same coherence idiom the mixed subtile-broadcast
  reader uses for its COL-operand fill, `reader_row_col_mixed_bcast_dfb.cpp`, §6). That store is coherent
  but **not ordered** against the credit — known, unmitigated in the Metal 2.0 writer, `TODO(#51291)` (§4); the
  native reader fences its fill. The reader produces
  `in0` only. The compute waits on `in1` once, outside its per-chunk loop,
  and reuses tile index 0 for every LHS tile — fill-once, reuse-many, not a per-tile re-materialize.
- **Ops / dtypes:** add/subtract (FPU for bf16, SFPU for fp32) + multiply/divide (SFPU). All four ops are
  SFPU for fp32 on Quasar (`is_binary_sfpu_op` is dtype-aware), so the derived scalar RHS format equals `a`
  for every fp32 op; bf16 add/subtract stay FPU but still derive a bf16 RHS == `a`. The gate additionally
  requires the derived RHS format to equal `a` (an fp32 FPU-only op would derive a bf16 RHS and is not
  supported) and 32×32 tiles.
- **Layouts:** interleaved and sharded LHS. A scalar never triggers the borrow path — `borrow_shards`
  requires all three operands sharded, and a scalar has no `b`, so `b_shard_volume`/`b_sharded` is
  unconditionally false; a sharded `a` (and output) is read/written over the NoC via its sharding-aware
  `TensorAccessor`, the same reader/writer code the interleaved case uses.
- **Activation fusion:** LHS (pre) activations compose with the scalar RHS (`PREPROCESS(LHS, ...)` runs
  before the binary op, identical in structure to the no-broadcast kernels' lhs-activation self-loop). The
  scalar RHS itself carries no activation chain (there is no `b` to pre-process).
- **Validation:** 27 scalar cases passed on ttsim (`test_binary_ng_scalar.py`, week of 2026-12-07), among them bf16
  add/subtract/multiply/divide interleaved, fp32 all four ops interleaved, sharded LHS (add + multiply),
  LHS `relu` (add + multiply).
- **Still deferred:**
  - **int32 tensor-scalar** — the gate's format-derivation rule would admit int32 (int add/mul are SFPU, so
    the derived RHS format is int32 == `a`). But the factory sets unpack-to-Dest only for `Float32`, so Int32 would
    unpack through SrcA, which Quasar does not support. With the refusal lifted, ttsim v1.18.0 stops scalar add and
    multiply with `UnimplementedFunctionality: check_unpack_formats` (2026-12-15). So the `is_scalar` branch
    excludes every int32 op, as the tensor-tensor no-broadcast branch does (§2), and the native gate admits int32
    only as a plain tensor-tensor add.
  - **maximum / minimum tensor-scalar** — not deferred: they run on Quasar. Their `ttnn.experimental.quasar`
    scalar overloads (`binary_composite_op.cpp`) route through `ttnn::operations::unary::detail::unary_impl` with
    `UnaryOpType::MAXIMUM`/`MINIMUM` and never call `invoke_binary_ng`, so this factory is never consulted for
    them. The unary op now has a Metal 2.0 program factory that runs on Quasar: `maximum(t, 0.25)` and
    `minimum(t, 0.25)` are exact in bf16 and fp32 (0 of 4,096 elements wrong each; ttsim v1.18.0, 2026-12-15).
    No reroute is needed. These scalar overloads also ignore `dtype`, where production retypes the result after
    the compare; the
    tensor-tensor `maximum` and `minimum` pass `dtype` to the op. So a tensor-tensor call with a `dtype` that the
    gate does not admit (for example `maximum(bf16, bf16, dtype=float32)`: MAXIMUM is not a widening op) is now
    refused, where the base dropped `dtype` and returned a's dtype.
  - **row-major-scalar** — runs through the front end, as row-major tensor-tensor does (§1): the front end tilizes
    the row-major tensor and untilizes the result. **quantization-scalar** — same disposition as its tensor-tensor
    counterpart (§1): the `is_scalar` branch's `is_quant_op` check makes it throw. where with a scalar is not a
    tensor-scalar op here: its tensor value is b, and the scalar is a third operand (§1).

## 8. Scalar as the left operand (`add(5.0, t)`) — not ported  [PORT]

Production `binary_ng` carries a `scalar_is_lhs` attribute that lets the compute kernel evaluate
`op(scalar, tensor)` while the tensor keeps operand slot `a`. It is in the program hash (it selects a
different compiled kernel, unlike the scalar value, which is a patchable runtime arg) and it emits a
`SCALAR_IS_LHS` define that both scalar compute kernels read. This fork has neither the attribute nor the
define.

- **Reachability:** none today. `ttnn.experimental.quasar.<op>` exposes no scalar-first overload, so the
  configuration cannot be requested and there is no silent-wrong path.
- **Risk on sync:** a mechanical rebase of this fork onto the production kernels would pick up the
  `SCALAR_IS_LHS` branches while the fork's device op never sets the attribute. The define would compile to
  `0` and any scalar-first call arriving later would run with its operands the wrong way round — `5.0 - t` returning `t - 5.0`. Silent
  and dtype-independent, since operand order is not a numerical property.
- **What porting needs:** the attribute plus its hash entry, the define, the activation swap in
  the program factory (the caller's activation lists and the op-derived `process_lhs`/`process_rhs` are both stated
  against the mathematical operands, so both invert onto the physical DFBs), and the operand swap in both
  scalar compute kernels. The FPU kernel needs it at the format setup and LLK init too, not just the op
  call, because its operands are unpacked straight into srcA/srcB.
- **Disposition:** do not sync the scalar compute kernels from production without porting the attribute in
  the same change. Class (C) — no LLK work implied.

## Priorities

1. **Unpack Int32 to Dest** (§2, §7) — int32 needs unpack-to-Dest for `Int32` in the factory that runs it. The
   Metal 2.0 factory's `set_unpack_mode` sets it only for `Float32`, so Int32 would unpack through SrcA, which
   Quasar does not support; both of its gate branches exclude int32, and the native gate admits int32 only as a
   plain tensor-tensor add, which runs on SrcS (§2). Then validate the other int32 adds and multiply on ttsim and
   lift the refusal.
2. **Remaining class-(C) coverage** (§5) — int `add`/`mul`, once int32 runs and is validated (Priority 1). No LLK
   work.
3. ~~**Reroute `maximum`/`minimum` tensor-scalar**~~ (§7) — obsolete. Their `ttnn.experimental.quasar`
   overloads still call the unary op (`UnaryOpType::MAXIMUM`/`MINIMUM`), not `invoke_binary_ng`, but the unary op
   now runs on Quasar, and both are exact in bf16 and fp32 (ttsim v1.18.0, 2026-12-15). Nothing to do.
4. **Port `scalar_is_lhs`** (§8) — required before the scalar compute kernels are next synced from
   production, or a scalar-first call silently returns the operands the wrong way round. No LLK work.

## Systemic lesson

Every Quasar "gap" audited this session was an **op/port/coverage matter**, not a sim/LLK/arch wall — the
CB→DFB mirror assumed WH/BH had fully-ported Quasar primitives. On Quasar the descriptor path can't run,
`*_with_dt` reconfig is a no-op, `pack_reconfig` is gasket-only, and one SFPU op (xlogy) has no Quasar
ckernel — but many primitives the op never exercised (§5) already work. Treat "it's a
sim/LLK/arch gap" as a hypothesis to disprove with an instruction-level trace and a matrix lookup, not a
conclusion.
