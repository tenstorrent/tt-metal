# matmul_block_k — one LLK call for a block matmul's K loop, and the Blackhole row MOP

**Difficulty:** ⭐ T1  ·  **Concept(s):** K-step batching (`matmul_block` per K step vs one `matmul_block_k`) × the row MOP
**First profiled on:** BH p300c · 2026-12-14 · `ed61244809b`

> Reading order: [`../master.md`](../master.md) → **this file** → run the CLI, and read the code only if you need to.

## The problem
A block matmul builds each `sb_h × sb_w` output subblock by accumulating `Kt` inner-dimension steps into
DEST, usually with a loop that calls `matmul_block` once per K step. The compute API offers two
alternatives: `matmul_block_k`, which runs all `Kt` steps in one call, and a `row_mop` template flag
(Blackhole only) that runs one math MOP per row of output tiles instead of one per tile. All of them give
the same result bit for bit. Which ones make the matmul faster, and when?

## What this isolates — and how
- **Concept:** two choices about how the math thread issues the matmul, crossed:
  - **K-step call.** `matmul_block` per K step vs one `matmul_block_k` call. The unpacks and the math MOPs are
    the same; `matmul_block_k` removes the math thread's per-call bookkeeping for every K step but the first.
  - **MOP shape.** The per-tile MOP launches once per output tile, and the core writes each tile's DEST offset
    and issues separate source-register clears. The row MOP launches once per row of tiles (the tiles that
    share one held operand tile); the last MVMUL of each tile steps DEST to the next tile and does the clears.
  - **Interaction.** Each row-MOP call sets up and restores the address modifier for its tile-to-tile DEST step;
    with `matmul_block_k` that happens once per subblock instead of once per K step. With a one-row subblock
    (`1×N` or `N×1`) the DEST offset is also written once per subblock.
- **Isolation setup:** *pure compute*. A `[M,K]`, B `[K,N]` and C `[M,N]` are sharded in L1 on a **single
  Tensix core**, with no reader or writer kernel. Every variant runs the same subblock order, unpacks and
  MVMULs, and its C must match the baseline bit for bit (asserted). Time scales with math fidelity
  (LoFi : HiFi2 : HiFi3 : HiFi4 ≈ 1 : 2 : 2.9 : 3.8), so the kernel is math-bound and math-thread overhead shows.
- **Why it's kernel-level:** which call and which MOP the compute kernel uses is the kernel author's choice.

## The methods being compared
| Variant | K loop | MOP | Why it should differ |
|---|---|---|---|
| `block_loop` *(baseline)* | `matmul_block` per K step | per tile | — |
| `block_k` | one `matmul_block_k` | per tile | per-call bookkeeping once per subblock instead of once per K step |
| `block_loop_row_mop` | `matmul_block<true>` per K step | per row | fewer MOP launches, DEST writes and separate clears; one address-modifier setup per K step |
| `block_k_row_mop` | one `matmul_block_k<true>` | per row | both; one setup per subblock, and one DEST write per subblock when it is one row |

`row_mop=true` does not compile off Blackhole, so the example refuses the row-MOP variants there and the
tests skip them.

## CLI — measure your own shapes/params
```bash
python -m ttnn.operations.examples.matmul_block_k [options]
```

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--variant` | `{all,block_loop,block_k,block_loop_row_mop,block_k_row_mop}…` | `all` | which method(s) to run and compare |
| `--trials` | int | `3` | measured passes per variant (median) |
| `--kernel-iters` | int | `10` | in-kernel repeats of the whole matmul (steady state) |
| `--report` | path | *(print only)* | also write the report to this file |
| `--mt` / `--nt` | int | `8` / `8` | output size in tiles |
| `--kt` | int | `16` | inner dimension in tiles = K steps per subblock |
| `--subblock` | `HxW…` | `1x1 1x2 1x4 2x2 4x1` | output subblocks to sweep (must fit DEST) |
| `--fidelity` | `{LoFi,HiFi2,HiFi3,HiFi4}…` | `LoFi HiFi2 HiFi3 HiFi4` | math fidelities to sweep |
| `--bf16-dest` | flag | off | 16-bit DEST (8 tiles) instead of fp32 DEST (4 tiles) |

```bash
# baseline vs the recommended variant on a deeper K
python -m ttnn.operations.examples.matmul_block_k --variant block_loop block_k_row_mop --kt 32 --fidelity HiFi2
```

## Measured result
*Illustrative — see the **First profiled on** stamp; re-run the CLI for your box.* Every number in the table is in
[`report.md`](report.md) (fp32 DEST, the predefined sweep) or [`report_bf16_dest.md`](report_bf16_dest.md)
(bf16 DEST, `1×8` and `2×4` subblocks).

```
matmul_block_k  box=P300_X2  arch=BH  cores=1  single-core sharded-L1  M=8t N=8t K=16t  fp32 DEST  kernel-iters=10  N=3
  block_loop = ns per C = A @ B (1024 tile-matmuls); the rest are speedups over it; std 0.0% on every row
  subblock fidelity  MVMULs/call  block_loop  block_k  block_loop_row_mop  block_k_row_mop
  1x1      LoFi          16          21645    1.134x        0.863x             1.134x
  1x1      HiFi2         32          27287    1.000x        0.903x             1.081x
  1x1      HiFi3         48          39415    1.000x        0.930x             1.055x
  1x1      HiFi4         64          51538    1.000x        0.946x             1.041x
  1x2      LoFi          32          13738    1.000x        0.904x             1.022x
  1x2      HiFi2         64          26616    1.000x        0.974x             1.072x
  1x4      LoFi          64          13435    1.000x        0.948x             1.012x
  1x4      HiFi2        128          26328    1.000x        1.016x             1.067x
  1x4      HiFi3        192          38466    1.000x        1.011x             1.045x
  1x4      HiFi4        256          50602    1.000x        1.008x             1.034x
  2x2      LoFi          64          13648    1.000x        0.962x             1.027x
  2x2      HiFi2        128          26523    1.000x        1.015x             1.059x
  2x2      HiFi3        192          38660    1.000x        1.011x             1.040x
  2x2      HiFi4        256          50796    1.000x        1.008x             1.030x
  (4x1 matches 1x4; bf16 DEST 1x8 / 2x4 follow the same pattern)
```

**Reading of the result:**
- **`matmul_block_k` alone helps only when a call has very little FPU work.** At `1×1` LoFi a call issues
  16 MVMULs, fewer cycles than the math thread's per-call bookkeeping (a throttle-flag read from L1, a branch,
  the call setup), so the FPU waits between calls. One call for all K steps removes that wait: **1.134×**.
  From 32 MVMULs per call up, the bookkeeping overlaps the FPU work and the gain is 1.000×.
- **The row MOP saves per tile and costs per call.** It saves ~1.4–1.5 ns per output tile at HiFi2 and
  HiFi4, which fits the per-tile MOP's separate source clear after each tile's fidelity phases, and ~0.7 ns per
  row of tiles at LoFi, which fits the separate end-of-row clear. Each row-MOP call also programs the address
  modifier for its tile-to-tile DEST step on entry and restores it before returning: 3.6–4.5 ns per call.
  Programming that modifier once at init instead (an LLK edit outside this example) gives the row-MOP variants
  back their gains (`block_loop_row_mop` 1.054× at `1×1` LoFi, 1.057× at `1×1` HiFi2), which separates the two.
- **Called per K step, the row MOP pays that cost every K step and mostly loses:** 0.863–0.980× at LoFi and
  0.903–0.986× at HiFi with 1–2 tiles per call. Only 4 or more tiles per call at HiFi save more than the call
  costs: 1.008–1.038×.
- **Called through `matmul_block_k`, it pays the cost once per subblock and gains everywhere:** 1.059–1.081× at
  HiFi2, 1.040–1.055× at HiFi3, 1.030–1.041× at HiFi4, 1.006–1.027× at LoFi (1.134× at `1×1` LoFi, all of it
  from `matmul_block_k`). One-row subblocks also write the DEST offset once per subblock instead of once per K
  step, ~0.7 ns per K step at HiFi2 and HiFi4 (measured with the modifier programmed at init).
- **`block_k_row_mop` is the fastest variant, or within 0.01% of it, in every case measured.**
- **Where it applies:** a matmul whose critical path is the math thread (operands already in L1, the unpacker
  keeping up). If the matmul waits on DRAM or the NoC, the gain shrinks to the math share of the critical path.

## Using it in a kernel
```cpp
// before: one call per K step
matmul_block_init(in0, in1, transpose, ct, rt, kt);
for (uint32_t k = 0; k < kt; ++k) {
    matmul_block(in0, in1, in0_idx + k, in1_idx + k * in1_row_tiles, dst, transpose, ct, rt, kt);
}

// after: one call for all K steps, with the row MOP on Blackhole
#ifdef ARCH_BLACKHOLE
constexpr bool row_mop = true;
#else
constexpr bool row_mop = false;
#endif
matmul_block_init<row_mop>(in0, in1, transpose, ct, rt, kt);
matmul_block_k<row_mop>(in0, in1, in0_idx, in1_idx, dst, transpose, ct, rt, kt, /*k_steps=*/kt,
                        /*in1_k_stride=*/in1_row_tiles);
```
- Use `row_mop` only with `matmul_block_k`. `matmul_block<true>` per K step pays the row MOP's per-call setup
  every K step and is slower than the per-tile MOP at LoFi and for subblocks of 1–2 tiles.
- `matmul_block_k` steps in0 by one tile per K step and in1 by `in1_k_stride` tiles: the in0 block must be
  row-major with `kt` tiles per row.
- With the row MOP, pass the same `row_mop` and the init's `ct`/`rt` on every call; the MOP is built for them
  and only an LLK assert checks it. A narrower last subblock needs its own init.
- Full 32×32 tiles only.
- Any other op between matmul calls reprograms address modifiers the row MOP owns: run
  `matmul_block_init<row_mop>` again before the next matmul.
- A kernel built with `MM_THROTTLE > 0` runs the throttled per-tile MOP and ignores `row_mop`.
- Only Blackhole was measured. Off Blackhole there is no row MOP, and `matmul_block_k` takes a different code
  path whose speed this example has not measured.

## Run the predefined sweep (regenerates `report.md`)
```bash
MBK_REPORT=ttnn/ttnn/operations/examples/matmul_block_k/report.md scripts/run_safe_pytest.sh --run-all \
    tests/ttnn/unit_tests/operations/examples/test_matmul_block_k.py::test_matmul_block_k_device_perf

# report_bf16_dest.md
python -m ttnn.operations.examples.matmul_block_k --bf16-dest --subblock 1x8 2x4 \
    --report ttnn/ttnn/operations/examples/matmul_block_k/report_bf16_dest.md
```
Correctness: every variant computes C and matches the baseline bit for bit, with LLK asserts on. `--dev`
together with the device profiler overflows the BRISC firmware, so turn the profiler off for it:
```bash
TT_METAL_DEVICE_PROFILER=0 scripts/run_safe_pytest.sh --dev --run-all \
    tests/ttnn/unit_tests/operations/examples/test_matmul_block_k.py::test_matmul_block_k_correctness
```

## Code
`program_descriptor_with_inline_kernels.py` holds one compute kernel; compile-time args pick the K-step call,
`row_mop` and `transpose`. The variants differ only in the `if constexpr (k_steps_call)` block of the subblock loop.
