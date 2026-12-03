# epilogue_sfpu_fast: a faster fp32 addcmul epilogue at the same precision

Profiled on BH p300c, 1350 MHz, 2026-12-03, base commit 05d16e825bb.

## Finding
The fused epilogue (`out = R + s * Z * g`, fp32 DEST) costs about 393 cycles per tile. That matches the op's
~400 cycles per tile, but the cost is not in the SFPU. Without the SFPU pass the same loop still costs 320 cycles per tile. The cost is
the per-tile work of the eltwise chain. The chain re-inits three different elements on every tile: CopyTile Z, UnaryBcast g and
CopyTile R. That is three unpack + math MOP re-programs plus two srcA format switches (fp32 to bf16 and back). It cannot
hoist them because their math MOPs differ. On top of that, the 3-operand SFPU pass reads the row-constant gate from DEST
on every row.

## Bench (`test_epi_bench.py`, `epi_bench.py`, `kernels/`)
The bench runs on one core with every operand in L1 (sharded). It runs only the compute kernel, 8 passes over a 13 x 12 fp32 block
per launch. Run it with:

    EPI_CELLS="focus:base,macro;focus_mat:macromat" ./run.sh <tag>

| method | what | cyc/tile | prec (PCC / relRMS vs fp64) | max diff vs base |
|---|---|---:|---|---:|
| base | the op's chain (CopyTile, UnaryBcast<Row>, CopyTile, Addcmul) | 392.6 | 0.9999986 / 0.00168 | 0 |
| cust3 | raw loop, library `addcmul_tile` | 343.5 | same | 0 |
| lreg2 | raw loop, gate in LREGs (sfpi) | 334.8 | same | 0 |
| lreg2ni | + R reuses Z's copy MOP | 294.6 | same | 0 |
| lreg2mat | gate materialized, 1 hoisted copy_init | 255.4 | same | 0 |
| **macro** | srcB bcast gate + SFPLOADMACRO pass | **226.5** | same | 0 |
| **macromat** | materialized gate + SFPLOADMACRO pass | **201.9** | same | 0 |
| fpuacc4 | ELWMUL HiFi4 accumulating Z*g onto R, no SFPU | 169.6 | 0.9999985 / **0.00175** | 0.0625 |
| fpuacc2 | same at HiFi2 | 159.5 | 0.9999949 / **0.00364** | 0.0625 |
| u2d Z (lreg2) | partials UnpackToDestFp32 | 439.9 | 0.9999986 / 0.00166 | n/a (slower) |

The fpu* options trade precision: the FPU product is not exact even at HiFi4. Do not graduate them.

## Op copy (`op_copy/`, `test_op.py`, `run_op.sh`)
The op copy adds the compute define `GM_EPI_FAST` (raw loop, `kernels/epi_sfpu.hpp`) and the host knob `EPILOGUE_FAST`
(2 by default):
- **2**: a bf16 broadcast gate is materialized by the reader with the existing `GM_GATE_ROW_REPLICATE`.
- **1**: everything else: a bfp8/bfp4 broadcast gate, a full gate, an fp32 gate. These run with no reader change.

`test_op.py` runs the real op and the copy on the same inputs in one session:

    ./run_op.sh <tag> -k "L0_ or L1_"

## How to graduate
1. Copy `op_copy/kernels/epi_sfpu.hpp` into `kernels/` and fix the include path in the compute kernel.
2. Port the `GM_EPI_FAST` block of `op_copy/kernels/..._compute.cpp`: the `epi_sfpu_pass`,
   `addcmul_epilogue_fast_loop` and `addcmul_epilogue_fast` functions, plus the dispatch in `kernel_main`.
3. Port the host block that sets `GM_EPI_FAST` / `GM_GATE_ROW_REPLICATE`. Mode 2 applies only to a bf16 broadcast gate that
   does not go to DEST. The reader replication is format-generic for 16/32-bit tiles, so no reader edit is needed.
   Update its comment, which still says "float32 only".
4. Remove `EPILOGUE_TWO_SLOT` / `GM_EPI_TWO_SLOT`, or keep it exclusive. It is incompatible with `GM_EPI_FAST`.
5. Raw-LLK justification for the verifier: the code bypasses `compute_kernel_lib::eltwise_chain` with
   `CopyTile` / `UnaryBcast` / `Addcmul`.
   - The chain cannot hoist the heterogeneous per-tile inits.
   - It cannot reuse one copy MOP for two CBs that differ only in srcA format.
   - `Addcmul` has no way to say "this operand is row-constant per face": the gate goes in LREGs.
   - The chain has no SFPLOADMACRO / replay pass.
