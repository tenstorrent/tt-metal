# FFT implementation notes

These notes describe the code in `ttnn/cpp/ttnn/operations/experimental/fft/` as it is in this tree. The public entry points are `ttnn.experimental.fft` and `ttnn.experimental.ifft`. On this tree the preflight in `fft.cpp` accepts Wormhole B0 only.

The last dimension is the transform length `N`. Leading dimensions are a batch. Their product is called `B`. `B` must be a positive power of two. The layout must be `ROW_MAJOR`. The dtype is fp32 or bf16.

## What is on the chip

A Wormhole Tensix core has:

- **L1.** About 1.5 MB of local memory. Circular buffers (CBs) live here. One fp32 tile of 1024 elements is 4 KB. Real and imag are stored as two tensors, so one complex row of length 1024 is 8 KB.
- **DRAM.** The input, the output, and the twiddle tables live here. A row is one DRAM page. Page size is `N * elem_bytes` (4 bytes for fp32, 2 for bf16). Wormhole has 12 DRAM banks.
- **NoC.** The network that moves bytes between DRAM and a core's L1, and between two L1 addresses on the same core. The FFT kernels use `noc.async_read` and `noc.async_write`, then a barrier. They do not multicast a row to other cores. Each core reads and writes only its own rows.
- **BRISC0.** The reader. It pulls a row and the twiddles from DRAM into L1.
- **Compute.** The butterfly (radix-2 Stockham) on the values sitting in L1.
- **BRISC1.** The writer. It stores the finished row back to DRAM. For bf16 it first keeps only the top 16 bits (`>> 16`), which truncates.

One core holds **one row** in its state buffer. The next row is not read until that row is written. DRAM read, compute, and DRAM write do not overlap.

## How a call is routed

`fft()` in `fft.cpp` picks one path. `B` is the product of every dimension except the last.

| Condition | Path |
|---|---|
| Power-of-two `N` in `[2, 1024]`, power-of-two `B` | `prim::fft`. One core if `B = 1` (`SingleTileStockham`). Many cores if `B > 1` (`BatchedStockham`). |
| Power-of-two `N` in `(1024, 2^20]`, power-of-two `B` | `fft_two_pass`. Two radix passes of length at most 1024, plus transposes. |
| Power-of-two `N` in `(2^20, 2^30]` | `fft_three_pass_auto`. Three radix passes. |
| Not a power of two, and the Bluestein length `M = next_pow2(2N-1)` is at most `2^30`, and the padded row fits | `bluestein_dispatch`. |
| Anything else | `TT_FATAL` before any twiddle table is built. |

`ifft` uses the same table. The small path (`N <= 1024`) cannot run an inverse Stockham kernel, so it uses a swap trick through `fft_radix_pass` and scales by `1/N`. Larger inverse paths swap the real and imag halves and fold `1/N` into the last writer. Both swaps are C++ relabels. They do not launch a kernel.

## What happens for a given N

### N = 256, B = 1, fp32 (Stockham, one core)

Example shape `(256,)` or `(1, 256)`.

1. Host builds a Stockham twiddle table of `log2(256) = 8` tiles, each 1024 floats, and uploads it to DRAM once. Later calls of the same `N` reuse that table.
2. One Tensix core runs.
3. **NoC DRAM read.** BRISC0 reads the real page and the imag page (or a zero imag buffer) into the L1 state CBs. Each page is `256 * 4 = 1 KB`.
4. Bit-reverse in L1. No DRAM.
5. Eight radix-2 stages. At the start of every stage the reader issues another **NoC DRAM read of that stage's twiddle tile**, even though the table does not change. Early stages move pairs with scalar L1 stores. Once a block is at least 64 bytes (`kScalarCutoff`), the reader uses a NoC write from one L1 address to another on the **same core** (`async_local_memcpy`). That is not a hop to another core.
6. **NoC DRAM write.** BRISC1 writes the finished real and imag rows back to DRAM.
7. The core then stops. A single transform never uses the other 63 cores.

bf16 is the same, except the NoC read is 2 bytes per element into a staging CB, then a shift into fp32 in L1. The writer shifts back and truncates.

### N = 1024, B = 1

Same path as N = 256. This is the largest length that fits in one tile, so it is still one core and one row. There are 10 stages, and the twiddle row is read from DRAM at every stage. Measured on Wormhole (review, eager, fp32): about 424 µs, slower than one CPU thread.

### N = 1024, B = 64

Same kernel, but `BatchedStockham` splits the 64 rows across a power-of-two core grid, up to 64 cores. Each core loops over its rows one after another. Cores do not exchange butterflies. Each core still re-reads twiddles from DRAM for every stage of every row. Measured: about 449 µs for the whole batch, about 146 M points/s. Throughput stays near that once all 64 cores are busy. More batch does not make one row faster.

### N = 4096, B = 1, fp32 (two-pass)

`4096 = 64 * 64`, from `pick_factorization`: `N2 = 2^(log2(N)/2)`, `N1 = N/N2`. Both factors are in `[32, 1024]`.

The row is 16 KB, under the 64 KB rebank threshold, so the reshapes are ordinary `ttnn.reshape` copies rather than `rebank_rm`.

Device launches, in order:

1. Reshape `(1, 4096)` to `(64, 64)`.
2. `transpose_rm`. **NoC:** read the matrix from DRAM, transpose through L1, write DRAM.
3. `fft_radix_pass` of length `N1 = 64`, with the Cooley–Tukey twiddle baked into this pass. **NoC:** each of the 64 short rows is read from DRAM, transformed in L1, written to DRAM. Twiddles are read from DRAM per stage.
4. Transpose back. Another full DRAM round trip.
5. `fft_radix_pass` of length `N2 = 64`, no extra twiddle.
6. Final transpose, then reshape to `(1, 4096)`.

So one logical FFT is many kernel launches, and the full complex buffer crosses DRAM for every transpose. Nothing is fused across passes. Measured: about 870 µs.

### N = 32768, B = 4, fp32, rank 3 such as `(2, 2, 32768)`

`B = 2*2 = 4`, which is a power of two, so two-pass is legal. `N1` and `N2` are still the balanced split of 32768.

A row is `32768 * 4 = 128 KB`, which is above `kRebankThresholdBytes` (64 KB). A normal reshape would park that page in an L1 circular buffer and overflow the 1.5 MB L1, because the FFT CBs already use several hundred KB. So:

- The split uses `rebank_rm`: **DRAM read of a 1024-element chunk, DRAM write of a shorter page.** The CB is a few KB, not the whole row.
- The merge at the end uses `rebank_rm_merge`, which returns a flat `(B, N)` tensor. The host then reshapes that view back to `(2, 2, 32768)`. That restore is metadata when the last dimension stays `N`.

bf16 at this `N` is `32768 * 2 = 64 KB`, which is not above the threshold, so bf16 `(2, 2, 32768)` takes the ordinary reshape path.

### N = 65536 and N = 2^20

Still two-pass, as long as `N` is a power of two and at most `2^20`. Both factors stay at most 1024.

- fp32 page is 256 KB at `N = 65536` and 4 MB at `N = 2^20`. Both use rebank.
- bf16 page is 128 KB at `N = 65536` and also uses rebank.
- Each transpose is still a full DRAM read and a full DRAM write of both halves.
- One row is still one core's state buffer. A batch of rows is split across up to 64 cores.
- Measured throughput stays about 31–37 M points/s. Time grows linearly with batch. Trace capture did not change the time, so the cost is these kernels, not host dispatch.

### N = 2^21 up to N = 2^30

Three-pass. `pick_three_factorization` splits `N` into `N1 * N2 * N3`, each a power of two in `[32, 1024]`.

The device chain is three `fft_radix_pass` launches and several `transpose_rm` launches. Between pass 1 and pass 2, `apply_twiddles_xl` multiplies by a twiddle that is **computed on the core** from a small delta table, instead of storing an `N`-long table in L1. That is the only streaming twiddle in the op. Pass 2 can also fold its twiddle into `fft_radix_pass`.

Every transpose is still DRAM to L1 to DRAM. The three FFT passes do not share L1.

Above `2^30` there is no four-pass path. The call is rejected.

### N = 100 (Bluestein, not a power of two)

Bluestein rewrites a length-`N` DFT as a convolution of length `M = next_pow2(2N - 1)`. For `N = 100`, `M = 256`.

Cached once per `(device, N, dtype)` in DRAM: chirp vectors of length `N`, and `FFT(b_cyc)` of length `M`.

Each call then launches:

1. `complex_mul` of the input with the chirp. **NoC:** read A and B from DRAM, multiply in L1, write DRAM. Rows are split across a power-of-two number of cores. Unlike Stockham, `complex_mul` may use one core when the row count is odd.
2. Pad to `(B, M)`.
3. `fft` of length `M`. Here `M = 256`, so this inner call is the small Stockham path.
4. `complex_mul` with the cached `FFT(b_cyc)`.
5. `ifft` of length `M`.
6. Slice back to `N`.
7. `complex_mul` with the post chirp.

The inner FFT of a small `M` is itself not fused with the multiplies. Each step returns to DRAM.

### N = 44100, fp32

Not a power of two. `M` would fit, but steps 1 and 7 pad the row up to the next multiple of 1024 when `N` is not divisible by 1024. `44100` pads to `45056`. That padded row times 4 bytes is about 176 KB, and `ttnn.pad` wants a circular buffer about 17 times the page, which does not fit in L1.

`ensure_bluestein_row_fits` rejects this **before** any kernel runs. The rule is:

- fp32: if `N` is not a multiple of 1024, `N` must be at most 16384.
- bf16: if `N` is not a multiple of 1024, `N` must be at most 32768.
- Any larger `N` is allowed when `N` itself is a multiple of 1024, because that path chunks by 1024 and does not use the fat pad buffer.

### N = 4096, B = 3

Two-pass and Stockham both require a power-of-two batch, because the core grid is sized to a power of two and rows are divided evenly. `preflight_fft_input` rejects this before `get_cached_batch_plan`. The old code built the twiddle table first. For `N = 4096` that wrote 2048 values into a 1024-wide tile and corrupted the heap. The check is now a `TT_FATAL`, which logs one critical line and throws.

### TILE layout, any N

Rejected in preflight. The readers assume row-major pages. A TILE `(1, 4096)` used to miss the two-pass check, fall into `prim::fft`, and hit the same heap overflow.

## NoC, in one picture

```
DRAM banks                         one Tensix core
  input real page  --noc.async_read-->   L1 state CB
  input imag page  --noc.async_read-->   L1 state CB
  twiddle tile     --noc.async_read-->   L1 twiddle CB     (again every stage)
                                         butterfly in L1
                                         L1-to-L1 noc write when the block is >= 64 B
  output pages     <--noc.async_write--  L1 state CB
```

There is no core-to-core NoC exchange in the current kernels. "Multi-core" means many rows at once, not one FFT spread across the grid.

## What is not fused

- Twiddles are not kept in L1 across stages.
- The reader does not fetch the next row while compute runs.
- Two-pass and three-pass transposes are separate programs with their own DRAM read and DRAM write.
- Bluestein is seven programs, and the inner FFT is a full `fft` or `ifft`.
- `precision="fast"` is accepted by the Python API and ignored. `fft_two_pass` and `fft_three_pass` discard the argument.

## Files

| Piece | File |
|---|---|
| Router, two-pass, three-pass | `fft.cpp` |
| Bluestein chain | `bluestein.cpp` |
| Small Stockham reader | `device/kernels/dataflow/batch_fft_reader.cpp` |
| Small Stockham writer | `device/kernels/dataflow/batch_fft_writer.cpp` |
| Twiddle upload | `device/stockham_host.hpp` |
| DRAM page split / merge | `rebank_rm_*.cpp`, `rebank_rm_merge_*.cpp` |
