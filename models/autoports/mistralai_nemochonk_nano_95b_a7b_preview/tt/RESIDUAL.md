# Fused wide residual for prefill (`tt/residual.py`, `tt/residual_kernels/`)

The 3-stream wide residual (ARCH.md §1) between the prefill sublayers, as custom kernels instead of chains of ttnn
eltwise ops + `ttnn.rms_norm`. Math unchanged: streams X_s fp32 [T, 3072] replicated on every chip,
`read(c, gamma)`: h = RMSNorm(sum_s c_s X_s) * gamma (eps 1e-5) -> bf16 rounded to nearest even;
`write(ret, wr, u)`: X_s <- X_s ret_s + u wr_s in place.

## Programs

One `ttnn.generic_op` per residual op (the same program on every chip; the streams are replicated, so are the
addresses):

| op | where (model.py `prefill_row`) | DRAM bytes at T=8192 | floor @ 480 GB/s |
|---|---|---|---|
| read1 | block 0 start (mixer read) | 3 x 100.7 MB in, 50.3 MB out | 0.734 ms |
| read2 | (block start of a MoE block, when standalone) | + 50.3 MB out | 0.839 ms |
| wr1 | mixer write + FFN read; or a write + the next block's mixer read | X in + out, u in, h out: 704.6 MB | 1.468 ms |
| wr2 | FFN / mixer write + the next MoE block's reads (mixer h and shortcut u, own coefficients and gammas) | 755.0 MB | 1.573 ms |
| w | the last block's last write | 654.3 MB | 1.363 ms |

Every write is fused with the reads that follow it (X is read and written once per write; the reads come for free
in DRAM bytes, only their h outputs cost). Only block 0's reads run standalone.

### Work split (resid_common.h)
Interleaved DRAM tensors put tile page p in bank p % 8; a row of 96 column tiles has 96 = 12 x 8, so column tile j of
every tensor (X_s, u, h, gamma) sits in bank j % 8. A *group* is 8 cores, core k (one per bank, placed next to that
bank's optimal reader core) handling the 12 column tiles j = k + 8c of a tile-row: every DRAM access of a core is to
its own bank. Groups (13 at the default 104 cores) take tile-rows m, m + 13, ...

Per tile-row, per core:
1. pass 1, per column tile: X_s (fp32, unpack to DEST), u -> SFPU: X_s <- ret_s X_s + wr_s u (packed back to the
   same DRAM pages), a_q = sum_s c_qs X_s, a_q^2; a_q and a_q^2 stay in L1 (12 tiles each per read).
2. stats: the 12 a_q^2 tiles summed elementwise, then each row's 32 columns summed and broadcast on the SFPU
   (SFPSHFT2 rotate butterfly over the 8 lanes of a row; all fp32) -> the core's partial row sums go to the landing
   buffer slot k of all 8 cores of the group (NoC writes + a semaphore per tile-row parity); each core sums the 8
   slots in slot order (bit-identical totals on the 8 cores) and computes rs = rsqrt(total / 3072 + eps)
   (bit-trick seed + 3 Newton steps, fp32).
3. pass 2: h_q = a_q * rs * gamma_q (gamma as fp32 tiles of 32 equal rows, loaded once per program), rounded to
   bf16 nearest-even on the SFPU (so the packer's conversion is exact), written to DRAM.

Data movement: NCRISC reads X_s/u in chunks of 4 column tiles (3 chunks of buffering), BRISC writes X'/h and the
partials; compute in full-sync DEST (8 fp32 tiles: X_s, u, a_q, a_q^2).

## Precision (tests/test_residual.py, fp64 golden)
RESULTS_PRECISION

The first version took the row sums with a matmul against a ones tile at HiFi4 (sq rounded to tf32 first): gain
+0.8e-4..1.3e-4, per-row scale std 1.5e-4, *independent of the operand's mantissa bits* (sweep 10..6 bits: same
bias) -> the FPU's accumulation loses ~2^-12 per row. The SFPU-only fp32 reduction replaced it.
For reference, the ttnn path (ttnn.rms_norm HiFi4 + typecast) measured gain -6.5e-4..-9.9e-4 on the same inputs.

## Speed
RESULTS_SPEED

## Hours
RESULTS_HOURS
