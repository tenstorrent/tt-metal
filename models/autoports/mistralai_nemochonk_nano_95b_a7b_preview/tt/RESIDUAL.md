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

Data movement: NCRISC reads X_s/u in chunks of 4 column tiles (one DRAM burst per tensor per chunk: a core's 12
column tiles of a row are consecutive pages of its bank; 3 chunks of buffering), BRISC writes X'/h and the partials;
compute in full-sync DEST (8 fp32 tiles: X_s, u, a_q, a_q^2). NoC: reads on NOC0 for read-only programs; in programs
that write X back, odd groups read on NOC1 and write on NOC0 (`read_noc="auto"`).

## Precision (tests/test_residual.py, fp64 golden)
Job resid4 (block 3's real coefficients and gammas, random X with outlier channels, bf16 u; T = 32, 77, 8192):

| check | bar | measured (worst over the cases read1, read2, wr1, wr2, w and T) |
|---|---|---|
| X after a write, L2 rel err vs fp64 | <= 1e-6 | 2.6e-8 |
| h PCC vs fp64 | >= 0.99999 | 0.9999986 (the bf16 rounding floor: the bf16-rounded golden has the same PCC) |
| h gain-1 vs fp64 | < 1e-4 | <= 3.8e-5 (most cases < 1e-5) |
| h vs the fp64 golden rounded to bf16 (nearest even) | | 0-4 of 98k..237k elements differ at T <= 77; 272-763 of 25.2M at 8192, max 1-2 ulp except a few near-zero values |
| chips equal | | yes (every case) |
| ttnn op path on the same inputs (reference) | | PCC 0.9999984, gain-1 -6.5e-4 .. -9.9e-4 |

The first version took the row sums with a matmul against a ones tile at HiFi4 (sq rounded to tf32 first): gain
+0.8e-4..+1.3e-4 (two cases over the 1e-4 bar) and ~2% of h elements 1 ulp off the bf16-rounded golden, the same
bias for sq rounded to 10, 9, 8, 7 or 6 mantissa bits (job resid2) -> it is the FPU's accumulation (~2^-12 per row),
not the operand. The SFPU-only fp32 reduction replaced it (0-4 elements off at T <= 77).
For reference, the ttnn path (ttnn.rms_norm HiFi4 + typecast) measured gain -6.5e-4..-9.9e-4 on the same inputs.

## Speed
Device time per call at T=8192 (job resid6, one p300c chip pair, 10 calls after a warm-up, synchronized; host
enqueue 0.10-0.12 ms per call, hidden behind the device). Floors = DRAM bytes / 480 GB/s (best sustained read
rate on QB2). ttnn = the previous op-by-op path on the same inputs (job resid4).

| op | fused | floor | fused / floor | ttnn path | speedup |
|---|---|---|---|---|---|
| read1 (standalone read) | 0.831 ms | 0.734 ms | 0.88 | 3.804 ms | 4.6x |
| read2 (standalone, 2 reads) | 1.046 ms | 0.839 ms | 0.80 | 7.563 ms | 7.2x |
| wr1 (write + next read) | 1.961 ms | 1.468 ms | 0.75 | 9.357 ms | 4.8x |
| wr2 (write + next 2 reads) | 2.238 ms | 1.573 ms | 0.70 | 13.140 ms | 5.9x |
| w (write only) | 2.226 ms | 1.363 ms | 0.61 | 5.580 ms | 2.5x |

(`w` runs once per prefill, after the last block; the ttnn numbers for the fused pairs are the write + the read(s)
as separate op chains.)

What limits it (tests/test_residual.py --tune, ablation bits in resid_common.h, job resid_tune3, `w` at 8192):
full 2.70 ms (NOC0 reads / NOC1 writes); no SFPU math 2.63; no compute at all (CB handshakes only) 2.02; no DRAM
reads 1.48; no DRAM writes 0.91; compute alone 0.33. So it is DRAM / NoC-bound, and the X' writes are the slow
part: 302 MB of writes alone took ~1.4 ms (~210 GB/s), the 352 MB of reads alone ~0.9 ms (~390 GB/s), and reads and
writes together do not overlap much (DRAM read/write turnaround and the shared NoC links next to the banks).
Spreading the writes over both NoCs (`auto`) took `w` 2.69 -> 2.23 ms and wr2 2.64 -> 2.23 ms; it slows pure reads
(read1 0.85 -> 0.92), so read-only programs keep NOC0. Tried and not kept: fewer cores per bank (8 / 6 / 4 per bank:
wr2 2.90 / 3.23 / 4.31 ms vs 2.59 at 13), larger chunks (6 tiles: same or slower), 4 chunks of buffering (same),
keeping the previous chunk's writes in flight (wlag: same), SFPU pass 1 restructured with the coefficients held in
registers and pack reconfigs hoisted (kept; within noise in time, since compute is not the limit).

### DRAM write-rate probe (tests/probe_dram.py, job probe_dramw, one Blackhole chip, rates per chip)
Each core streams 16 KB bursts (unless noted) between L1 and its own DRAM bank only (the residual's pattern), cores
placed next to their bank (tt/residual.placement), 201 MB per direction per run, 5 runs after a warm-up.

| config | GB/s |
|---|---|
| writes, NOC1, writers per bank 1 / 2 / 4 / 8 / 13 | 150 / 155 / 204 / 224 / 218 |
| writes, NOC1, 4 per bank, burst 2 / 4 / 8 / 16 / 64 KB | 228 / 224 / 209 / 204 / 206 |
| writes, NOC1, 13 per bank, burst 2 / 8 / 16 KB | 235 / 224 / 218 |
| writes, NOC1, 4 per bank, 1 / 2 / 4 / 8 bursts in flight before a flush | 206 / 205 / 204 / 205 |
| posted writes (no ack), NOC1, 2 / 4 / 13 per bank | 211 / 203 / 218 |
| writes on NOC0, 4 / 13 per bank | 298 / 225 |
| writes split over both NoCs (odd groups NOC0), 4 / 13 per bank | 263 / **353** |
| reads only, NOC0, 2 / 4 / 13 per bank | 418 / 425 / 385 |
| writes + reads at the same time (equal bytes; reader NOC0 beside the writer), 2 / 4 / 13 per bank | 316 / 308 / 308 (total) |
| same, posted writes, 4 per bank / writes over both NoCs, 13 per bank | 306 / 307 (total) |

So on this board: DRAM writes top out at ~220 GB/s through NOC1 whatever the burst, in-flight depth, ack mode or
writer count; ~300-350 GB/s with the writes on NOC0 or split over both NoCs; and **a mix of reads and writes caps at
~310 GB/s total** in every configuration tried (DRAM read/write turnaround, not the NoC: the configuration does not
move it). Writes >= 400 GB/s are not reachable, so no restructure: the residual's write+read programs already move
654 MB (w) in 2.23 ms = 293 GB/s and 755 MB (wr2) in 2.24 ms = 337 GB/s, i.e. at the measured read/write-mix ceiling
(their remaining gap to the 480 GB/s read-only floor is the DRAM turnaround). Measured floors for the residual are
therefore bytes / ~310 GB/s, not bytes / 480 GB/s: w 2.11 ms (measured 2.23), wr1 2.27 ms (1.96), wr2 2.44 ms
(2.24); wr1/wr2 come in under it because they read more than they write.

### Whole model, prefill T=8192 (tests/bench_prefill.py 8192, QB2 1x4)
Same commit fe7d12b, same job (resid_model3), residual path switched by NEMO_RESID:

| | prefill 8192 untraced | NEMO_TRACE=2 total | residual parts (synchronized) | other parts (synchronized) |
|---|---|---|---|---|
| ttnn path (NEMO_RESID=ttnn) | 1.705 s | 1.724 s | write_read 0.766 + reads 0.004 + writes 0.006 = 0.776 s | moe 0.404, gdp 0.299, mqa 0.138, all_reduce 0.062, dense 0.042 |
| fused (default) | **1.081 s** | 1.123 s | write_read 0.172 + reads 0.001 + writes 0.003 = **0.176 s** | moe 0.404, gdp 0.299, mqa 0.137, all_reduce 0.062, dense 0.042 |

-0.62 s per 8192-token prefill (-37%); the residual went from 0.776 s to 0.176 s (4.4x).

Earlier runs (different commits, other agents' kernels changing in between; per-part times from NEMO_TRACE=2,
synchronized per part):

| run | residual path | prefill 8192 (untraced) | synchronized breakdown, residual parts | other parts |
|---|---|---|---|---|
| bench_prefill2 (before this work) | ttnn | 1.977 s (traced sum) | reads 0.382 + writes 0.404 = 0.786 s | moe 0.616, gdp 0.363, mqa 0.112, all_reduce 0.063, dense 0.034 |
| resid_model_ab_ttnn (7aa312f, NEMO_RESID=ttnn) | ttnn | 1.529 s | write_read 0.766 + reads/writes 0.010 = 0.776 s | moe 0.318, gdp 0.243, mqa 0.112, all_reduce 0.063 |
| resid_model1 (976b9ad) | fused | 0.930 s | write_read 0.190 + reads/writes 0.004 = 0.194 s | moe 0.320, gdp 0.244, mqa 0.112, all_reduce 0.062 |

### Model check (tests/test_model_prefill.py run, QB2 1x4)
Same greedy continuation `'        s = s + x\n    return s\n\nThis'` and top-1 on every run, fused and ttnn.
Chunked [0,64)+[64,77) vs full KL, same commit fe88bc9 (job resid_model2): fused 1.41e-05, ttnn path 3.4e-05; across
commits it moved between 1.4e-05 and 4.2e-05 on both paths (noise of the other chunked parts; the residual kernels
are bitwise row-invariant: test_residual "chunk" checks). Top-5 logits: fused 23.77 / 17.49 / 16.67, ttnn 23.80 /
17.76 / 16.84. 1-token prefill step 108 ms (fused) vs 111 ms (ttnn).

### Expected vs measured gain
Expected (at the floors): 75 write+read pairs at ~1.5 ms + 1 write at 1.36 ms + 1 read at 0.73 ms ~ 0.12 s instead of
0.79 s, i.e. -0.67 s per 8192-token prefill. Realistic target at ~0.7 of the floors ~0.17 s (-0.62 s). Measured: the
residual parts take 0.176 s (-0.60 s; job resid_model3), i.e. ~0.66 of their floor overall, matching the per-op
table above.

## Hours
About 3.9 h wall-clock (07:45Z - 11:40Z), of which roughly 1.5 h was waiting for the shared device queue:
first correct version (with the matmul row sums) ~1 h; SFPU-only reduction for the precision bar ~0.5 h; data
movement / NoC tuning and ablations ~0.8 h; whole-model switch and checks ~0.4 h; L1 contract check and DRAM probe
~0.3 h; write-up ~0.2 h. Plan figure was ~1-2.5 h for a new custom kernel.
