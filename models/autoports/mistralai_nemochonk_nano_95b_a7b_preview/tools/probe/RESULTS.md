# QB2 platform probe results (1x4 mesh, 4x Blackhole p300c, tt-smi FW 19.15.0.0, tt-metal bringup branch)

All timings: ops captured in a trace (N back-to-back repeats, executed repeatedly), wall clock / count, so they include the
inter-program gap (~5 us, see 3) but not host dispatch. Scripts in this folder; logs in runs/nemochonk-claude/joblogs/.
The mesh is 4 chips each running the same op (weights replicated), so figures are per chip. No device profiler run (see "not done").

## 1. AICLK (aiclk_probe.py, tt-smi -s every 0.3 s during a 15 s trace loop)
| load | per-chip AICLK |
|---|---|
| idle, no process | 800 MHz |
| mesh open / DRAM-streaming matvec loop (28 MB bf16 weight) | 1350 MHz on all 4 (min 1337) = AICLK_LIMIT_MAX 0x546 |
| full-grid compute-bound matmul [4096,4096]x[4096,4096] bf16 | **~940-950 MHz median** (range 900-1093), all 4 chips alike: power/thermal throttling |
So memory-bound decode stays at 1350 MHz; compute-heavy prefill runs at ~950 MHz (FPU floors for prefill should use ~0.95 GHz, not 1.35).

## 2. Decode matvec weight streaming (mm_probe.py), per chip, activation [32,K] in L1, 1 valid row not exploited
ttnn.linear + MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig (weights WIDTH_SHARDED over the 8 DRAM banks, pattern from
models/demos/llama31_8b_qb2/tt/decoder.py). "cores" = worker cores holding activation shard/output; "readers" = num_workers_per_dram_bank.
HiFi2 for bf8/bf16, LoFi for bf4, packer_l1_acc, no fp32 dest. GB/s = weight bytes (padded) / us per op in trace.
Best DRAM-sharded config per shape/dtype (full table in joblogs/mm_probe.*.log):
| K x N | dtype | best cfg | us/op | GB/s | interleaved default matmul us (GB/s) |
|---|---|---|---|---|---|
| 3072x4608 (=18432/4) | bf8 | 8 cores, 2 readers | 43.3 | 348 | 57.7 (261) |
| 3072x4608 | bf4 | 8 cores, 2 readers | 24.2 | 329 | 57.9 (138) |
| 3072x4608 | bf16 | 32 cores, 1 reader | 60.1 | 471 | 75.3 (376) |
| 1536x3072 | bf8 | 8 cores, 2 readers | 15.9 | 315 | 35.0 (143) |
| 1536x3072 | bf4 | 8 cores, 2 readers | 10.1 | 263 | 35.1 (76) |
| 1536x3072 | bf16 | 12 cores, 1 reader | 22.3 | 422 | 35.1 (269) |
| 3072x1024 | bf8 | 8 cores, 2 readers | 11.4 | 294 | 42.8 (78) |
| 3072x1024 | bf4 | 8 cores, 2 readers | 10.6 | 167 | 42.7 (42) |
| 3072x1024 | bf16 | 8-12 cores, 1 reader | 15.7 | 401 | 42.7 (147) |
| 1024x768 | bf8 | 8 cores, 1 reader | 8.2 | 102 | 14.6 (57) |
| 1024x768 | bf4 | 8 cores, 1 reader | 8.1 | 55 | 14.7 (30) |
| 1024x768 | bf16 | 8 cores, 1 reader | 8.2 | 191 | 14.7 (107) |
(K=3072,N=4608 is the same shape as K=3072,N=18432/4 asked for.)
Findings: bf16 reaches 460-470 GB/s (~92% of 512) with 12-32 cores; bf8/bf4 DRAM-sharded do NOT: 8 cores 1 reader gives 250-290 GB/s,
2 readers/bank helps (330-350) but is still compute/reader-issue bound (bf4 24 us for 8 MB vs 17 us at 475 GB/s). Time grows with core count
(8 -> 96 cores: 52 -> 77 us for bf8 3072x4608; 14 -> 69 us for 3072x1024) - a per-core fixed cost (activation gather/mcast) dominates small shapes.
Small matvecs (<=3 MB) sit at 8-15 us regardless of bytes: ~8 us floor per DRAM-sharded matmul op in a trace (incl. ~5 us inter-op gap).
Default interleaved matmul is 1.1-4x slower than DRAM-sharded. Weight bytes/s is therefore ~330 GB/s at best for bfp8/bfp4 with ttnn ops:
a fused custom kernel is needed to approach 475 GB/s with block-float weights. One error: bf16 3072x4608 8 cores, 1 reader: static CB clash with L1 buffer.

## 3. Program-to-program gap (gap_probe.py: 100 ops per trace)
| op sequence | us per op in trace |
|---|---|
| tiny add [32,32] on 1 core | 5.30 |
| add on all 110 cores (sharded 32x32 per core) | 5.33 |
| DRAM-sharded matmul 8 cores K1024 N1024 bf8 | 8.3 |
| alternating 110-core add / matmul / tiny add | 4.98 per op |
Kernel-config ring: default 69 KB (bh_hal_tensix.cpp default_l1_kernel_config_size); ring = l1_unreserved_base - KERNEL_CONFIG base, set through
`worker_l1_size` of open_mesh_device (default 0 -> 1460352 B user L1 here; MEM_MAP_END=41856, max worker_l1_size 1530... see log). Enlarging the ring
by 32 KB (worker_l1_size=1427584) and 64 KB (1394816): **no change** (5.37/5.37/8.27/4.97 and 5.29/5.30/8.26/4.97). The ~5 us per ttnn op in a trace is
launch + tiny-kernel + completion handshake of single-op programs, not ring stalls; the ring only matters for large multi-kernel fused programs
(not exercised here). A 31 KB ring (worker_l1_size=1500000) already fails a 31.5 KB program: TT_FATAL "Program size too large for kernel config buffer".

## 4. All-reduce over the 1x4 mesh (ccl_probe.py; FABRIC_1D = Linear; bf16 [1,1,32,W] per chip, trace of 10 calls)
ttnn.cluster.get_cluster_type() = P300_X2. In-tree models/demos/llama31_8b_qb2 opens this mesh with FABRIC_1D_RING and Topology.Ring, num_links=2
(all_gather_async / reduce_scatter), so a ring over the 1x4 is supported by the stack; our own Ring numbers are pending (see below).
| op (Linear, 1 link) | W=3072 us | W=9216 us |
|---|---|---|
| ttnn.all_reduce (DRAM interleaved), PCC 1.0 | 28.9 | 48.6 |
| ttnn.all_reduce (L1 interleaved), PCC 1.0 | 28.9 | 48.8 |
| ttnn.reduce_scatter alone (L1) | 20.4 | 35.0 |
all_gather_async needs 2 semaphores in its multi_device_global_semaphore list (script fixed after first run; those numbers, the
all_reduce_async persistent-buffer variants (12/24 cores, one_shot) and everything on Ring / num_links=2 are queued in job probe_all (see below).

## 5. deepseek_v3_b1 fused ops
Not run (job probe_all queued, see below). Reading the code: test_ccl_all_reduce.py is a 2-device test (submesh (2,1) of a (4,1) mesh opened with
FABRIC_2D, DeepseekMinimalAllReduce.op, 2 devices, payload [1,2048] row, sender/receiver core pair); it is not an all-reduce over 4 chips.
test_dram_streaming_matmul.py opens a single device; dsm_probe.py (copy of its setup, timing by loop-count difference) measures the
DRAMStreamingMatmul rate on the QB2 shapes (bf4/bf8, m=1 and 8 tiny tiles, per_iter = (wall(50 loops)-wall(1 loop))/49).

## Not done / pending
The shared device lock was held by other agents for most of the 2.5 h (about 1.5 h in queue); jobs `probe_all` (all_in_one.sh: ring + line CCLs incl.
all_reduce_async, dsm_probe.py, test_ccl_all_reduce.py, num_links=2) was still queued when this file was written. Its log, when it runs:
runs/nemochonk-claude/joblogs/probe_all.*.log (grep '^RES\|^ERR'). No device-profiler (Tracy) per-op device times were taken: all times are trace wall / count.
