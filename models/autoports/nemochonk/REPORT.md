Current item: dense FFN fusion | Started 2026-12-18T01:17:36Z | Next: fp32 layer check then GDP | B1 32768 decode DRAM utilization: unmeasured

# NemoChonk Nano 95B A7B on QB2

## Environment and decisions

- Host qb2-120-p04t08, 4 Blackhole chips on p300c, firmware 19.8.1.0. Initial available memory 226.6 GiB and local disk free 2.0 TiB. Empty device holder list. Standalone systemd job, slurmd disabled and dead, no running daemon or allocation. A stale Slurm configuration lists the host but scontrol fails loading select/graph. The watcher restarted at 01:13:08 UTC without reboot.
- Codex gpt-6.3-astra. See [frozen spec](run_spec.json) for upstream and bringup-base commits. vLLM wheel 0.32.0+empty reports no commit ID. No stack changes.
- Source study (0.05 h planned, 0.041 h elapsed). DeepSeek V3 B1 decoder_block uses role-specialized RISCs, L1 gather, multicast and per-rank fabric setup within a MeshProgramDescriptor. Gemma4 custom_ops provides the simpler single-program descriptors. This model has 32 GDP and 8 DSA mixers, 4 dense FFNs and 28 shortcut MoEs. Each shortcut reads the pre-mixer streams and its shared expert uses post-mixer streams. The 72-sublayer pattern stores E parameters under the preceding mixer key.
- Probe (0.2 h planned). Measure 96 MiB per rank (196.608 us nominal), varying reader count and barrier interval before committing to a projection layout. Empty program replays bound dispatch cost.

## First fused dense layer design

Estimate 1.5 agent h. Each of four FFNs reads 2 × 3072² BF16 per rank, a 73.728 µs DRAM floor. TP splits the intermediate dimension. Aim to hide the input norm under W1 and W2 prefetch under activation exchange, removing at least two dispatches. Reuse GPT-OSS's bank streamer, rank-ordered multicast sender and flat tiles. One core mixes three resident residuals and applies RMSNorm (6 KiB gamma). In parallel 24 workers stream contiguous weights from 8 banks, four output columns each. They consume a 6 KiB normalized vector, apply clamped squared ReLU, exchange 256 bytes per producer with every peer in L1, run the second projection and gather to one 6 KiB partial. The sender opens in parallel. Once all ranks arrive the boundary core reduces in slot order and updates all three streams. 1×32 activation tiles with fp32 accumulation at HiFi4 need at least 12288 cycles per worker for both matmuls, before SFPU and transfers. The dense FFN tests the weight reader, TP reduction and residual machinery needed throughout the model.

Probe result (0.054 h elapsed including recovery, overlapped dense design). 8ab4afd31c failed the generic op tensor count check and triggered a board reset. b0465b86f5 used an aliased passthrough output. At 1350 MHz, 24/32/48/96 readers at depth 32 sustained 381.50/387.51/389.65/403.04 GB/s per chip across the mesh. Empty replays cost 3.383/3.842/4.170/5.881 µs respectively. The 24-reader sweep at depth 4/8/16/32 took 422.447/394.012/306.377/263.862 µs. This is interleaved bandwidth, so also measure bank-local streaming under compute.

### Dense bringup checks

- f82552ca55, 0.01 h expected / 0.005 h observed. GPT-OSS residual helper splits width across 30 cores, which fails for 3072. Kept its flat exchange and replaced the shape-specific allocator.
- d4bf5dff36, 0.01 h expected / 0.058 h observed through reset and cooldown. Hang. Triage showed CB 7 had the mixed input, CB 5 had no gamma and BRISC had one extra NoC 0 response. Both DM RISCs were on NoC 0. Moved the reader to NoC 1 and mapped receive slots directly.
- 91d7815660, 0.02 h expected / 0.0022 h device job. First token, layer 1, all ranks identical. Normalized input PCC 0.9999965, update PCC 0.9999179 but gain 0.959321, output relative L2 error 0.042396. Failed. custom_mm is LoFi only even when the descriptor requests HiFi4. Replace it with standard matmul at HiFi4, 9.1 µs useful compute floor at 1350 MHz versus 73.7 µs DRAM per layer. Estimate 0.08 h for this precision fix.
