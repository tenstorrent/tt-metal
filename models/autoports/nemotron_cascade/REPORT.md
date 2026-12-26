Current item — QB2 bandwidth and dispatch probe | 2026-12-26T01:42:36Z | Next — fused layer projection and routing | B1 32768 DRAM unmeasured

## Starting point

QB2 host qb2-120-p04t04, 4 Blackhole nodes 0–3, firmware 19.17.0.0, 217 GiB RAM available and 831 GiB local free. Slurm no-shell allocation 312892 (vk-release, unlimited) started 01:14 UTC before this workspace was provisioned at 01:17. Treating it as the release reservation for the assigned machine. No open board handles reported by lsof. Stack pinned in run_spec.json, plugin HEAD 2162f95499e706c55487e6d76afaea5e5d2263cd, installed vLLM 0.32.0+empty. Original checkpoint has BF16 matrices and FP32 router correction.

### Work log

* Host and fusion survey, estimate 0.05 h. Studied DeepSeek B1 decoder_block/op.py and its unified kernel. Carry forward its use of compile-time phase selection, separate data movement and compute, L1 tile exchange and shared CB lifetimes. Cascade has no RoPE, two KV heads, and interleaves 23 Mamba, 23 MoE and 6 GQA layers. Four-way TP needs replicated KV pairs. CPU goldens, stand-in serving and seeded eval preparation run concurrently.
* Platform probe, estimate 0.2 h. Measure trace replay on each chip concurrently. A 64 MiB read takes at least 131.07 µs at 512 GB/s. Compare reader populations and separate empty dispatch cost. Goal is sizing weight streams for 84-tile K and 84 output columns.
