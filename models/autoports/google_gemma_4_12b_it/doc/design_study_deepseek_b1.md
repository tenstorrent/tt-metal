# deepseek_v3_b1 study (digest, from a read-only study agent, 2026-12-18)
- Framework: unified_kernel_descriptor.py (one .cpp compiled for NCRISC/BRISC/TRISC, roles as named CT bools),
  circular_buffer_utils.py (tensor-backed CBs, runtime CB reconfig), generic_op + MeshProgramDescriptor, global semaphores,
  L1 metadata struct for per-step position (trace-friendly).
- B1 keeps attention/shared/LM-head weights in L1; only experts stream from DRAM (dram_streaming_matmul: 1 core per bank,
  bank-optimal workers, 16KB NOC reads with trids, 3-block in1 buffer, reads not gated on in0). custom_mm: in0 tiny tile M<=8, LoFi.
- Batch 1 everywhere (rmsnorm scalar reduce, rope single pos, kv update single row, flash_mla q batch 1).
- Grid hardcoded 13x10 (p300c: 11x10). reduce_to_all/one hardwired 4x2.
- Reusable for gemma: ccl_all_reduce (exactly 2 devices, fused residual add, tile-agnostic), mcast/gather, DRAM streaming
  reader design, flash_mla structure (KV read once per S-block, mcast to q-shard cores, tree combine), sampling top-k<=32.
- No measured perf in tree; tests use comp_pcc 0.97-0.99 vs bf16 goldens.
- One persistent program per layer on its own mesh, slow dispatch, no trace; prefill is token-by-token (nothing to copy).
