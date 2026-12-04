# Open speed/accuracy items (ranked by expected gain; owner; est h)
1. Program launch overhead: trace replay of one layer program costs ~28 µs over its device span (builder probe). ~42
   programs/step -> ~1.2 ms. Fix: enlarged kernel-config ring (hardware.md: 0.5 µs gaps) and/or several layers per
   program (layer loop with per-layer arg table, GLM MkStack). Measure first. (est 1.5 h)
2. x broadcast at B=1 is 16x the data (16-row tiles): send B rows only (builder agent, in progress).
3. Experts stage 2.8x floor at B=1 (37 vs 13 µs), 2.3x at B=32 (builder agent, in progress).
4. GDN stage B=1 20 µs vs 2.2 floor (critical path; scatter split, fewer passes) (GDN agent, later).
5. Branch-sharded GR (residual sharded by branch): saves ~3/4 of GR bytes (bf16 replicated GR = 684 MB/chip/step,
   ~1.3 ms of the floor!) for 2 extra all-reduces per sub-block (~3 µs each at B=1). Expected ~0.8 ms/step at B=1.
   Alternatively GR bf8 (halves it) if accuracy allows. (est 3 h)
6. Indexer keys split by sequence across chips for 1M context.

## Refactor requests (weight cache agent; low priority, cache works via interception today)
- matvec/experts: pure host-blob functions + accept prebuilt device tensors; lazy `wq` reference.
- gr_stage: `gr_host_weights(w, NG, T)`; head_stage: split embedding host prep from upload.
- per-chip slicing out of layer.py into gdn_layout / qsa_stage; ple_stage: external ring alloc; static GdnStage state allocator.
