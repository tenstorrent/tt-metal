# Open speed/accuracy items (ranked by expected gain per step; owner; est h). Updated 18:35Z.
1. Branch-sharded GR (r sharded by branch): GR DRAM floor 1.31 -> 0.33 ms/step; GR read B=32 ~90 -> ~40 µs
   (GR agent, in progress, ~4 h).
2. GDN stage: B=1 ~19 µs vs 2.2 floor x30 layers; B=8 ~55 vs 16.4 (builder agent, in progress).
3. Experts B=1 tail 22 vs 13 µs x40; B=32 matvec chain broadcast-bound (builder agent, queued).
4. Head: streaming top-k 330/356/411 µs at B 1/8/16 vs ~285 floor; B=32 needs compute-engine group max (head agent).
5. QSA decode B=1: 70 µs @4K / 90 @32K vs 4.6 / 8.2 floor x10 layers. Bounded next ideas (doc/MK_DESIGN.md QSA
   section, 9acd7eadf11): W3 one pull per reducer (-2/-9 µs), W4 selection pushed with barrier-2 release (-3/-3),
   W2 fewer larger partials (-3/-3), W1 warm-start threshold (-3/-3 on hit, ~3 h). Paused (board contention); ~6 h.
   B=32: 0.40 of floor (histogram atomics, attention).
6. PLE glue B=32 39 µs (once per step) (head/PLE agent, after 4).
7. Multi-layer programs: <= ~6-7 µs/layer exposed boundary + weight run-ahead; after per-layer gaps close.
8. Indexer keys split by sequence across chips for 1M context (decode); QSA prefill tops out ~64K (prefill agents).

## Refactor requests (weight cache agent; low priority, cache works via interception today)
- matvec/experts: pure host-blob functions + accept prebuilt device tensors; lazy `wq` reference.
- gr_stage: `gr_host_weights(w, NG, T)`; head_stage: split embedding host prep from upload.
- per-chip slicing out of layer.py into gdn_layout / qsa_stage; ple_stage: external ring alloc; static GdnStage state allocator.
