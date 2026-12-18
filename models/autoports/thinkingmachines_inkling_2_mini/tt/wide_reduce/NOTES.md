# Two-stage TP4 reduction

The 1×4 logical mesh maps to the four corners of a square. In the first exchange each rank sends all its channel stripes to rank XOR 1. After each 32-channel stripe arrives in full, the local worker computes either 0+1 or 2+3 with exact FP32 copies to the SFPU. A separate link direction exchanges those partials with rank XOR 3, starting as soon as each stripe is ready. The second addition thus has the same order on every chip and matches decode. Stripe memory stays valid until kernel exit. Each direction sends half of the input over each of two links. At 50 GB/s per link the busiest link needs at least 11.80 µs at 128 rows, 47.19 µs at 512, 94.37 µs at 1024 and 188.74 µs at 2048.

Keep WideReduce alive through the last replay of its captured programs. Each exchange has its own cross-chip arrival counter and packet counter. The receiving RISC clears them before it leaves the kernel. A sender waits for a fresh arrival from the peer before writing into its buffers.

| Start UTC on 18 December 2026 | Estimated hours | Actual hours | Outcome |
|---|---:|---:|---|
| 16:08 | 0.35 | 0.17 | 1a416048a3d was exact for all elements on all four devices on first launch, after timing and on four fresh-input trace replays. Latencies 117.01, 451.15, 902.13 and 1800.67 µs for 128, 512, 1024 and 2048 rows. |
| 16:18 | 0.13 | active | Increase useful payload from 2048 to 4096, reuse eight headers and overlap the next worker read with transmission. |
| 16:31 | 0.25 | active | Fuse post-reduction convolution and residual into WideReduce. Compare all chips with page crossings and partial tiles. |
