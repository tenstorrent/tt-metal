# Two-stage TP4 reduction

The 1×4 logical mesh maps to the four corners of a square. In the first exchange each rank sends all its channel stripes to rank XOR 1. After each 32-channel stripe arrives in full, the local worker computes either 0+1 or 2+3 with exact FP32 copies to the SFPU. A separate link direction exchanges those partials with rank XOR 3, starting as soon as each stripe is ready. The second addition thus has the same order on every chip and matches decode. Stripe memory stays valid until kernel exit. Each direction sends half of the input over each of two links. At 50 GB/s per link the busiest link needs at least 11.80 µs at 128 rows, 47.19 µs at 512, 94.37 µs at 1024 and 188.74 µs at 2048.

Keep WideReduce alive through the last replay of its captured programs. Each exchange has its own cross-chip arrival counter and packet counter. The receiving RISC clears them before it leaves the kernel. A sender waits for a fresh arrival from the peer before writing into its buffers.

| Start UTC on 18 December 2026 | Estimated hours | Actual hours | Outcome |
|---|---:|---:|---|
| 16:08 | 0.35 | active | Verify every FP32 element across all four devices with multiple changed-input trace replays. |
