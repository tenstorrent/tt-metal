# Two-stage TP4 reduction

The 1×4 logical mesh maps to the four corners of a square. In the first exchange each rank sends all its channel stripes to rank XOR 1. After each 32-channel stripe arrives in full, the local worker computes either 0+1 or 2+3 with exact FP32 copies to the SFPU. A separate link direction exchanges those partials with rank XOR 3, starting as soon as each stripe is ready. The second addition thus has the same order on every chip and matches decode. Stripe memory stays valid until kernel exit. Each direction sends half of the input over each of two links. At 50 GB/s per link the busiest link needs at least 11.80 µs at 128 rows, 47.19 µs at 512, 94.37 µs at 1024 and 188.74 µs at 2048.

Keep WideReduce alive through the last replay of its captured programs. Each exchange has its own cross-chip arrival counter and packet counter. The receiving RISC clears them before it leaves the kernel. A sender waits for a fresh arrival from the peer before writing into its buffers.

| Start UTC on 18 December 2026 | Estimated hours | Actual hours | Outcome |
|---|---:|---:|---|
| 16:08 | 0.35 | 0.17 | 1a416048a3d was exact for all elements on all four devices on first launch, after timing and on four fresh-input trace replays. Latencies 117.01, 451.15, 902.13 and 1800.67 µs for 128, 512, 1024 and 2048 rows. |
| 16:18 | 0.13 | 0.40 | cb4872ea63f overlapped worker reads and batched eight independent 4 KiB packet headers. Exact across eight trace replays with changing inputs. 32/128/512/608/1024/2048 rows took 25.76/69.11/259.23/307.41/518.97/1033.18 µs. Includes 20 minutes in device queue. |
| 16:31 | 0.25 | 0.20 | af1422bd6bf passed rows 128 offset 0 and short offsets 1, 2 and 125. At offset 2047 the 579-row test detected mismatched history slots. |
| 16:43 | 0.10 | 0.02 | 4af7e29c8d4 found all history unchanged, valid uploads and errors on the first block only. The page table was fetched at a 32-byte offset into a 64-byte aligned destination. |
| 16:44 | 0.10 | 0.02 | eb14fa03f7f aligned the read. All 10 cases matched every history entry exactly. Output max absolute error against synthetic torch FP32 was 1.91 × 10⁻⁶. With base, 128/512/1024/2048 tokens took 105.98/395.26/789.33/1570.40 µs. |
| 16:46 | 0.10 | 0.07 | 74f0d55414a matched the decoder convolution bit for bit on all 40 combinations of rank and start/length, over each chunk’s first up to 16 positions. |

### Dynamic page metadata

Append 16 entries to the decoder's 16-padded int32 table. With `dynamic=True`, the first row's final two entries hold the absolute start and valid length. The host must provide `padded_rows - 32 < valid_rows <= padded_rows` and page IDs covering the three prior tokens and every new token. The writer reads this metadata on every replay before requesting a page table span.

The dynamic replay trial started at 16:56 UTC with a 0.12 h estimate. It took 0.10 h including queue time. bfbd6e8c18b passed 13 static and dynamic cases plus a captured replay with start changed from 0 to 5 and length from 128 to 119. Dynamic 128/2048 took 111.14/1573.37 µs.

### Fused convolution

Call `WideReduce.run(x, out, base=base, history=history, taps=taps, pages=pages, start=start, valid_rows=valid, add_base=add)` with a contiguous prompt chunk. Both output and base are row-major FP32 and match the padded input shape. The ring is the decoder's replicated FP32 [3 × physical pages, 2304]. Taps have shape [72, 128] from `conv.pack`. The first row of the int32 page table covers the absolute positions, padded to eight entries. Start and valid length are scalar runtime arguments. Short tails write zeros in the padded output without modifying history beyond the last valid position.

The pack RISC reads the final pair sum tile directly. It applies taps in causal order with one multiply then up to three fused multiply-adds. The raw residual and scale precede the optional base. The writer supplies the first three lagged stripes from paged memory and commits only surviving ring entries, including the last three positions of a completed page. It refills a base buffer only after the pack RISC publishes the matching result. This keeps the writer from racing the vector reads.

At 2048 valid positions with base, the standalone fused kernel must read 18.87 MB of rank inputs and 18.87 MB of residuals per chip and write 18.87 MB of outputs. At 512 GB/s the DRAM minimum for those transfers is 110.59 µs, excluding taps, table and history. Fusion avoids another 37.75 MB round-trip per chip. The two 4096-byte packet streams run on independent fabric links. Each receiver issues one atomic increment per packet.
