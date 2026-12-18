# TP4 MoE stage

Each 9×8 worker array holds a replicated BF16 tile row of MLP inputs in CB0. Four workers compute 32 sigmoid scores each. One writer per valid token selects eight experts by biased score and normalizes the unbiased scores using aligned integer significands. A coordinator sorts the union in expert order for all rows. In each group of eight experts the 72 workers each compute 32 local intermediate channels. The SiTU result is multiplied by the per-row routing weight before BF16 conversion. All workers gather these 72 tiles, each projecting one output stripe and carrying its FP32 partial across groups. The caller sums CB16 across ranks. Keep the gate bias in FP32 when loading the checkpoint.

A B1 chip reads 0.59 MB of router weights, 21.23 MB of gate/up and 10.62 MB of down weights. At 512 GB/s the useful DRAM floor is 63.36 µs. A group does 216 tile matmuls on each worker, or 10.24 µs of HiFi4 math at 1350 MHz. One 72-tile activation exchange moves 144 KiB per worker. At larger batches unused slots in the final group repeat expert zero with a zero multiplier. CB42–50 add 340 KiB per worker. Semaphore 5 counts score stripes, 6 broadcasts phase completion and 7 counts arrivals at the coordinator. The program initializes all three to zero.

## Attempts on 18 December 2026

| Start UTC | Work | Estimate h | Actual h | Outcome |
|---|---|---:|---:|---|
| 15:34 | Design, packing and first fused stage | 0.5 | 0.11 | CPU simulation on 32 positions at visits 0, 5, 18, 23, 47 agreed on all top-eight sets. TP sums vs FP32 had 0.00201–0.00320 relative error and 0.99984–1.00046 gain. Across all 48 visits BF16 input rounding alone changed the selected set in 10 of 1536 rows. |
| 15:41 | Device diagnostic | 0.4 | active | Compare per-rank output, TP sum, gate scores and batch invariance against the CPU results. |
