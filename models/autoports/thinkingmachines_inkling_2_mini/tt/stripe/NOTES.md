# Narrow decode stripes

All experiments use compile-time options off by default. Times use the 1350 MHz clock,
512 GB/s DRAM per chip, 32 bytes per cycle per NoC endpoint and 64 cycles per full
HiFi4 tile product. The decoder probe checks every rank, every live row and trace replay.
A candidate must equal the current outputs bit for bit on the paired input tests.

## Parallel row groups, INK_STRIPE_ROWS

Estimate 0.22 agent h and 0.02 device h, starting 19:32:25 UTC. On 6b2e9b058a the
controlled MLP mix takes 201.1 µs at B16 and 35.2 µs at B1. Sixty-six percent of workers
are idle through that mix. Give 24 workers each rows 0–5, 6–10 and 11–15. Keep all
96-channel reduction trees untouched. Each group has the right source stripes in
CB6 from QKV, indexed by the same 16-row offsets. Replicate controller weights in CB15
during convolution. Inside each 3-worker column, exchange disjoint rows of CB7, then
each group sends complete tiles to 24 local consumers. Reuse the partition on visits
where a single QKV input feeds all 72 workers. At B8 use 3/3/2 rows. B1 through B4 keep
their current assignments.

Controller weights cost 2.304 µs per group, hence an extra 4.608 µs DRAM per controlled
MLP visit before overlap, 0.111 ms per decode. The combined per-chip fetch at B16
with retained stripes adds 16×9216 B for the new residual and 9×9216 B of parameters.
This gives a 7.36 µs DRAM floor. The busiest FPU runs 36 down and 12 up tiles, 2.28 µs.
Each sender goes from 72×6144 B to 24×6144 B plus at most 2×6×384 B of local exchange,
reducing the final distribution injection bound from 10.24 µs to 3.52 µs. The
projection and barrier work still repeats in each group. The ideal time saving for
the variable row work is (201.1 − 35.2)×10/15 = 110.6 µs per controlled visit. Expect
55–85 µs saved after synchronization, repeated controller projections, extra face
writes and memory contention, or 1.32–2.04 ms across 24 controlled visits before the
plain visits. No L1 allocation change.

## Measuring the narrow path

Estimate 0.025 agent h plus one extra profiled invocation per trial. The optional
decoder probe flag `--stripe-profile` records timestamps on all 72 writers of rank zero.
It reruns the unchanged input after each timed check and compares outputs to that check.
Use word indices 672–687 and 688–703 in CB42, outside router and whole-layer marks.
For each phase take the latest timestamp across the participating workers. Keys 1–5
are input fetch, products, distribution, softmax and weighted mixing, and exchange
of the mixed norms. Keys 6–11 are normalization and BF16 decomposition, tile delivery,
down projection, partial delivery, reduction plus up projection and application, and
output norm exchange. Keys 12–15 are final normalization, output sends, release and
last reads. Timing deltas along this path include any skew accumulated by the workers.
