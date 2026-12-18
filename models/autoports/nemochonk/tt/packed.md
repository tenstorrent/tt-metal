# Cold mixed schedules and packing

At 07:14 UTC the estimate for the CPU timing analysis was 0.10 agent h.
At 07:18 UTC the four-prompt prototype estimate was 0.7–1.2 agent h
including device iterations and scheduled checks.

## Measurements

The following timings come from all three B16 T128 repeats and both
single long repeats in 1797576757 at 22288b161d. The clients used a
shared start barrier and every B16 request produced 128 streaming
events. Maximum event gap is measured from one event until the next
within a single response, over all users and repeats.

| Input | TTFT min/median/max, s | Maximum event gap, s | Wall, s | Decode launches | Extra inactive lane slots |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.092 / 1.258 / 1.308 | 1.208 | 5.109 | 127 per repeat | 0 |
| 4096 | 0.762 / 6.511 / 12.348 | 0.794 | 16.134 | 142 | 70 |
| 32768 | 6.550 / 56.322 / 107.107 | 0.949 | 110.181 | 247 | 560 |

For T128, the scheduler delivered groups of 4+12, 1+15 and 1+15.
The two prefill calls spent a mean 1.188 s in the generator, including
waiting for final logits. They spent 66 ms outside before starting
the first decode. Mean full occupancy dispatch spacing was 29.94 ms,
median 30.12 ms, and median event spacing 30.06 ms. The B16 stream
stays full through all 127 decode launches. Scheduling a turn between
the groups would advance as few as one request and insert a costly
tail. A shorter group of 12 or 15 still takes nearly a second.

The stock plugin interleaves at most two prefill steps followed by a
decode turn. For T4096, each subsequent user costs two chunks and
adds one decode turn. For T32768, 16 chunks overlap with eight
decode turns. All 16 users share just seven decode launches at the
longest length. Median B16 dispatch spacing across six intervening
intervals is 30.72 ms. Dispatch spacing under asynchronous TT execution
can include pending work from either phase. For example, the adapter
logs show 85.93 s in decode-to-prefill intervals because decode is
queued behind two outstanding prompt chunks. The 19.52 s spent in
prefill calls understates prompt cost by the same mechanism.

Using 16 times a single serial B1 prefill call plus 127 times median
full-occupancy spacing predicts about 15.53 s at T4096 and 106.8 s at
T32768. The residuals of 0.60 and 3.38 s include scheduling,
fragmentation, queue transitions, different expert sets and host
costs. This is a rough comparison against uninterrupted full B16
decode. No matched device-only trace was available for these exact
routes. An isolated benchmark with its own routes reported 31.45 ms
and 32.80 ms for the corresponding B16 feedback kernels, both longer
than the measured full occupancy dispatch spacing. Retain the two-to-one
policy. Removing interleaving risks leaving the first stream waiting
for the other 15 prefills, over 96 s for long prompts.

## Opt-in four-lane experiment

Use `--pack-prefill 4` and `--trace-bytes 128000000` in a server
with four or more lanes and prefix caching disabled. The B16 server
had only 17,588,224 bytes of trace space remaining after capture at
the default reservation. Short requests of 5–128 tokens with zero
starting positions and a final row are eligible. Tiny standalone
prompts, prefix-enabled sessions, partial prefills, continuations,
longer requests and incomplete groups retain the existing path.

Four independent 128-row segments share the original 512-row
embedding, dense and MoE programs. All GDP and DSA programs run as
four independent 128-row segments with disjoint residual rows. Their
logical offsets are zero and their state slots and page tables remain
separate. The four heads read the exact final valid residual row of
their segment. One prompt trace covers the group and the generator
takes the ordinary asynchronous TP4 snapshots on CQ0. Test via
`tt.check_packed` before any serving trial. Validate all logits,
the byte representation of all caches on all ranks, and selected
IDs, normalized inputs, update and residual in the first and last
expert layer. Passing the layer probes alone is insufficient to
enable this path by default.

A single contiguous T2048 prompt takes about 352 ms. Independent
attention, recurrent work and final rows make saving the entire
836 ms difference unlikely. Extrapolating 1797577323 synchronized
parts gives about 274 ms of GDP, 60 ms of DSA and 15 ms of heads
for sixteen individual prompts. A single 2048-row E pass costs
about 225 ms in that run. Grouping four at a time and allowing
for one to three leftover prompts suggests about 0.72–0.92 s
of short prefill work, a wall target of 4.64–4.84 s including
decode. These are estimates.
