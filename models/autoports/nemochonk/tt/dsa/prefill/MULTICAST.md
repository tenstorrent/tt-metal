# Multicast loaders for the long index scan

Six loaders each deliver pairs of 32-key BF16 pages to 16 query groups.
With `--multicast-halves`, 12 loaders each serve eight groups. In the
P811008 replay, halving the fanout raised mean last-index completion
from 22.45 to 24.43 µs per query (1797610569 and 1797613745). Both
replays matched recorded outputs, ordered indices and updated caches.
`--split-loaders` alternates consecutive loaders between NoC 0 and
NoC 1, preserving NCRISC ownership, arguments, destinations and local
storage. For two loaders of the same shard, each uses a different NoC.
The CPU descriptor test checked 900 paired programs on 25 physical
worker maps. The estimate was 0.08 h and host work took 0.03 h.

## Deferring the ready-signal barrier

At P811008 in 1797610569 each loader shares about 1600 pairs of
16 KiB. The DRAM floor for six such streams is 0.60 µs per query at
512 GB/s over 512 queries. Ideal injection per loader at 43.2 GB/s
is 1.19 µs per query for one physical rectangle. Fragmented rectangles
raise this cost. The critical reader spent 5.63 µs issuing reads and
waiting for arrivals. Overlapping 200–450 cycles of acknowledgement
latency per pair with the next payload at 1.35 GHz would save at most
0.46–1.04 µs per query under that assumption. Delayed credits and
compute can hide part or all of this effect. Estimated engineering
time was 0.14 h plus 0.05 h for replay. Host implementation and checks
took 0.04 h.

`--pipeline-ready` applies only to double-buffered raw-page loaders
for the six-shard scan. It adds no buffers. The ordering argument is
as follows.

1. The loader waits for all required acknowledgements for a slot
   before reusing that slot. It always completes the payload barrier
   before sending the corresponding ready signal.
2. Both the singleton `noc_async_write` and the rectangle
   `noc_semaphore_set_multicast` are nonposted writes from one
   semaphore word, separate from the data buffers and slot credits.
   Only this loader writes the source word. Filling another data
   buffer or waiting for credits cannot modify that word.
3. The next payload can reach a different slot before the previous
   signal. The next payload barrier drains **all** outstanding
   nonposted writes from this mover on its NoC. It therefore drains
   the previous signal before changing its source word or publishing
   the next signal. A credit wait does not delay hardware transfer of
   the pending signal.
4. Zero pairs return before any payload or ready write. A final pair,
   including the single-pair case, drains its signal before return.

A CPU harness ran the loader with a mock NoC that delivered arbitrary
pending packets out of order between barriers. It checked source-word
lifetime, exact payloads, slot reuse, signal order, final drains and
barrier counts. Across controls and candidates, 115200 schedules
covered 50035200 pairs with zero to 2731 pairs per run, 8 or 16
readers, 3 or 4 slots, both NoCs and singleton or rectangular routes.
The descriptor test compared 1800 programs and found only the intended
loader define changed. For the device comparison, add `--compare-ready`
to a real-input `prefill.check` replay with `--overlap-loader`. This
runs both configurations with the same inputs and checks transport.

## A striped buffer on the last shard

Real queries at prefix 811008 put most candidates on shard 5. In
1797611834 the mean over eight layers on the last worker was
20.46 µs/query through selection and 22.15 through the merge.
Proxies from 128 captured queries per layer predicted about 10564 to
15323 accepted entries per four rows on shard 5, versus 53 to 2176
on shard 0. The original loader can advance only three pairs beyond
the slowest of 16 readers.

`--striped-tail` retains the original logical shard boundaries, pilot,
score order, compaction, tie rules and cache layout. Five loaders keep
multicasting. The other seven cores (the last loader and six unused
cores) convert the last shard's shared keys into tiles once, distributed
one 32-key page per core in rotation. The 16 readers on this shard
fetch 8 KiB at a time over their existing NoCs. They can diverge by
two complete groups of 112 pages. When detachment is requested it
continues to apply to the other five shards.

At that prefix with early streaming, a worker sees about 3968 shared
pages. HiFi4 requires at least 256 cycles per page, 1.47 µs/query
at 1.35 GHz over 512 queries. At the 637 cycles/page of the tiled
score probe this becomes 3.66 µs. Transferring 16 copies over seven
ports at 43.2 GB/s per port takes at least 3.36 µs with one NoC.
An event simulation on the proxies, assuming 290 cycles of request
latency, two NoCs and 16–32 bytes per cycle on each port, estimated
a saving of 2.92–3.18 µs/query. This is a model, pending device
measurement. Estimated development was 0.4 h, with 0.05 h for replay.
Host work took about 0.12 h after the model.

### Storage and progress

Each source has 32 KiB of input buffering and three 128 KiB output
slots. The source announces its actual local ring base in the low
22 bits of a word and a generation starting at one in the high bits.
A later publication always gives the same base. The maximum table
has 1049600 tokens, so a shard needs fewer than 5500 pages, at most
50 groups. The seven status words occupy distinct aligned addresses
in INFO between the shortlist lengths and the scan timings.
Descriptors at 32768 pages gave 665600 bytes per source, below
745536 bytes per normal worker. Across 1200 paired programs the
host test verified the disjoint 96 compute, five multicast, seven
striped and two fabric cores, including all 8400 source routes.

* Every producer sends its page count to all three compute threads
  before returning, even if the count is zero. Unused sources,
  partial windows, short direct scans and empty windows need no
  registration, data or acknowledgements.
* On a full window the shared interval is common to every reader.
  The reader clears each active source's status before registering.
  A source waits for 16 registrations before publishing. Each
  reader waits only when entering that source's next group.
* A source gates the input to its tilizer **before** reusing a slot.
  A slot's cumulative acknowledgement count must reach 16 times
  the number of its previous uses. The next use cannot be
  acknowledged before it is published. The first three groups
  need no preceding acknowledgements.
* Each reader acknowledges a group after the last read barrier
  in it. It releases exactly the sources used, including on the
  final partial group. A source with fewer pages has no later group
  to wait for. Each source drains its last live slots before exit.
  Thus all dependencies either stay within one group in the order
  publication, read, release, or advance to a later group.

A CPU harness ran the actual loader and reader helpers using
cooperative tasks with randomized delays, mocked tile production,
stale status words and different base addresses on the seven
sources. With and without early streaming, it checked all starts
through 1049088 and 1552 interleaved schedules, including 147 empty
intervals. All 42614176 remote page reads matched their logical
key offsets. The harness also checked for stalled schedules, early
exits, overwrites before release and incomplete drains.

For a device comparison, add `--striped-tail` to the real-input
`prefill.check` command from 1797611834. For dynamic windows, use
the same flag on `prefill.trial` before `tt.dsa.prefill.check_windows`.

## Preparing each shared key tile once

At prefix 811008 the BF16 replay in 1797616034 measured a mean
22.06 µs/query to the final index result. Scoring 4224 pages at
the 1199 cycles/page of the raw microbenchmark takes 7.33 µs,
or 3.89 µs at 637 cycles/page with pre-tiled keys. The matrix
floor at 256 cycles/page is 1.56 µs. A model based on 1024 proxy
queries predicted less than 1 µs from changing the tilizer alone.
The aim is to overlap this work with finer-grained score filtering.
Engineering estimate 0.2 h plus 0.05 h for replay. Host work took
0.05 h.

`--shared-tiles` uses both data movers on each ordinary loader.
BRISC publishes the metadata even if the shared interval is empty.
NCRISC reads the same bank-ordered pages and publishes pairs to TRISC.
TRISC converts those pairs to tiles in a 384 KiB buffer. BRISC waits
for a pair, observes the existing consumer credits, broadcasts the
tiles and releases the pair after the payload barrier. The empty case
sends a zero count to TRISC and needs no registration. A common
interval ends on a pair boundary and a 24-pair buffer wraps in whole
pairs. Short, pilot and private intervals still use the original
row-major input. The consumer and producer derive the same shared
bounds including the pilot offset. All readers keep their assigned
sources until the final pair, so omit `--detach-at` when testing.
With `--striped-tail`, the seven independent sources retain their
single-page tilizers and their own flow control.

A cooperative CPU model used the actual feeder and multicast kernels
with a mock tilizer, randomized scheduling, three-slot credits and
16 readers. It completed 928 schedules with 566 empty intervals,
462806 shared pairs and 7404896 deliveries. Checks on 800 paired
descriptors verified the original packet routes, disjoint ownership
and unchanged 745536-byte high water at 32768 pages.

## Per-key masks for the long scan

In the 1797616034 replay, the last index result at prefix 811008
arrived after 22.06 µs/query on average. On 1024 captured-query
proxies, holding the initial bound for the entire scan would leave
7598–38022 candidates per query, depending on the layer. Updating
the bound at the normal checkpoints reduced the range to 3850–5930.
Rounding the lower bound down to BF16 increased those counts by
about 1–4%. With 80–240 extra cycles per page, 35–75 scalar cycles
per candidate, shared tilization and the seven striped sources, the
model estimated 3.88–5.95 µs/query of savings over the original scan.
The estimate for the mask work was 0.35 h and actual host work took
0.11 h.

`--key-masks` applies to full eight-query groups ending at or beyond
262144 positions. The pilot, the checkpoints at 8192 and 32768, and
the last checkpoint when enough keys remain each publish a conservative
BF16 lower bound. Two aliases of the same double-buffered tile queue
let each data mover write its own four rows. The compute kernel waits
for both publications. For the first tile it waits just after the
pilot. For subsequent updates it waits 512 keys past the checkpoint.
Alignment can defer publication by up to 448 keys, and the 64-key
lookahead means the last input required before publication is at most
448 + 64 − 32 = 480 keys past the checkpoint. The queue holds the
active tile and one future tile. A consumer never needs a future
score tile to release the current threshold.

Each ordered threshold is converted back to a lower FP32 bound and
rounded down to BF16. Positive subnormal bounds become zero. Negative
subnormal bounds become the smallest normal negative magnitude.
The local threshold can only increase. The coarse compactor, for
example, lowers its boundary to one below the crossing bin only when
at least 1024 previously admitted keys lie strictly below that bin.
Thus a stale bound remains conservative.

The score kernel retains the original FP32 blend. Two 16-key masks
occupy retired head slots, using disjoint powers of two and exact
FP32 sums. Each mask is at most 65535. Adding 2^23 places it in the
low 16 mantissa bits. The scalar selector combines the masks, visits
set bits in chronological order and applies the original exact
threshold. Deferred, partial and final pages always use the saved
raw scores, preserving compaction boundaries and tie rules.

The host tested 5568000 score positions over 300 rows with matching
candidate keys and IDs after compaction, including repeated keys,
negative scores, signed zeros, subnormals and extreme values. The
test passed again with address and undefined-behavior sanitizers.
All 4724742 active total-length and shard combinations and 8658952
inactive cases matched the update schedule with and without early
streaming. The SFPU helper compiled with the Blackhole compiler.
The 800 paired descriptors had a predicted 749632-byte high water
at 32768 pages. Add `--key-masks` to the 1797616034 replay, optionally
with `--shared-tiles` and `--striped-tail`. Omit `--detach-at` whenever
`--shared-tiles` is used.

## Computing histogram bins during the pilot

In 1797616034 at P811008 the pilot and private scan together took
3.55 µs per query. The first histogram and exchange alone cost
1.25 µs. With 96 readers fetching 8192 sampled and 8192 live keys
of 256 bytes each, the DRAM floor for 384 MiB across 512 queries at
512 GB/s is 1.54 µs. The corresponding HiFi4 floor is 0.19 µs.
The target is to save 0.9–1.3 µs per query. Estimated engineering
was 0.17 h plus 0.05 h for replay. Host work took 0.05 h.

With the opt-in `--pilot-bins`, the SFPU emits an exact bin number
for each sampled key. For the unsigned magnitude's top 13 bits z,
let d be z − 3680 clamped to [0,1023]. The positive bin is 1024 + d
because 11872 − 8192 = 3680. The negative bin is 1023 − d because
8191 − 3488 = 4703. Both zeros map to 1024. The bin occupies the
low halfword of a normal FP32 value with exponent 127.

Each mover increments independent even and odd counts. The existing
packed reduction sums the banks. At most 8192 entries contribute to
a row so the halfword counts cannot carry. NCRISC prefetches the
next key page while updating the histogram. Both initial inputs
are ready before the first wait. TRISC releases the current input
during tilization before publishing that page's scores. Therefore
reserving its slot at score arrival does not block on any subsequent
score. The final two pages issue no more reads. The sample size,
checkpoint schedule and ordinary score tiles remain unchanged.

The host compared all 4294967296 integer encodings against the
original bin function. A simulation ran the real histogram loops
for both halves with 6144 and 8192 samples, validating 34406400
increments, totals and input requests. A reduced sanitizer build
checked 3440640 increments. The isolated SFPU helper compiled for
Blackhole. The 800 descriptor comparisons preserved all packet
routes and allocated bytes. Add `--pilot-bins` to the 1797616034
replay for the timing and exact results check.

## Moving the last shard's terminal selection to the reducers

With the striped loader, 1797617615 passed all 24 real-input checks.
The mean index time fell from 22.15 to 18.04 µs per query compared
with 1797611834. Issuing reads and waiting for ready signals on the
critical worker fell from 6.35 to 2.17 µs. Its two local selections
still took 1.87 and 1.86 µs. Spreading four terminal selections per
mover across four reducers could save up to 1.4 µs of this work
before contention and earlier compactions. Reading all eight full
lists from one port takes at least 262144 bytes / 43.2 GB/s / 512,
or 0.012 µs/query. Estimate 0.23 h engineering and 0.05 h for replay.
The host implementation and tests took 0.05 h.

`--handoff-tail` activates at a window start of at least 262144.
Only the final shard forwards the true length and the original
candidates in their original slots. The other five shards complete
selection as usual. They each have more than 2048 causal keys per
row, so the sum of their padded lengths gives the last list's
destination. The result has exactly the same key and ID order.

* Each mover on shard five publishes up to four lengths after its final
  tile. The ordinary ready barrier waits for both movers. The source
  has no owned query rows and does no merge work. Its SORT and CUTOFF
  storage cannot be reused by attention until all reducers pass the
  existing release barrier.
* Each reducer has two independent 128 KiB areas. On an overflow
  row the last 32 KiB of one area hold up to 4096 keys and 4096
  offsets. The first 16 KiB hold the initial histogram and stable
  crossing list. The selector emits offsets into the ordinary ID
  destination, then gathers winners into the normal score and ID
  slots. Shorter lists arrive at their final addresses directly.
* Earlier shards are read only after this pass. Their destinations
  end at the last list's first element. The usual 96 KiB allocation
  bounds the combined merge inputs, and the last 32 KiB are again
  available as merge scratch.

A host mock checked the real selection and merge loops over 5153
lists, covering every length through 4096, all rows, equal keys,
narrow bins, extreme digits, maximal preceding lists and padding.
The gathered keys, IDs and selected order matched the original
selector. A second run enabled the narrower merge with address
and undefined-behavior sanitizers. All 800 descriptor comparisons
had identical allocation and routing. Add `--handoff-tail` to the
1797617615 command for the device check.

## A local lower bound from the recent sample

At P811008 in 1797617615 the slowest shard spent 7.18 µs per query
consuming scores including local selection, versus 1.56 µs/query for
the ideal matrix products. The global pilot must reserve replacements
from another shard. Before merging, each shard forwards at most its
own 2048 best keys. This gives the final shard a second pruning rule.

`--local-pilot` reads only the upper halfword of each saved count,
covering the five sampled ranges in the final shard. Capping each
count at 2048 retains the crossing bucket for rank 2048. If the fine
group was not saved, the coarse edge is a lower bound. Round that edge
down to the first 11-bit radix bucket and keep the entire bucket.
Every additional rejected key therefore ranks below at least 2048
sampled keys on that same shard, even when scores tie. No such key
could have entered the local shortlist for later refinement.

The local bound is enabled only when all five ranges remain disjoint
from every checkpoint. Their clipped counts then remain independently
available to later global passes. The second word of the existing
16-byte packet carries the bound. The other shards ignore it and
retain the global guard of 96 and margin of 8193. No new storage
or communication phase is required.

A host model over 1024 queries from eight P811008 captures reduced the
per-layer maximum accepted by one mover from 19305 to 13927 on average.
The estimated reduction on the striped loader was 1.04 µs per query,
or 0.75 µs with individual key masks. A host test checked 65536000
sample scores over 1600 packed summaries, plus 1554180 disjoint
schedules. Both checks passed with sanitizers. The original and
candidate selectors also agreed on all ordered winners in 320
synthetic rows with 43253760 input scores, including large tie groups.
These checks precede the device comparison of refined IDs. All 800
descriptor pairs preserved storage and routes. Estimated host effort
was 0.14 h and actual time was 0.07 h, plus 0.05 h for replay.
Add `--local-pilot` to the command from 1797617615.

## Avoiding physical gaps in the loader layout

With the striped tail in 1797617615, the last scan on shard three
averaged 15.11 µs/query. Shards zero through two averaged 13.93,
13.90 and 14.06. Issuing reads and waiting on arrivals on shard
three took 6.87 µs, versus 1.53–1.79 on those other three shards.
If the seven left columns of the Blackhole worker grid are present,
a pair of columns at logical x = 6 and 7 crosses the gap between
physical columns 7 and 10. A second 16 KiB payload for each pair of
shared pages takes at least 1.47 µs/query at prefix 811008, assuming
43.2 GB/s per port, 3968 pages and 512 queries. A predicted saving of
0.2–1.2 µs depends on the slowest remaining shard. Estimated host work
was 0.10 h and took 0.04 h, with another 0.05 h estimated for replay.

`--aligned-loaders` keeps both fabric senders fixed. It considers
all eleven loader columns in the first eight rows of the vertical
layout, plus the horizontal alternative. Only the five multicast
streams contribute to the maximum and total packet count. The
sixth stream uses unicast and needs no rectangular grouping.
Moving the loader column also moves four striped sources. All worker
and source peer addresses are derived from the resulting placement.

A host test built 1456 pairs of descriptors for all 364 choices of
eleven physical columns on the 14-column worker grid. All multicast
rectangles, unicast peers, 110 roles and allocations were checked.
The maximum and total packet count improved lexicographically on
744 programs and stayed the same on the rest. With seven left and
four right columns, loading at x = 6 brings the count from six to five.
All five multicast streams then need just one packet per page pair.
Add `--aligned-loaders` to 1797617615 for replay.

## Million-token timing and long scan options

The eight DSA layers in the 1048576-token profile 1797600720 took
261.4 s of 395.86 s. Their costs by successive 262144-token intervals
were 32.89, 59.76, 81.99 and 86.76 s. The useful HiFi4 work at
512 MAC/cycle on each of 110 workers at 1.35 GHz amounts to 7.404 s
for index scores, 0.462 s for sparse QK and PV and 1.086 s for the
projections. The causal index calculation uses four 128-wide heads
on each query beyond token 2048, distributed across four ranks.
At 96 active workers the 7.404 s becomes 8.48 s. Applying the
637 and 1199 cycles/page from 1797605006 to all main score pages
gives 21.1 s for tiled keys and 39.7 s for raw keys. These estimates
exclude scoring the extra pilot and doing selection.

At 512 GB/s per rank, full 512-token windows, six shards and four
pilot blocks, the early-stream geometry needs approximately 3.74 s
of DRAM reads for shared keys, 8.90 s for private keys and 5.13 s
for the pilot. This estimate uses 256 B per key, 96 private readers,
six shared readers and no detachment. A single read of every required
key per rank and window would take 4.29 s. Two 320 B compact KV reads
per selected position on the owning rank take another 5.36 s across
the full prompt. Compute and transfer overlap.

### Measured real-input replay at prefix 811008

The same eight layers were captured in 1797603235. Times in the
table are means in µs/query. The scan components use the last scan
worker. The index column uses the last result over the mesh. Wall
includes the standalone replay overhead. Different KV kernels and
the profiling overhead limit comparisons of wall times.

| Job | Scan variant | Private and pilot | Shared tail | Index | Wall |
| --- | --- | ---: | ---: | ---: | ---: |
| 1797605044 | Earlier pilot | 11.86 | 24.93 | 38.81 | 45.38 |
| 1797617615 | Striped tail | 3.59 | 12.64 | 18.04 | 24.11 |
| 1797618499 | Shared tiles alone | 3.57 | 17.18 | 22.57 | 28.55 |
| 1797619104 | Raw multicast | 3.57 | 16.63 | 22.00 | 28.56 |
| 1797619104 | Deferred signal barrier | 3.56 | 16.50 | 21.90 | 29.00 |
| 1797619220 | Per-key masks alone | 3.56 | 15.98 | 21.36 | 26.40 |

All recorded outputs, IDs and updated cache checks passed. Between
1797605044 and 1797617615, time spent consuming candidates fell
from 18.57 to 6.74, waiting for scores from 8.85 to 0.82 and
exchanging cutoffs from 4.53 to 2.38. In the striped shared tail,
1.99 went to cutoffs and about 1.87 to final selection, leaving
8.78 for the stream of 3968 pages, about 1529 cycles/page. The
merge after the scan took 1.65. Shard 5 finished last in seven
of eight layers.

To estimate the full prompt, retain the first quarter from
1797600720 and linearly interpolate the following three integrated
DSA costs at positions 262144, 811008 and 1048576. A range from
(16, 21, 25) to (20, 26, 31) µs/query per layer gives 158–188 s
for DSA, or 292–323 s overall assuming unchanged costs elsewhere.
These are forecasts pending an integrated run.

### How much index math could exact screening skip?

A CPU proxy sampled 2048 full 32-key pages per layer in 1797603235
and four groups of eight queries at offsets 0, 128, 256 and 384.
It used the sample quantile corresponding to the top 2048 out of
811008 keys as an optimistic threshold. Only 3.7–12.2% of 8×32
tiles contained a winner, depending on layer. A centroid and maximum
radius per key page rejected zero tiles. Giving each layer a PCA
basis and bounding the residual dot product by its Cauchy bound
left 99.99%, 96.8% and 74.3% of tiles active at 32, 64 and 96
dimensions respectively. Computing only positively weighted heads
for an upper bound still left about 73% active. Near-zero or
negative cutoffs defeat this shortcut. These results favor computing
all four scores and reducing subsequent scalar work.

### Eight versus sixteen queries per key page

Eight queries and four heads already fill all 32 output rows of a
HiFi4 tile. Sixteen queries require two output tiles. At fixed T512
and six logical shards this would reduce active workers from 96 to
48, doubling the main score floor to 16.97 s. Twelve physical shards
would restore utilization, but the existing 4096 key and ID pairs for
each of sixteen rows alone need 512 KiB. SORT and CUTOFF together
have 384 KiB including histogram and selector scratch. Changing
the partition also affects tie handling, near-cutoff rescoring and
the order of merging winners.

An alternative pairs adjacent Q8 workers within each logical shard.
Each consumes two of four common pages and computes both Q8 output
tiles per page. Each sends the first two faces of its peer's output
for both pages, 4096 B of FP32 scores and summaries. Each selector
then consumes all four pages in original order. Transmitting the
payload alone takes at least 128 cycles at 32 B/cycle. The workers
must also exchange readiness and credits, wait for both rows of
thresholds and handle private and deferred pages at the boundaries.
The shared loaders already issue one copy per key on each rank, so
the pair saves destination traffic but no common DRAM reads.

A CPU event model used candidate counts for 1024 queries, the
maximum of the two movers on each worker, per-slot credits from all
readers and the last arrival at each checkpoint. It assumes a
45-cycle masked hit, 42 cycles per nonempty row, 220000 cycles per
compaction, 1500 cycles per 16 KiB multicast and 1100 cycles of
credit latency. Under an optimistic 620 cycles per Q8 tile in Q16
and 750 cycles in Q8 with four slots, the shared stream costs are
as follows. These times exclude the checkpoints and final selection.

| Geometry | Exposed overhead per four pages | µs/query |
| --- | ---: | ---: |
| Q8 | 100 cycles | 5.37 |
| Q16 | 350 cycles | 5.26 |
| Q16 | 600 cycles | 5.61 |
| Q16 | 900 cycles | 6.04 |

Q16 needs to keep the entire exposed overhead below about 430 cycles
to beat the Q8 model. At 0.8–1.3 h estimated implementation effort,
the small potential gain favors retaining Q8.

### Next tests with Q8

1. Check shared tilization, masks and local pilot together. The
   calibrated model estimated 9.03 µs/query in the striped stream,
   8.85 with masks alone, 7.67 with masks and shared tilization,
   then 6.99 with the local pilot. Test before extending the design.
2. If this combination helps, process two tiled pages per dispatch
   and use four multicast slots in place. Keep raw direct inputs
   and use DATA for a 16-tile striped reader ring during indexing.
   Budget an extra 8192 B for IQ and verify the resulting 757824 B
   high water at 32768 pages. Increase the mask lag allowance before
   extending lookahead to 96 keys. A 640-key delay covers 448 keys of
   alignment plus this lookahead. A projected 750–850 cycles/page and
   1500–1750 cycles per multicast pair give about 5.6–6.5 µs/query
   in the shared stream. Estimate 0.4–0.7 h plus replay.
3. To reduce duplicate reads, share the interior of the pilot and
   first 8192 private positions in full windows starting at or beyond
   262144. For each shard start 64 keys after the latest possible
   first key of that phase and share 7552 keys. Enumerating all
   302186880 combinations of start, 8-query group and shard up to
   capacity 1049600 gave at least 64 private keys at each end in both
   phases. Every shared key precedes the window. Use a single sequence
   of credits across both phases and the main interval, including
   releases on phase boundaries. Keep the edges private and preserve
   the existing cutoff and replay order. This would save at most
   8.35 s of DRAM time, or 1.33 µs/query over the final three quarters.
   Expected exposed gain 0.3–0.85 µs/query, subject to pilot histogram
   and multicast delays. Estimate 0.45–0.8 h plus replay.

### Combined replay arguments

Use these repository-relative module arguments with the normal
device-job launcher and the recorded inputs from 1797603235. They
match 1797617615 with `--detach-at 3456` removed for the shared tilizer
and the four additional flags on the last line. For a same-process
comparison of the ready signal policy, append `--compare-ready`.

```text
-m models.autoports.nemochonk.tt.dsa.prefill.check \
  models/autoports/nemochonk/reference/_local/gold_32768 \
  --fabric --own-queries --tokens 512 --queries 8 --shards 6 --trim-merge \
  --compact --canonical --refine --scan-profile --split-index --compressed \
  --share-cutoff --fine-cutoff --prefetch-index --split-merge --ordered-bits \
  --split-kv --lookahead --fast-refine --four-head-refine --local-refine \
  --check-transport --screen-rows --multicast-after 32768 --align-cutoff \
  --global-cutoff --replay models/autoports/nemochonk/.work/1797603235-a1a634d6b3 \
  --repeats 1 --overlap-loader --adaptive-compact --screen-bands --scan-epochs \
  --sample-blocks 4 --fast-cutoff --paired-counts 1 --blend-and-screen \
  --fast-compact --kv-pairs --dual-sender --pilot-carry --pilot-tail 81920 \
  --early-stream --striped-tail \
  --shared-tiles --key-masks --aligned-loaders --local-pilot
```

The budget for this assessment and CPU experiments was 0.30 agent
hours. Analysis, modeling and documentation took 0.23 h. No new
device run is included in those hours.

## Sharing the pilot and first scan interval

Add `--share-startup` to the combined replay above. The option requires
the four-block pilot, early streaming, shared tilization and the striped
tail. It excludes `--detach-at` and variable pilot lengths. Binned
histograms, masks, local cutoffs and aligned loaders are independent.
The scan keeps the original source for partial windows and for starts
below 262144. No CB, semaphore, worker or persistent allocation changes.

For an active 512-token window, each source prepends two 7552-key
intervals to its main stream. Both start 64 keys after the latest
possible first key in their respective phases. The pilot can sample
later shards, so each source reads its page table through the start
of the window. All shared keys are older than the window. This lets
the loaders prefetch before the current cache writes complete.

Readers preserve score order, candidate IDs and cutoff boundaries.
The TRISCs bypass local tilization only inside the exact three shared
ranges. A single sequence of offsets indexes slots across phases.
Even if the pilot and scan use the same key, the two transfers own
different offsets. Each pilot replenishment releases the previous
shared page after its read barrier. At least two private pages at
the end guarantee the last release before the pilot cutoff. The
first scan interval likewise ends at least two pages before the
8192-key checkpoint. The main interval retains the usual alignment
for later cutoffs. On the seven-port stripe a group can span
phases. Each source publishes the entire group independently of
reader progress within it. Readers release it only after its last
page, including a partial final group. The largest range is now
5678 pages or 51 groups, within the ten-bit generation field.

At 512 GB/s, replacing 96 private reads by six shared reads for
15104 BF16 index keys saves 1.33 µs/query of DRAM time. Estimated
exposed gain is 0.3–0.85 µs/query. The engineering estimate was
0.45–0.8 h. Reusing the feeder and reader mocks reduced host work
to about 0.10 h, with 0.05 h estimated for replay.

Host checks covered 302186880 active ranges and 20456466 inactive
or earlier ranges. Cooperative CPU tests under undefined-behavior
sanitization exercised the actual loader kernels with mocked NoCs
and tilizers. Across 840 multicast and 1552 striped schedules the
mocks checked 19493664 ordinary and 56829440 striped page deliveries,
including both signal policies, credit wrap, phases, partial windows
and final drains. Comparing 2048 pairs of mocked descriptors found
only the intended define changed.

In job 1797619924 the Blackhole linker tried to spill SFPU values
across calls in the binned pilot. Forcing the vector helpers inline
fixed the isolated link with the blend, mask and bin paths at
`-Os`, `-O2` and `-O3` with LTO. This separate repair took 0.01 h.

## Direct delivery of groups of shared index tiles

In replay 1797622523 all 24 comparisons passed. The eight 811008-key
captures averaged 24.23 µs/query overall, 17.70 for indexing, 3.62 for
startup and 12.35 for the shared scan. The corresponding last-worker
service estimates on shards 0–5 were 10.49, 11.08, 11.43, 8.76, 11.48
and 7.19 µs/query. These subtract the same worker's cutoff time and
median private interval from scan time, adding back 0.32 µs/query of
overlapping private cutoff. Accelerating the first five by 20%, 30% or
40% while fixing the stripe suggests 2.32, 3.48 or 4.29 µs/query of
headroom before downstream waits. Startup sharing alone in 1797623260
took 3.30 µs/query at 25.05 overall, so it remains separate.

The shared 3968 pages per ordinary shard need at least 1.47 µs/query
for HiFi4 score matmuls at 256 cycles/page, or 3.66 µs/query at the
637 cycles/page observed on pretilized input in 1797605006. Sending
each 8192-byte page once at 43.2 GB/s also costs at least 1.47 µs/query
per route. The experiment aims to recover some of the difference by
sharing the tilization, directly feeding score matmuls from the multicast
buffers and amortizing barriers over four or six pages.

Before implementing, a CPU event model used 16 groups of eight queries
per layer from all eight captures at 811008. Counts came from BF16 score
masks with local pilot thresholds. The model charged 820 cycles/page,
55 per set bit, 42 per active row and 220k per compaction. At three
slots, 3550 cycles/pair and 1300 cycles for credit return it estimated
10.30 µs/query of streaming time. Adding 1550 cycles to the credit lag
and grouping six pages at 10500, 8250 or 6700 cycles/group gave 10.13,
8.01 or 6.60 µs/query. Restoring 16 tables of up to 128 KiB per loader
adds a floor of 0.095 µs/query at 43.2 GB/s. The target net saving is
1.5–3.4 µs/query if the source sustains the higher rate. Flat throughput
or waits on the slowest reader can erase the gain.

Use the combined replay arguments above (1797622523) with each of

* `--ring-pairs 3`
* `--ring-pairs 3 --handoff-tail --pilot-bins`

Keep `--check-transport` and `--scan-epochs`. Compare IDs and outputs
exactly and examine the additional per-shard group counts and mean
times for feeder waits, credits, broadcast, signaling (excluding the
last ready signal) and table restoration. If credits dominate, repeat
with `--ring-pairs 2`. Default zero leaves the existing path selected.
The option requires shared tiles, a striped tail, early streaming and
split KV. It excludes startup sharing, detachment, pipeline readiness,
explicit split loaders and expanded compact lists. No cutoff boundary,
candidate order, arithmetic, or persistent allocation changes.

The first five shards spread their loaders over both NoCs. Each feeder
reads DRAM on the opposite NoC to its multicast writer. The source
holds two raw groups in CB39 and 24 tiled pairs in CB40, divisible by
both group sizes. A short final group still contains whole pairs.
The destination aliases TEMP as CB43, with five 32 KiB slots for two
pairs or three 48 KiB slots for three. With masks, mocked descriptor
high water was 774208 or 757824 bytes respectively.

Before registration, each reader completes the private scan reads and
saves the page addresses needed by its ragged suffix at byte 16384 in
SUMS, above the 8 KiB query tile area. The loader waits for all 16
registrations before overwriting their tables. A payload barrier
precedes its ready signal. The reader exposes one page at a time to
TRISC and acknowledges each reused slot only after the group's final
SECOND_LOGITS page has arrived. Loader semaphores 6–10 or 8–10 count
all 16 retirements per generation. After draining scores each reader
copies the needed table bytes back from the loader at the common L1
offset. A read barrier precedes both the second registration and merge
release. The loader holds its table until all 32 registrations. Empty
intervals require no registration. The existing seven-port final stripe
keeps its own protocol throughout.

CPU checks under undefined-behavior sanitization used the actual
broadcast and feeder kernels with mocked NoCs, tilizers and delayed
readers. Across 3360 schedules, 2299 empty, they checked 33089344 page
deliveries, 16976 table restores, 69535 suffix accesses and 6920848
credits including registrations. Cases covered permuted tables, both
NoCs, both widths, blocks of 32 and 64, ordinary and balanced shards,
ring wrap and final partial groups. A separate cutoff simulation
compared the most advanced demand including two pages of lookahead
against the slowest reader's released slots through prefix 1049088.
Across 11173908480 checkpoint interactions, the maximum required
depths were four of five and three of three slots respectively. Mocked
descriptor checks covered 2048 pairs and rejected incompatible options.
Device compilation, trace replay, exact equality and timings remain
to be checked. Estimated effort was 0.42 agent hours for the change
and 0.08 for replay. Analysis, implementation and CPU checks took
about 0.27 h.

## Keeping the score pipeline busy

The BF16 1048576 prompt in 1797625358 finished in 259.859 s. The
synchronized run reached 152.11 s in DSA by token 1032192, approximately
155 s for all tokens by extrapolating the last interval. The later
suffix check failed separately. In the compact P811008 replay
1797626496, three pairs per ring group passed all 24 checks. Across
eight layers, mean index time was 15.24 µs/query, compared with 17.70
in 1797622523. The last scan moved to shard five in all eight layers.
On the five multicast sources, mean feeder wait was 0.022, credits
1.84, payload 4.26 and ready signals 1.96 µs/query. The slowest source
by payload was shard four at 5.21, plus 2.25 in signals. Shard five's
critical reader spent 0.68 issuing reads and 1.04 in read barriers.

I considered retaining the 49152 pilot scores per query. Across all
512 queries in each of eight P811008 captures, an FP32 proxy using a
guarded top-2144 edge admitted up to 39358 scores for a single worker's
eight rows of 8192 samples. Even with an extra local coarse bound the
maximum was 14054, over 82 KiB at six bytes per entry. At peak, a
solution would need overflow handling or separate scratch. Using the
same scan service estimate as above, eliminating all shard-five work
in the balanced 1797624565 replay still leaves the same maximum on
another shard in each layer. This favors improving the full pipeline.

Three independent flags apply to the long 512-row program and can be
combined. They add no CB, semaphore, DRAM allocation or persistent
state. In a 4096-row prompt, each of the eight 512-row windows uses
its own absolute start, page table and live count as before.

* `--flow-ring` requires the grouped ring. After sending each ready
  signal except the last, the loader can start the next payload.
  Its barrier drains both nonposted writes before reuse of the
  semaphore source word. Earlier payload barriers still precede
  their respective ready signals. The last signal always drains.
  The consumer publishes each whole group to compute in a single
  contiguous reservation.
* In this same mode, the final shard borrows its TEMP page table
  for striped DMA after saving the suffix. Shard five has no output
  or merge rows, so it never gathers or rescores from that table.
  Every other shard still restores its table. One group is available
  while the next is in flight. Two groups plus two lookahead pages
  need 14 of 18 slots or 10 of 20. A group can cross one 112-page
  stripe boundary. The per-port credits are issued only after its
  read barrier, including the final partial group. Two full stripes
  of slack cover the crossing.
* `--pair-stream` requires pretilized shared inputs and the striped
  tail. The score kernel combines two pages when both are shared and
  the output slot is even. Four FP32 destination tiles hold two
  products, weights and optionally a threshold. Each product uses
  the same four channel tiles in order and the same weighted sum.
  The two inputs are consumed one at a time so the source may wrap.
  Both output aliases hold four FP32 pages. No pair crosses a mask
  update or the boundary with the pilot or private scan.
* `--window-stream` requires the grouped ring. Start sharing after
  2048 keys and two pages of lookahead on full windows at or above
  32768. Each reader completes the initial checkpoint before it can
  wait on the first group. The 16 starts on a rank span 15 pages.
  The largest slope for any multicast shard boundary is 101/144,
  giving at most 11 pages of skew. Add two lookahead pages and round
  the outstanding credit down to the previous complete group. At
  worst this needs 13 + 5 = 18 pages with three pairs or 13 + 3 = 16
  with two. The striped shard has 224 pages of slack. Thus each
  reader reaches every cutoff at its exact logical position without
  deferring and replaying extra pages. The original thresholds,
  histogram inputs, tie handling and refinement remain unchanged.

On rank zero across all eight layers starting at 32768, counting each
actual private read and one shared copy per shard gives DRAM floors
of 14.13 + 3.73 s originally and 6.94 + 4.18 s with earlier sharing.
At the 637 cycles/page of the tiled probe the shared score term grows
from 18.32 to 20.53 s. HiFi4 product count is unchanged. In the event
model at P811008, reducing a masked page from 820 to 680 cycles saved
0.59 µs/query when six pages could be delivered every 4800 cycles, but
only 0.05 at 6700 cycles. Hiding the ready barrier alone could save at
most its 1.96 µs/query average before overlap. Target a combined 1–2
µs/query on the long replay and 5–12 s over the prompt, contingent on
the remaining credit waits and tail selection.

CPU checks used the actual broadcast and stripe helpers with mocked
NoCs, including delayed and reordered notifications between barriers.
With undefined-behavior sanitization, 6720 multicast schedules covered
92931552 page deliveries and 53760 table restores. A further 3284
striped schedules checked 105681184 remote reads, ring occupancy and
suffix addresses. Cutoff sweeps through prefix 1049088 found no
unsatisfied credit dependency in 11946946560 checkpoint interactions.
A combined score and cutoff model processed 227064352 pages across
984 windows. The extracted score loop checked 405076856 page
dispatches, including 2816275 wraps within pairs. The isolated SFPU
functions compiled for Blackhole at three optimization levels.
Comparing 5120 pairs of descriptors verified unchanged allocations
and routes for both BF16 and compact KV, including 4096-row offsets.

Replay 1797626496 unchanged as a control. For the first candidate
add `--flow-ring --pair-stream`, then also `--window-stream`.
Keep the same pilot and handoff settings on both sides of each
comparison. For BF16 storage use the existing expanded or native
replay controls. For a dynamic window check, include prefixes near
32768, 196608, 262144, 491520, 811008 and the maximum. The long model
configuration needs detachment disabled with shared tiles. All
hardware checks of these new flags remain pending. Estimated 0.50 h
engineering plus 0.08 h replay. Host work took about 0.26 h.

### Overlap the final shard's checkpoint with further scoring

The three-pair replay at 811008 in 1797626496 measured 15.24 µs per
query of index work, including 2.13 µs waiting for histograms on the
last shard. That shard never reads other workers' histograms. A CPU
proxy used all eight layers captured by 1797603235, 16 groups per
layer and two movers per group. Splitting the measured wait in
proportion to checkpoint time gave 0.316, 0.689 and 1.122 µs. With
a 760-cycle minimum per 32-key page, the projected overlap for 8192,
16384 and 20480 more keys was at most 0.81, 1.56 and 1.81 µs. Charging
52 cycles per extra key and 40 per extra nonempty row gave 0.036,
0.103 and 0.144 µs of additional work. The middle case reached the
space guard in 0 of 256 mover traces, the largest in 3. These estimates
assign all stall to non-pilot checkpoints and omit incoming scan skew.
The working target is 0.5–1.2 µs per query at this prefix.

With `--defer-tail 16384`, only the final shard sends both votes
together after publishing its histograms. The five peers still see
exactly one arrival and one release. Five lower digits per phase in
base eight cannot hide a missing higher digit. The last shard polls the
ordinary final release before reusing any histogram or receiving its
threshold. Between polls it can append at most 4064 minus the longest
candidate list, rounded down to a page. This prevents compaction and
keeps all four histograms live. Filtering the entire list in order then
removes precisely the additionally admitted keys. With key masks the
SFPU uses the earlier conservative floor until the fixed switch, 512
keys beyond the latest poll. Every poll completes before any subsequent
checkpoint, final selection or handoff. Near the end the ordinary
blocking path remains active. No new phase, L1 allocation or semaphore
is needed.

A CPU harness used the actual pilot, quantile, cutoff and selection
code with six cooperative workers and a simulated NoC. All 1100 paired
runs preserved the threshold and candidate order after each overlap
window and the terminal IDs. Cases included equal scores, signed zeros,
largest finite magnitudes, ascending runs and decreasing scores, partial
pages, dense pressure, masked and unmasked scans, balanced intervals,
pilot bins and handoff. The descriptor comparison covered 1920 BF16
and compact program pairs with identical placement and allocations.

For a replay, retain the flags of 1797626496, add `--flow-ring
--pair-stream --window-stream` as a control, then repeat with
`--defer-tail 16384`. Use the same pair for native or expanded BF16
and retain the same masks, pilot bins and handoff flags on both sides.
The scan profile reports the extra keys before each threshold per
mover. Device validation pending. Estimated 0.32–0.55 h plus 0.08 h
replay. Host work took approximately 0.19 h.

## Alternating multicast groups across both NoCs

The P811008 control results in µs per query showed where the scan
stalled. Each comparison includes all eight captured layers.

| Replay | KV and variant | Index | Scan | Private | Shared | Host |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1797622523 | Compact shared tiles | 17.697 | 16.012 | 3.616 | 12.353 | 24.228 |
| 1797626496 | Compact ring | 15.242 | 13.562 | 3.593 | 9.731 | 21.898 |
| 1797627840 | Expanded balanced stripe | 15.291 | 13.603 | 2.385 | 11.083 | 20.625 |
| 1797628768 | Compact ring, bins and handoff | 13.486 | 11.404 | 2.412 | 8.982 | 20.124 |
| 1797628830 | Expanded ring with bins | 14.119 | 12.398 | 2.404 | 9.953 | 20.057 |

In 1797628768, shard four finished last for seven layers and shard
two for one. The multicast loader for shard four spent 5.194 µs on
payload transfers, 2.264 on notifications and 1.097 on credits.
A single copy of 3968 pages of 8192 bytes needs at least 1.47 µs per
query on one 43.2 GB/s port, 0.735 with perfect use of both ports.
The matmul floor remains 1.47 µs on each reader. A CPU event model
using the eight capture sets and observed payload costs estimated
7.68 µs of ordinary scan service, versus 8.18 estimated from counters
on shard four. Varying page service between 760 and 900 cycles,
adding 1600 to 3200 cycles per group on each producer and inflating
payload latency by 10–30% for contention predicted a 0.29–0.84 µs
improvement over the modeled flow, paired and windowed control. The
last stripe limits this gain if its selection still dominates. With
a benefit proportional to context beyond 262144, each 1 µs saved at
811008 is about 5.08 s over eight layers and a million-token prompt.
The dual sender alone would then be worth 1.5–4.3 s.

With `--dual-ring`, the BRISC and NCRISC on each of the five ordinary
loaders both fetch and multicast. Even groups use the old sender's
NoC, odd groups the opposite. Each gets private 2-group input and
output queues, CB49–52. The same TRISC tilizes every pair in logical
order. A mover primes its first input before waiting for registration,
then issues up to one more asynchronous read. Its current output proves
the corresponding input reached the tilizer, so the following input
can be published and one further group reserved while transmitting.
No queue holds more than two groups. This saves 96 KiB per multicast
loader with three pairs per group and 192 KiB with two. The reader,
striped loader and communication allocations are unchanged.

* The original metadata semaphore gates the odd loader. The BRISC
  sends exactly one count to each compute thread, including on empty
  windows. A lane with no payload does no registration or transmission.
* Both movers wait for all 16 readers to register before writing TEMP.
  Every group uses the existing slot and credit target based on its
  global sequence number. A reuse needs 16 acknowledgements of the
  previous generation, whose payload was earlier in logical order.
  Since the tilizer receives both first groups before either sender
  can need credits, a stalled sender cannot prevent an earlier group
  from being produced. Readers still retire groups in order.
* A sender drains each payload before announcing it. Reader semaphore
  11 has only the even writer and 10 only the odd writer. The odd
  source word uses loader semaphore 4, disjoint from metadata and
  credits. Each source drains the notification before reusing its
  word and drains the last one explicitly. Both active senders wait
  for all readers to restore the table. The scan profile reports the
  busier sender and the total number of groups.

CPU mocks exercised the actual tilizer and both loader bodies with
undefined-behavior sanitization. Of 3360 schedules, 1675 were idle and
143 used only the even sender. The tests verified 45815328 page
deliveries, 26960 page-table restores and 9504592 credits including
registrations. The 1280 descriptor pairs checked core roles, route
arguments, placement, memory and the normalized key capture flag. Estimated 0.35 h engineering and 0.06 h
for replay. CPU design, implementation, testing and integration took
about 0.23 h.

For compact replay, add `--ring-pairs 3 --pilot-bins --handoff-tail
--flow-ring --pair-stream --window-stream` to the combined arguments
above. For the expanded BF16 version, replace `--compressed
--fast-compact --kv-pairs` with `--expand-replay`. Keep the same
flags on a second run and add `--dual-ring`. Other cutoff options can
be held fixed in both runs. Require exact output, ID and cache checks.
Hardware validation of the dual sender schedule is pending.

## Six peer relays for the shared index scan

In the expanded BF16 replay 1797629310 at P811008, the mean index
arrival was 13.532 µs/query and the mean wall time was 19.404. The
shard-four sender spent 7.28 µs on payloads and 1.67 waiting for
credits. Shard five's 4.41 µs on scalar consumption included about
1.7 µs of final selection, already targeted by the handoff trial.
At 4160 shared pages the per-reader HiFi4 score floor is 1.54 µs
(256 cycles per page). The same floor applies to one 8 KiB copy
per page per 32 B/cycle port. With six concurrent page requests from
all 16 readers, one source serving 16 replies per six pages needs at
least 4.11 µs on one port if all readers progress in lockstep.

The opt-in `--relay-ring` replaces the five ordinary multicast loaders
and seven striped loaders with six sources, one per shard. Each writes
one copy of a 16-page block, one page per reader, then multicasts
a single ready counter. Readers rotate their first requests among
up to six sources and pull the pages into their usual chronological
slots. The score, threshold, selection and merge code is unchanged.
Six workers are free for a potential following-window pilot. This
trial leaves them idle and adds no memory or program launches.

A CPU simulation used 128 recorded queries per layer from each
of the eight P811008 captures, allowing 55 cycles per potential
hit, 42 per active row and 220000 per compaction. With 760–860 cycles
of minimum service per score page, 580–930 cycles of sender cost per
page and 50 additional exposed cycles per reader page, the model
predicted 0.63–1.07 µs/query of savings before terminal selection.
At 960 cycles of service and 140 extra cycles for reads, the same
model predicted a 0.28 µs regression. The central risk is exposed
NoC contention. Each 1 µs saved at P811008 is about 5.08 s over
eight layers for linear scaling above 262144. This change alone
is unlikely to save 4% of end-to-end cold prompt time.

* The final 40 KiB of SUMS holds five generation slots. IQ uses
  the first 8 KiB. The saved page-table suffix starts at 16 KiB
  and fits below 24 KiB. TEMP still holds the three six-page score
  groups. The publisher waits for all 16 registrations. Empty and
  partial windows bypass all relay traffic.
* A reader releases a block only after its final local read barrier.
  One six-page transfer can finish two blocks at the end. Each slot
  has a separate generation counter on the loader. Reuse requires
  16 votes per previous generation. A transfer extending past a block
  boundary consumes at most four pages of the next block. The
  64-page lead covers this, the two-page score lookahead and up to
  15 pages of checkpoint skew. Skew cannot stop an earlier retirement.
* Payload barriers drain the preceding ready signal before reusing
  its source word. After all last-block credits arrive, the sender
  releases SUMS on every reader. This signal is needed only before
  Q input can reach the compute kernel. The sender also waits for
  all table restores before it exits.

CPU mocks ran the feeder, tilizer, relay and table restoration with
randomized scheduling and reordering before NoC barriers. Undefined
behavior sanitization covered 3066 schedules, including 1814 idle
cases, 36542944 page deliveries and 20032 table restores. Block
sizes were 32, 64 and 128. Another 640 descriptor pairs verified
routes, the six freed workers, unchanged allocation sizes on every
remaining worker, and rejection of unsupported options.

For the expanded replay, take the combined arguments above, replace
`--compressed --fast-compact --kv-pairs` with `--expand-replay`, and
add `--ring-pairs 3 --pilot-bins --flow-ring --pair-stream
--window-stream`. Run again with `--relay-ring`. Keep `--handoff-tail`
identical on both sides when testing that combination. Relay mode
excludes `--dual-ring` and `--defer-tail`. Require identical ordered
IDs, cache updates and outputs. Check both the six loader counters
and uninstrumented wall time before changing any default.

Estimated 0.21 h for analysis, 0.40 h engineering and 0.08 h for
device checks. Actual CPU work was about 0.18 h for analysis and
0.10 h for implementation and checks. Device replay is pending.

In 1797633941, the first expanded replay matched the recorded heads
and failed the nonnegative timing check. The relay publisher initialized
six words. The table restoration step copied eight, overwriting the
reader's zeroes in event slots 30 and 31 with stale loader data.
Initializing all eight sender words, as on the other rings, preserves
the existing checks. A CPU reproducer filled the sender record with
0xffffffff before every invocation and failed on the original version.
With the fix, all 19888 table restores in 3066 schedules preserved
zeroes in both reserved words. The mock used undefined behavior
sanitization and the three block sizes above. Estimated 0.03 h,
actual 0.015 h for investigation and testing. Repeat the same
expanded replay before considering performance.

## Resident index queries and point-to-point scores

At prefix 811008, expanded replay 1797631810 averaged 16.953 µs per
query. The index took 13.067 µs including 1.444 µs private work and
9.532 µs on the shared stream. That stream retains 16-way key reuse
but broadcasts 8192 bytes per page of 32 keys to each query worker.
This standalone probe reverses ownership within each 16-worker shard.
Each worker keeps all 16 query tilesets and scores one of 16 consecutive
key pages against each. It sends 1536 bytes per result by unicast. The
packet contains FP32 scores for eight queries and the production mask
area, preserving the original face offsets. Query owners can consume
the 16 packets in chronological order. The probe uses synthetic inputs
and leaves the production descriptor and selection code unchanged.

For a 4160-page stream, four HiFi4 products cost at least 256 cycles
per page, or 1.54 µs per query over 512 queries at 1.35 GHz. Payload
injection alone at 32 bytes per cycle costs 0.29 µs per query. DRAM
reads of 96 × 4160 × 8192 bytes at 512 GB/s cost 0.78 µs per query.
These bounds can overlap. The prior tiled Q8 score microbenchmark
1797605006 took 637 cycles per page including the SFPU and packing.
A CPU scheduling model used eight layers of captured mask activity
with 55 cycles per hit, 42 per active row, 220k per compaction,
300–430 cycles of base selection per page and 930 per publication.
It takes the slower mover and models three slots with release by all
16 peers. At 610–670 score cycles per page it suggests roughly
5.4–5.9 µs of shared work plus 0.45–0.7 µs for checkpoints. Assuming
linear savings above 262144 tokens across eight attention layers,
this could save approximately 15–19 s during a million-token prompt.
The estimate excludes integration effects and depends on overlapping
packet exchange, selection, and key loads.

Run under the normal four-rank job wrapper.

```sh
python -m models.autoports.nemochonk.tt.dsa.prefill.resident.run
```

Compare paired scoring, inverted scoring, inverted with packet
exchange, and finally that exchange with raw DRAM reads and tilization.
The 24- and 264-round difference measures 3840 score pages after
subtracting setup and final drain. The entry barrier registers all
receivers. Each publisher announces a round only after all payload
writes drain. A receiver votes to release a slot only after observing
all 16 announcements and consuming its packets. Before wrap every
publisher requires all 16 releases for that slot. No generation can
advance past a reader or sender still waiting for the prior count.
The receiver checks one live score per packet per generation on the
host, plus all words from the final generation against the paired
control on every rank. The control must also match the CPU score
tolerance and the all-hit and no-hit masks. Raw keys cycle over 16
pages per shard. The test omits page-table lookup, threshold updates,
selection, and final merge. Integration still needs exact replay of
the real scores, IDs and cache updates. The probe uses 452608–468992
bytes of CBs per worker. A projected integrated schedule requires
about 712 KiB including selector and ID storage, subject to a full
lifetime and offset audit.

The eight CPU descriptor tests passed and 16 intentional corruptions
were detected. A randomized C++ mock executed the two data movers
against tagged score tiles and reordered completions under undefined
behavior sanitization. All eight cases retired all CBs and matched
every audited word across 884736 routed packets. The isolated SFPU
function linked at 724–728 bytes with the Blackhole compiler. These
tests do not exercise hardware. Estimated 0.25 h analysis, 0.35–0.50 h
implementation and 0.04 h device time. Actual CPU work was about
0.14 h analysis and 0.19 h implementation and checks. Board results
are pending.

Standalone run 1797636088 at 451244eab4 passed all eight configurations
on all ranks. The relative score error against CPU was 0.0003233.
Paired control, resident, resident with peer exchange and resident with
exchange and DRAM took 691.1, 702.3, 712.4 and 753.9 cycles per page
respectively. The last corresponds to 4.54 µs/query at P811008.

The comparison changed with relay replay 1797635704. Its wall time was
15.705 µs/query and the shared stream 8.597, including about 2 µs of
terminal selection that the handoff option can move off the critical
path. A follow-up CPU event model used 128 queries from each of the
eight 811008 captures, FP32 proxy scores, 36–48 cycles per prospective
hit, 25–33 per active row and up to 220000 per intermediate compaction.
It accounted for pair production, peer readiness, three slots, both
selector movers, and checkpoint boundaries. At 754 cycles the resident
stream cost 5.37–5.89 µs/query before histogram work. Swapping two
rows per mover between the sparse second and dense sixth shards gave
4.95–5.20 before that work. At least three full exchanges of candidates
and updated masks would be needed to preserve the original checkpoint
and tie order. An integration plan reusing TEMP for the 16 IQ groups
after private reads and adding a 32 KiB packed weight bank approaches
750 KiB of CB storage. The estimated benefit over relay with handoff
is only about 0.1–0.7 µs/query, with substantial scheduling risk and
0.9 h projected implementation time. Keep this as a standalone probe.

## Overlapping two groups of peer reads

The opt-in `--relay-prefetch` requires `--relay-ring --peer-signals`
and both prefetch and lookahead. Only the reader kernel acquires a
new define. No CB, semaphore, persistent state or launch is added.
Slot order, key addresses and chronological consumption are unchanged.
The unmodified path handles private reads, partial or empty windows,
and short prefixes.

NCRISC fetches six-page groups. It waits for group zero, publishes it
and starts group one. At the third page of group g, two-page lookahead
has consumed the last score through g−1. TRISC has already unpacked
and retired that score's inputs. Group g+2 may reuse the slot of g−1,
allowing ten pages before its publication. A cumulative reservation
includes all of g+1 and the live pages of g+2. The previous reservation
and the new one can span a ring wrap, but each DMA group is contiguous.
Only the last group can be partial. Parity tags 1 and 2 isolate the
two pending groups and the read command resets to tag 0 between
groups. An unrelated read barrier may drain a later group early.
Publication still waits on the oldest tag and pushes its pages first.
Credits follow publication exactly as before. The loader's 64-page
lead covers up to 15 pages of inter-query skew, two lookahead pages,
and all 18 physical pages including a partial upcoming relay block.

In 1797635704, the slowest shard spent 1.714 µs/query issuing reads
and 0.785 waiting for scores. The compute floor at 4160 pages is
1.54 µs/query. With 735–775 cycles per math page and 4100–4800 cycles
per six-page delivery, a simulation including the two output queues,
checkpoint rendezvous and read lookahead predicted a central gain of
0.2–0.6 µs/query. This corresponds to 1–3 s at a million tokens for
eight attention layers if the benefit scales with context above
262144. Splitting alternate groups across both movers saved only
another 0.01 µs/query in that model.

A randomized C++ mock used the actual loader and reader code with
out-of-order completion, old-slot poisoning and undefined behavior
sanitization. For 32-, 64- and 128-token blocks, 4182 unicast
schedules delivered 42706560 pages and restored 41952 tables. Of
these schedules 1560 had no common interval. Another 3066 mixed
rectangle schedules delivered 36378688 pages. A separate liveness
model covered 696 start/rank combinations over all 96 workers,
166212 cutoff checks and 182918144 score pages. A host descriptor
comparison checked 640 rank programs, including prompt widths 512
and 4096, and preserved existing controls. No device action was
part of these CPU checks.

Use the four-rank job wrapper with these arguments. Omit only
`--relay-prefetch` for the control. Keep the external clock and the
existing ID, output, cache and event checks.

```sh
M=models/autoports/nemochonk
python -m models.autoports.nemochonk.tt.dsa.prefill.check "$M/reference/_local/gold_32768" \
  --fabric --own-queries --tokens 512 --queries 8 --shards 6 --trim-merge --compact \
  --canonical --refine --scan-profile --split-index --expand-replay --share-cutoff \
  --fine-cutoff --prefetch-index --split-merge --ordered-bits --split-kv --lookahead \
  --fast-refine --four-head-refine --local-refine --check-transport --screen-rows \
  --multicast-after 32768 --align-cutoff --global-cutoff --replay "$M/.work/1797603235-a1a634d6b3" \
  --repeats 1 --overlap-loader --adaptive-compact --screen-bands --scan-epochs \
  --sample-blocks 4 --fast-cutoff --paired-counts 1 --blend-and-screen --block-qk \
  --dual-sender --pilot-carry --pilot-tail 81920 --early-stream --pilot-bins \
  --striped-tail --shared-tiles --key-masks --aligned-loaders --local-pilot \
  --ring-pairs 3 --flow-ring --pair-stream --window-stream --relay-ring \
  --peer-signals --handoff-tail --relay-prefetch
```

Estimated 0.25–0.40 h design, 0.18–0.25 h for the tagged reader and
0.04 h device time. Actual CPU work from 23:22 to 23:39 UTC was
approximately 0.20 h design and 0.08 h implementation and validation.

## Retaining score metadata on Blackhole

In 1797637109 (six shards, relay with peer signals and handoff) the mean
at P811008 was 14.151 µs/query. The index took 10.126 including 8.187
scan, split into 1.439 direct and 6.736 streaming. The tagged prefetch
experiment 1797637439 finished in 14.207. The tiled paired control in
1797636088 needed 691 cycles per page, versus a HiFi4 arithmetic floor
of 256 cycles (four 32×32 matrix products). Removing 100–170 cycles of
setup and copies per page would save at most 0.60–1.02 µs/query over
4160 streamed pages per 512-row window at 1.35 GHz. Data movement or
selection could hide some or all of the saving.

`resident.run --retained-pairs` compares the existing paired control and
an opt-in mode on the same 96 workers. Each destination half keeps the
mix and threshold in its last two FP32 tiles. MATH invalidates only the
eight score faces after acquire, while PACK releases each section without
clearing it. Every 251 pairs the experiment refreshes both halves,
including when the next half is odd. All sections in this probe use
MATH-side clearing. Production has a mixture of single and paired
operations, so a transition would require a drain or kernel-wide MATH
clearing before enabling this optimization.

A CPU mock of the paired loop covered both initial halves, all sixteen
workers and five lengths from 1 to 512 rounds (160 schedules), with
distinct metadata at each refresh. The descriptor checks exercised the
two device lengths and rejected four single-bit payload mutations.
These checks do not establish the hardware clearing behavior. Run

```sh
python -m models.autoports.nemochonk.tt.dsa.prefill.resident.run --retained-pairs
```

The probe compares every final packet and a sampled word per earlier
page on four ranks, with an independent host score and mask check.
Estimated 0.2 h study plus 0.5–0.8 h implementation through production
integration. Actual through this isolated CPU-tested probe was 0.11 h
(23:55–00:02 UTC).

1797638775 was exact on four ranks. The measured cost fell from
695.53 to 650.17 cycles per page. The resulting 0.27 µs/query upper
bound is smaller than the opportunity below, so this remains an
isolated probe.

## Consuming masked scores in pairs

1797637109 put the slowest worker on the last shard in every captured
layer. Its stream included 2.74 µs/query of score consumption and
0.90 µs/query waiting for scores. The FP32 workload model from
1797603235, sampling eight queries per 32 across eight layers, predicted
no candidates on 94% of the four-row groups on shards 0–4 after key
8192 and 66–78% on shard 5. It does not simulate exact SFPU rounding.
A reduction of 110–210 cycles/page would free 0.66–1.26 µs/query on
a 4160-page stream, of which the score unit may hide a substantial part.

`--mask-pairs` requires the six-shard relay with masked scores,
paired TRISC, and zero-lag checkpoints. Each mover waits for two
adjacent complete score tiles and checks the eight mask halfwords for
its four rows. It still appends keys in page and bit order using the
exact scalar threshold. At most 32 records can arrive on one page.
If occupancy exceeds 4032, the original consumer performs that page
and any necessary compaction. This preserves both the compaction and
cutoff boundaries. No pair includes the final or causally masked page.
The pilot uses an even number of pages. A pair starts at an even
offset in the four-slot score queue, so its second page cannot wrap.

BRISC handles complete pairs from the start. NCRISC keeps the original
two-page lookahead and only pairs reads inside the shared interval.
It never skips a six-page request, a release, or the transition to a
private page. Both consumers enter every 2048-key checkpoint in the
original order. No table, cache or L1 allocation changes.

CPU comparison against the original selector covered 155470 pairs,
including 27064 calls close to compaction. Sizes and thresholds agreed
after every pair, and 1698 checks compared the entire candidate and
scratch allocation. This used both address and undefined behavior
sanitizers. The scheduler model completed 182918144 score pages with
84690765 BRISC and 72060542 NCRISC pairs, including 166212 checkpoint
checks. The descriptor mock checked 256 rank programs with both
BF16 and compact caches, with and without handoff. Only the two
data mover defines changed. Test on the board using the previous
relay prefetch command with `--mask-pairs` replacing `--relay-prefetch`.
Require the original output, ID, cache and event validations.

Estimated 0.30–0.45 h for the paired selector. Actual CPU work
including diagnosis, wiring and checks was 0.14 h (00:02–00:10 UTC).

## Pilot over the relay

The six-shard pilot was private even on full million-token windows.
At P811008 the direct interval, including the pilot and initial scan,
took 1.439 µs/query in 1797637109. Sharing 7680 of 8192 pilot keys
reduces index-cache DRAM reads by 90 × 7680 × 256 bytes per rank.
At 512 GB/s that saves 0.675 µs/query of traffic. A 0.3–0.55 µs/query
exposed saving would be useful even if the remaining histogram and
synchronization work limits further gains.

`--relay-pilot` requires the binned pilot and a peer-signaled relay.
Each source prepends 240 pages to the ordinary stream on complete
512-row windows starting at 262144 or more. Each pilot begins at the
latest origin among 64 query groups. Across the window the origin
moves at most 512 positions. Every group therefore sees exactly its
original 8192 keys, in order, with private reads at the edges. The
shared interval ends before the current window. Shorter and partial
windows use the existing pilot.

Readers register before the shared pilot and use the existing
IK_RM queue for pretilized pages, leaving the entire page table live.
After a read barrier, the next block can release its predecessor.
The final pilot block is released after the histogram exchange.
All readers can complete that exchange without the main stream.
Fifteen whole relay blocks and forty six-page groups fit the pilot
exactly. The main scan reuses the original staging and credit sequence
at that offset and bootstraps its own first DMA after saving the
suffix mapping. No new buffers or synchronization objects are needed.

The host geometry test checked 302186880 combinations of absolute
start, group and shard through start 1049088. The C++ loader and
reader mocks passed 3066 randomized schedules with 32-, 64- and
128-token blocks, including empty and partial launches. They delivered
55360320 pages, of which 2327040 were shared pilot pages, and restored
31728 tables. Across 256 rank programs the only descriptor change was
the new define. Use the relay prefetch command above with
`--relay-pilot` replacing `--relay-prefetch`. Keep the control validation
and optionally combine with `--mask-pairs` in a separate run.

Estimated 0.18–0.32 h. Actual CPU work was 0.08 h (00:10–00:15 UTC).

### Retaining metadata across masked score pairs

Replay 1797639473 matched all eight layers. The paired-mask scan
reduced host time from 14.151 to 13.777 µs/query at P811008. Its
consume time fell from 2.744 to 1.897 and the exposed wait for scores
grew from 0.895 to 1.743. The relay-pilot trial 1797640049 measured
14.231 against the 14.151 control, so keep it separate.

The resident probe 1797638775 measured 695.53 vs 650.17 cycles/page
with retained metadata. Saving 45.36 cycles on 4160 pages per window
would recover 0.273 µs/query at 1.35 GHz before overlap. The paired
mask trial now accepts `--retained-pairs`. Use the command from
1797639473 plus that flag and require all existing replay checks.

The shared interval starts after the pilot. Complete pairs start on
even pages and form a contiguous run. Before it, MATH drains all
outstanding PACK work via the Blackhole destination reconfiguration
barrier. On entry and each threshold change the kernel replaces
metadata on both halves. Only score faces need clearing between
pairs. To restore normal PACK clearing, MATH drains the last pack
and clears both halves before the next operation. Neither barrier
changes the active half. Partial windows, unmasked scores and single
pages keep their existing operations.

CPU descriptors matched in 256 comparisons apart from the compute
define. Host C++ mocks under UBSan simulated 16282 schedules per
pilot setting, including partial windows, isolated pairs and odd
boundaries. Each run covered 10440580 retained pages, 3382 entries
and 3382 exits. Hardware ordering still needs device validation.
Estimate 0.17–0.30 h. Actual CPU work 0.14 h (00:25–00:33 UTC).

### Six spare workers during long attention

The 4096-row adjacent projection trial 1797640141 measured 15.473
and 17.371 µs/query at 811008 and 1044480. It saved 0.320 and
0.385 over 1797638037. The paired masks alone in 1797640403 saved
almost zero and 0.145 at those prefixes.

An independent projection pair can run on the six workers left
after 96 attention workers, six relays and two fabric senders.
W1 consumes distinct ordinary and index-normalized inputs and W2
consumes an independent mixed buffer. This simulates W1 for the next
window and W2 for the previous one. The original 24 stripes run in
four six-bank waves. Ordered K, decode weight placement and BF16
formats are preserved. Each worker needs 737280 B for the four CBs.
The floor at 10.224 M MAC/query on six workers at 691.2 GMAC/s is
2.465 µs/query. At 40% utilization, 6.16 µs could fit inside most
long windows. Four reads of each projection's activation per worker
and eight reads of the weights add about 270 MB per chip per window.
Contention with real attention is the open question.

Run 1797638037 with `--rows 512 --piece 512 --six-core` and prefixes
32768, 262144, 811008 and 1044480. All prior residual, update,
normalization and cache checks remain. The test compares independent
W1/W2 against the ordinary projections on each rank, poisoning both
outputs before every correctness replay. Measure the extra cost of
concurrent W1/W2 as concurrent minus standalone attention. The
candidate and overlay timings include the original projections in
both cases. This is a contention test, with no production change.

A full T4096 integration would retain ordinary W1 at entry and W2
at exit. With one extra set of projected and mixed tensors (3.25 MiB)
and a separate residual entry and exit, the estimated gain over
serial is bounded near 1.3 µs/query. Proceed only if measured
interference leaves at least 0.4 µs beyond adjacent projections.

The CPU descriptor test compared 512 programs and verified placement
disjoint from existing CBs, kernels and semaphores. Randomized C++
mocks under UBSan simulated 384 worker schedules. They checked all
983040 weight packets, 1572864 activation row reads and 1572864
output stripe writes, including the nonzero W2 weight ring offset
at the next wave. Arithmetic and device timing remain for the board.
Estimate 0.4–0.7 h. Actual CPU work 0.09 h (00:33–00:38 UTC).

### Retained score pairs stalled on captured input

The first L12 BF16 replay of P811008 with paired masks and retained
metadata (1797640995) stalled before validating the heads. Keep
retention disabled. No check was bypassed. The isolated 45.36 cycle
saving bounds this case at about 0.27 µs/query. Over 2048 windows of a cold million-token request,
the longest shared interval averages 2509 pages, counting zero
below the 262144 mask threshold. At 1.35 GHz that bounds the saving
at 0.165 µs/query if the isolated cost change applies. With 15%
overlap this would expose 0.14 µs/query, about 1.2 s across eight
layers. The overlap allowance is an estimate. The probe did not demonstrate an integrated saving.

A CPU reconstruction matched all 384 queue records in the watchdog
dump. The transposed worker placement skips logical column 6. For
group g and shard s the scan ends at 811008 + 32g + 8(rank + 1).
Expected score pages are 256 for the pilot plus the difference between
successive shard boundaries rounded up to pages. Every worker pushed
and consumed that count on both CB7 and CB34. The combined raw and
shared inputs, CB5 and CB43, published exactly four tiles per page.
Both CB41 and CB42 published four threshold tiles on every worker.
First complete pairs start at pages 322–336. The three in-stream
threshold changes occur at 528, 1296 and 2832. The last exclusive
boundary is 4466–4480. Every worker thus requires exactly four
metadata installations, each writing both destination halves.
The counts exclude a missing threshold publication or a missing
shared key page.

On the 128 workers without subsequent QK/PV (shards 4 and 5), MATH
and PACK had returned to firmware. UNPACK remained in the score
path, with one threshold left on each queue. Relative to all scores
published, 120 of these workers still had one input page pending, four
had two and four had four. On the 256 active workers both threshold
queues drained. The snapshot showed 224 MATH threads at the softmax
exponential, with their PACK threads at the ordinary destination
clear. Groups 7 and 9 accounted for the other 32, waiting for selected
IDs. Eight of their BRISCs were in the high-digit histogram in
`selection.hpp`. Those program counters alone cannot establish an
invalid winner ID or which instruction caused the stall.

Suspect mismatched UNPACK and MATH progress across the retained epoch.
The resident probe used stationary, prefilled IQ/IK queues and did
not test returning to ordinary DST clear or tilize/exp. A follow-up
would first reproduce the streamed inputs with a final ordinary
matrix operation, verify every result and inspect operand counts.
Test replacing the raw transition drains with two non-writing half
rotations on entry and two MATH-cleared rotations on exit. Separate
that from restoring matmul initialization per pair. Neither fix is
verified. Favor the six-worker test first. Diagnostic CPU time
0.09 h (00:44–00:49 UTC).

### Starting six projection workers at relay registration

The first projection check 1797641936 stopped on a host assertion.
DRAM accessors encode aligned page size, so the correction groups
the three 3072-element BF16 tensors and handles 2304 and 1024
separately, retaining DRAM and layout checks. Host fix 0.012 h.

1797642851 matched both projections on all ranks and all existing
cache, residual, normalization and update checks. Values below are
µs per query for a 512-row BF16 launch. Gross is the sum of the
ordinary W1 and W2 durations minus the measured slowdown when the
spare workers execute an independent pair concurrently.

| Prefix | W1+W2 | Attention | Six cores | Together | Gross |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32768 | 1.853 | 5.103 | 3.420 | 5.388 | 1.568 |
| 262144 | 1.868 | 9.430 | 3.414 | 10.301 | 0.997 |
| 811008 | 1.857 | 14.349 | 3.426 | 15.402 | 0.804 |
| 1044480 | 1.854 | 16.278 | 3.420 | 17.243 | 0.889 |

The immediate schedule fell below 1.6 µs/query at long prefixes.
The full pilot adds 8192 private keys per scanner at 262144 and up.
With `--six-core --gate-six`, each relay signals one spare worker
after all 16 consumers register for that shard. The signal is a
single increment at the existing REGISTER address on the disjoint
projection core. Both DM processors wait for it before reading any
activations or weights. Standalone timing omits this dependency.
Partial, empty and short scans signal immediately. No attention
processor waits for any projection worker.

Use the 1797642851 command plus `--gate-six`. Allow about 0.25
µs/query interference at long prefixes to justify trying adjacent
windows. The CPU checks verified 512 placements, one million
registration paths and 384 randomized CB schedules. This trial adds
no production work or buffers. CPU estimate 0.08–0.15 h, actual
0.04 h (01:15–01:17 UTC).

### Staggering W1 and W2 over the final relay blocks

In 1797644008 the registration gate passed the exact comparisons.
Gross savings on prefixes 32768, 262144, 811008 and 1044480 were
1.599, 1.355, 0.969 and 0.835 µs/query. At the two longest points,
adding both projections during the main scan cost 0.885 and 1.025
µs/query. Deferring both until the last scan would leave too little
time. The pair took 3.42 µs/query on six workers. Across the eight
layers of 1797639473 at 811008, from the last scan to the last index
arrival was 1.55–2.58 µs/query (mean 1.94). KV and return added
1.12 and 0.26 on average.

The isolated probe `--six-core --gate-six --tail-six 40` keeps W1
on the spare workers and runs W2 on the six retired relays. W1 starts
40 relay blocks before the end. Each block contains up to 16 pages
of 32 keys. The 48 measured layer/shard means give this trigger
0.83 µs/query lead on average. Streams of at most 40 blocks release
immediately. W2 starts after the last payload and notification
barriers, final block credits and all table restore acknowledgements.
For an empty stream both releases are immediate. BRISC advances the
local metadata word from 1 to 2 to release NCRISC. NCRISC accepts
either value at entry. The two projection inputs stay blocked until
release. Four fresh FIFO counters reuse the loader allocations for
SUMS, SOURCE_RM, SOURCE_TILES and IDS with no increase in CB storage.
No attention worker depends on either projection.

The pair adds 526848 DRAM bytes/query/chip, a 1.029 µs/query
floor at 512 GB/s. Apportioning the measured duration by tile count
gives 2.37 for W1 and 1.05 for W2. Subtracting the lead leaves
about 1.54 for W1, close to the smallest final selection interval.
If scan interference scales with the time that W1 is active during
scan, and interference during selection is negligible, residual
cost is 0.215/0.249 and gross savings are 1.639/1.611. With seven
overlapped pairs per eight windows, entry/exit allowances of
2 × 0.985 + 5 × 0.65 and adjacent savings of 0.373/0.322, the
projected incremental gains over the adjacent schedule are
1.68/1.78 ms per 4096 rows per layer. This is a narrow margin.
Concurrent DRAM traffic, loader skew, the single 32-tile W2 input
FIFO and early KV reads may consume it.

Replay 1797644008 with `--mask-pairs` before the check name and
`--tail-six 40` next to `--gate-six`. Require identical projections,
residuals, normalized input, updates and cache bytes. Compare the
sum of input and output projection times minus the concurrent
slowdown against 1.6 µs/query before trying neighboring windows.
The standalone probe remains the original sequential projection pair.

CPU validation included 512 layouts for each of the original,
registration and split schedules, a million gate paths, 384
randomized projection schedules and 384 schedules of the loader
kernels with mocked network and math calls. These covered no keys,
partial groups, both sides of the 40-block boundary and 16384 pairs.
Device correctness and speed remain unverified. Estimated 0.30 h,
actual 0.17 h (01:34–01:45 UTC).

### Sharing the terminal rescore across five processors

At 811008 in 1797639473, the last scan to last index interval
averaged 1.941 µs/query over eight layers. On rank zero the slower
of the two peak cutoff checks averaged 0.695. A host FP32 scoring
proxy over the 4096 captured queries and the pilot and final
checkpoint keys estimated 2.6–3.0k merged candidates per row on
average by layer. This proxy estimates work. It does not duplicate
device rounding or every intervening compaction.

The largest rank-zero near list averaged 33.75 keys. Dealing both
lists on each owner to five processors brings the mean peak down
to 11.375. Fitting the measured maxima to the proxy gives 0.219
µs/query fixed plus 0.0141 per rescored key. The resulting 0.315
µs/query potential excludes synchronization, code size, processor
speed differences and the possibility of another worker finishing
last. The second option aims to eliminate another 0.10–0.18 by
avoiding the 2048-entry minimum, full-list near scan, winner
compaction and final ranking digits. A net 0.35 depends on both.

* `--team-refine` activates for full eight-row owner groups
  starting at 262144 or later. The two movers prefetch at most 96
  BF16 rows of 256 bytes each into the unused last 32 KiB of their
  ranking buffers. BRISC clears the three synchronization words
  before MERGE_READY. After both descriptors are ready it releases
  NCRISC and sends one task to each compute thread. The five
  processors use the same integer arithmetic, disjoint exception
  scratch and disjoint score writes. BRISC waits for all four peers
  before releasing the two unchanged repair passes. Even the
  exact-tie exit contributes an empty descriptor. Partial groups
  and short scans have no mailbox dependency.
* `--rank-window` finds the 2048th score through high-11 and
  following 8-bit histograms. Retaining one 8192-key-unit digit
  on either side covers the full refinement interval. A small
  exact sort within the crossing digit locates the threshold.
  The near list stays in original merge order. Strong winners can
  change order because chronological sorting follows repair.
  Oversized buckets or near lists revert to the original selector
  before any score changes. Repair can still request a complete
  rerank. Shortlisting now precedes the refinement timer, so
  compare the full mesh index time as well as that counter.

Host checks covered 1152 descriptors, 4333824 dispatch predicates,
9409 near-list size pairs and 7168 simulated paired-row schedules
with mocked mailboxes and reads. The original integer rescore,
stable repair and chronological sort matched every score and ID.
These checks used the eight captures' BF16 operands with proxy
provisional scores and synthetic cases including large ties and
scalar fallbacks. No additional CB or semaphore storage is needed.
The device replay remains necessary. Estimated 0.35 agent h,
actual 0.20 h (01:52–02:04 UTC).

Repeat 1797639473 with the two options below. Omit either to
isolate its contribution. The single-sender control always clears
both options and retains the exact per-rank ID and head comparison.

```sh
M=$PWD/models/autoports/nemochonk
python "$M/job.py" --stall 185 tt.dsa.prefill.check "$M/reference/_local/gold_32768" \
  --fabric --own-queries --tokens 512 --queries 8 --shards 6 --trim-merge --compact \
  --canonical --refine --scan-profile --split-index --expand-replay --share-cutoff \
  --fine-cutoff --prefetch-index --split-merge --ordered-bits --split-kv --lookahead \
  --fast-refine --four-head-refine --local-refine --check-transport --screen-rows \
  --multicast-after 32768 --align-cutoff --global-cutoff --replay "$M/.work/1797603235-a1a634d6b3" \
  --repeats 1 --overlap-loader --adaptive-compact --screen-bands --scan-epochs \
  --sample-blocks 4 --fast-cutoff --paired-counts 1 --blend-and-screen --block-qk \
  --dual-sender --pilot-carry --pilot-tail 81920 --early-stream --pilot-bins \
  --striped-tail --shared-tiles --key-masks --aligned-loaders --local-pilot \
  --ring-pairs 3 --flow-ring --pair-stream --window-stream --relay-ring \
  --peer-signals --handoff-tail --mask-pairs --team-refine --rank-window
```

### Sparse initial page-table reads

In 1797639473 the eight P811008 layers averaged 13.777 µs/query
on the host versus 9.788 through the index, 1.123 for KV and 0.255
for return. The remaining 2.611 includes host and startup overhead.
It is an upper bound on startup, not a measured saving.

On full shared windows, `--sparse-table` loads only mappings for
the 512 new rows, private pilot, leading direct keys and trailing
partial scan. Each worker sorts and coalesces these four intervals
after rounding to 64-byte DRAM lines. Destination offsets, barriers,
the loader's full mapping and the post-scan restore are unchanged.
Partial windows, empty streams and any unsupported planner input
use the original read. Compacted early KV staging only runs through
32768, before this optimization can activate.

At block size 32 the scanner traffic per rank at 811008 falls from
9738240 to 145472 bytes (149824 with relay skew). At 1044480 the
corresponding values are 12539904 and 145472. All scanners access
the same bank. Removing 9.59 MB at 64 GB/s is 0.29 µs/query or at a
single 43.2 GB/s NoC port 0.43 µs/query. Measured costs may differ
with multiple ports, backpressure and overlap. Relay scan-epoch
records now time the initial table read and the following cache setup
through the cache barrier in the last two reserved loader words,
after the loader stats have been copied. Both arms report those times.

Repeat 1797639473 with `--sparse-table` and then without it.
`--check-transport` clears the option on the control and keeps the
original output and ID checks. For a traced test add `--sparse-table`
to trial 1797640911 before the check name. Compare late prefixes,
partial windows and the inactive suffix.

The standalone host check below covers 23083024 worker plans.
An additional host simulation used the source read, suffix and
restore paths with poisoned memory. It checked 522400784 physical
slots using contiguous, XOR and shuffled tables under sanitizers.
1024 mocked rank descriptors kept their CB and semaphore layouts.
Estimated CPU time 0.12 h, actual 0.11 h including the first analysis.

```sh
for flag in BASE RELAY_SKEW; do
    g++ -std=c++17 -O2 -Wall -Werror -D"$flag" verify_sparse_table.cpp -o ../../../.work/next-scan/verify_sparse_table
    ../../../.work/next-scan/verify_sparse_table
done
```

## Running the paired score blend on the pack processor

The paired control in 1797638775 took 695.53 cycles/page in isolation.
At P811008 the 4160 shared pages include 1.54 µs/query of HiFi4
products (256 cycles/page). The existing blend compiled to about
272 SFPU instructions per page after replay expansion. Overlapping
the two components could save up to roughly 1.54 µs/query before
other waits. The event model based on eight host captures estimates
0.53–0.60 µs/query at 540–480 cycles/page with the current readers,
and 0.95–1.15 if deeper score buffering and faster peer issuance also
work. Only the arithmetic overlap is being tested here.

```sh
python -B models/autoports/nemochonk/job.py --timeout 300 --stall 120 tt.dsa.prefill.resident.run --pack-blend
```

This isolated test compares the paired control against PACK blending
and a separate test switching between MATH and PACK. All cases retain
normal FP32 destination clears, the same two-page packet layout,
HiFi4 reduction order, and paired weight and threshold copies.
The pack processor waits for MATH_PACK on all instruction classes
before addressing its half. It runs the existing score and mask body
and stalls pack until the SFPU is done. Two empty exchanges at each
ownership transition retire the previous packet without relying on
a RISC polling loop. With two credits, by the time the second empty
acquisition succeeds the first empty packet is the oldest possible
one. Both releases clear normally. Retained pairs are excluded.

The isolated harness checks the entire final packet and sampled words
from every earlier page at 24 and 264 rounds on all four ranks. It
retains its independent CPU check, including signed cutoff extremes.
Require all comparisons and a sustained PACK-only result at or below
540 cycles/page before integrating. Timing of the switching test
includes two ownership fences per round.

CPU checks under the in-tree Blackhole compiler with synthetic
descriptor headers built UNPACK, MATH and PACK at both lengths
using the compute default -O3. Disassembly matched all 441 SFPU
and replay instruction words between the control MATH and both
PACK cases. The mixed test also matched this sequence on MATH.
The standalone kernel_main symbols for MATH/PACK measured
2840/1144, 1028/2992 and 3028/3364 bytes respectively. These are
object sizes before device linking. A diagnostic -Os non-LTO build
failed in the control LLK datacopy immediate operands. The device
compute JIT uses -O3. The host descriptor and numerical mocks covered
14 configurations and rejected 70 one-bit corruptions plus five
invalid flag combinations. A C++ ownership model with UBSan checked
320 schedules starting in either half and 411648 packets. Hardware
timing and synchronization still require the committed device replay.

Estimated 0.22–0.35 agent h, actual 0.14 h through the host checks,
excluding the earlier 0.36 h design study and the device test.

### Rolling projections on six spares and six retired relays

The one-window tail probe 1797648181 used 16 remaining relay blocks.
All tested parts were exact. At prefixes 262144, 811008 and 1044480,
the measured W1 + W2 time minus the increase from adding projections
to standalone attention was 1.658, 1.705 and 1.677 µs/query.
For eight windows, assume seven overlapped pairs and boundary costs
of 2 × 0.985 + 5 × 0.65 µs/query across the eight. Subtract the
adjacent savings measured between 1797640403 and 1797640911. This
predicts 2.10, 1.91 and 2.02 ms saved per 4096-row DSA layer.
A second estimate uses the absolute concurrent time plus one eighth
of the measured gross saving and the same boundary allowance.
Compared with 1797640911 this gives −0.54, 1.27 and 1.11 ms.
Standalone part timings do not add up to the trace timing, especially
at the first point. Use the same-run comparison to decide.

The opt-in window check keeps the original first input projection
and last output projection. Attention window i runs W1(i+1) on six
spare workers and W2(i−1) after the final reader acknowledgements on
the six relay workers. The first relay retains the W1 signal but has
no W2 destination or second metadata phase. Each final spare waits
for its one signal without issuing any reads. Even an empty stream
releases the spare and, when applicable, starts W2.

Before each scan, the input for the next W1 can be normalized while
the TP exit for W2(i−2) reads the single partial buffer. The 32 entry
workers publish eight panels to 32 index normalization workers on
semaphores 0 and 6. The 32 exit workers and two fabric senders use
disjoint cores and semaphore 5. Ordered programs keep all logical
positions, attention, cache mutations and TP exits in order. A final
exit drains the penultimate W2 before reusing its partial buffer.
Alternating projected and mixed buffers add 3.25 MiB of DRAM per chip.
Only the wide X, residual, output and update carry physical offsets.
The normalized index input and W2 partial always start at row zero.

CPU checks covered 288 schedules and 10,080 interior rank descriptors.
These used 1024, 2048 and 4096 rows, ordinary and shared long scratch,
page-table widths 32768 and 32800, pull groups 1/4/8 and every subset
of skew, team refinement with rank windows, and sparse table reads.
The mocked launches verified slot provenance, row offsets, all gate
addresses, disjoint roles and CB slots, with estimated high waters
739328 B for attention and 493568 B for the combined boundary.
Twenty existing rank descriptors were unchanged. C++ mocks under
UBSan exercised 1536 relay schedules covering empty, partial, full
and threshold cases with and without skew. The mocks check counts,
addresses and sequencing. They cannot validate numerical results,
fabric progress or hardware timing.

Repeat 1797640911 with `--roll-six 16` **after** the window check name
and start with `--prefix 32768 262144 811008 1044480`. Compare
`rolling` against `candidate` in one process. Both alternating buffers,
partial, normalization and wide outputs are poisoned before each
correctness replay. Check byte identity of live outputs on all ranks
and both complete caches. Separately try `--sparse-table --team-refine
--rank-window` before the check name. Keep `--relay-skew` independent.
It regressed 1797648237 against 1797640911 at 811008 and 1044480.
No production schedule changes. Estimated CPU effort 0.65–1.0 agent h,
actual 0.27 agent h including validation and packaging.

### Four processors consume short direct scores

At T384 and prefix 32384, job 1797637019 measured 397 µs for the
direct scan, 172 for selection, 362 for gathering the 2048 K/V rows
and 73 for the return on a median worker. In 1797612290 each data
mover consumed 16384 scores in 316–321 µs, or about 26 cycles/key.
The HiFi4 lower bound for 256 pages of four products is 48.55 µs.
Splitting the two row pairs across four processors can at most halve
the mover cost if nothing else changes. Allowing for tilization,
pack stalls, histogram latency and coordination, target 50–130 µs
per late 384-row window. A linear ramp across a cold 32768-row
prompt would save about 16–42 ms across eight DSA layers.

The opt-in `--four-consume` uses complete direct groups only.
BRISC and NCRISC take rows zero and one. UNPACK and PACK process
rows two and three one page behind. The existing data movers clear
both pairs of histograms. NCRISC clears before publishing IK and
BRISC clears before distributing a descriptor at the first visible
score. PACK processes the previous page after the next IK tilization.
An independent alias of the same four-slot LOGITS ring retains the
previous page for UNPACK. Each processor writes just one row of keys
and histogram, with an explicit correction for two updates to the
same bin. Every page preceding the last is fully valid for the two
later rows. After both acknowledgements BRISC runs those rows through
the existing tail path. Only then may the inter-shard exchange and
four-way scatter reuse the mailboxes. Dense groups, partial query
groups, suffix compaction and other window sizes keep their original
schedules.

The five-actor CPU mock exercised 2048 shard schedules, 4,412,125
randomized switches, 35,515,768 scores and 67,108,864 output slots.
Every ordered key, unfilled slot, histogram and FIFO counter matched
under UBSan. Inputs included both zero signs, repeated bins, maximum
finite words and arbitrary bit patterns. Branches agreed for every
length through 1049856. Across 512 rank descriptors the only changes
were the guarded compile flag and the extra credit alias. Peak CB
storage remained 757760 bytes at table width 4224. The five Blackhole
objects compiled locally using synthetic descriptor headers, with a
byte-identical MATH object. Device visibility, JIT integration and
throughput require separate checks.

Run the 1797637019 scan with `--four-consume --check-transport
--scan-profile` on the four-scatter configuration without a KV slot
override. Require matching heads, ordered IDs and caches. Compare
1797648161 with `--four-consume` before the check module and
`--paired-consume` after it to time both in one process. Estimated
combined short-path effort 0.7–1.2 agent h. This index trial took
0.24 agent h including CPU validation. No defaults changed.

### Borrow twelve spare workers for historical K/V

At prefix 32384 in 1797637019 the median 384-row gather took
362 µs, versus about 237 µs with local rows. As a locality proxy,
take 48 index queries per layer in each of 1797589892 and 1797603235
and rescore against the first or last 16, 20, 24, 28 and 32 Ki keys
before the captured window. Over eight layers the mean 2048-way
selection missed 37.46% of the existing stripes and 9.84% with
5120 extra leading and 2560 extra trailing rows. A 6144/1536 split
was similar at 9.70%. These are host hit estimates for sliced histories.

The 27.62 point delta removes about 55.6 MB of gather traffic per
chip, equivalent to 109 µs at 512 GB/s. Staging adds up to 7.86 MB
or 15.4 µs on that same model. At 43.2 GB/s per link the extra
12 workers need at least 54 µs to serve the saved volume if both
networks share it perfectly. Concentration on the last worker row
and competition with the scan may matter more. Target 25–65 µs
over each of about 50 eligible windows per layer, or 10–26 ms
across the eight DSA layers of a cold 32768-token prompt.

Opt in with `--spare-kv` on the BF16 local K/V layout with local
index pages, 384 rows and two senders. The extra rows are entirely
historical because the normal stripe covers the last 8192 tokens.
After cache setup workers 0–11 each release a distinct helper.
Each helper reads its stripe with at most 32 requests in flight,
writes one 32-byte address packet per worker into its private
slot in INFO and publishes after the write barrier. Both movers
wait for all twelve arrivals before reading packets. Even a helper
with an empty stripe publishes in this phase. For zero live rows
or end positions outside 12289–32768, both sides skip the protocol.
Missing rows use the existing page table and gather order. The
first two CBs cover all helper and receiver cores, giving the
packets a common address. The private source bases are explicit.

The CPU mock ran the helper with dynamic and static metadata, empty
and partial windows, randomized pages and unequal bases. All
209725440 gap positions mapped as intended. Across both modes
11352883 helper reads and 51613624 gather addresses matched under
UBSan. Removing the extra grid, kernel, compile option and readiness
counter recovered all 512 reference descriptors. Maximum CB storage
at width 4224 remains 757760 bytes. Synthetic-argument Blackhole
objects compiled with and without four-way score consumption.
Network ordering, exactness and timings still require device tests.

Run the 1797637019 layout with `--spare-kv --check-transport --profile`
at prefixes 11904, 11905, 16384, 19584, 19585, 24576, 32384 and 32385.
Then run 1797648161 with `--spare-kv` before the module name and
`--paired-spares` after it. Require bitwise agreement of IDs, outputs
and caches. This K/V trial took 0.15 agent h within the combined
0.7–1.2 agent h short-path estimate.

### Overlap KV address translation and skip unused exponential rows

At P8192 the T384 measurements in 1797637019 gave a 238.2 µs
median gather, including K and V credit waits of 27.1 and 83.1 µs,
52.3 µs of issue and 34.1 µs of barriers. The remaining 41.6 µs
bounds the upfront address calculation and loop overhead. The
`--pipe-kv` option computes 16 addresses per mover for the first
K packet group and each further group while the current one is
in flight. The address arrays are complete before the V pass.
DMA barriers, credits, slot counts, order and padding are unchanged.
The issue counter includes translation of the following group.

With `--row-exp`, complete dense groups retain four SFPU faces and
sparse work uses the two containing the 16 active heads. The padded
rows are excluded from the output and neither row reductions nor
PV combine different queries. This keeps the existing precision,
exp routine, softmax reductions and K traversal. The standalone
Blackhole object contains eight 24-instruction SFPU iterations
plus eight coefficient loads per face after replay expansion.
At 2048 keys, omitting 128 faces removes 25600 SFPU instructions,
about 19 µs of single-issue work at 1.35 GHz. Joint target 20–45 µs
per sparse 384-row window, or approximately 13–29 ms per cold 32K
prompt over eight DSA layers.

The CPU mock ran both movers at all lengths through 2048 and
4096 random longer lengths, both with and without spare stripes.
For each layout, all 26290176 queue, DMA, zero-fill and barrier
events matched under UBSan. A mask test of the Blackhole LLK vector
iterator covered every used row. Removing just the flags recovered
1024 original rank descriptors. In local synthetic-argument builds
the three control TRISC objects remained byte-identical. With
row exp enabled, only MATH changed among those objects.

Run the short 1797637019 layout with `--pipe-kv --row-exp --profile
--check-transport` and compare the standard T4096 window prefill
with the same two flags before the module and `--paired-gather`
after it. Require exact IDs, caches and updates before measuring
each flag separately. This trial took 0.08 agent h within the
0.7–1.2 agent h estimate. Both options default off.

### Detect a zero cutoff during the four-way scatter

With every score zero on layer 39, 1797614601 measured 4550 µs
at prefix 32384 for ID selection and exchange. The existing
`--repeat-exit` brought this to 577 µs. That run predates the current
four-way scatter. The same two paths at prefix 3712 were 589 and
109 µs. The transfer floor is unchanged. At 32768 keys, the two
local movers receive up to 160 KiB of scores and counts, requiring
at least 1.90 µs at two times 43.2 GB/s with balanced reads. The
opportunity here is serial radix work after those transfers.

In the native BF16 capture 1797631551, host scoring found five
rows with zero at the cutoff on layer 39. The largest tie had
1913 members at relative query 221. The other seven layers had
none. In a proxy using 384 index queries per layer and the first
and last slices of 1797589892 and 1797603235, a zero cutoff
affected 4 of 32 layer windows at 4096 keys, 2 at 16384 and 1
at 32768. The largest such row in each affected window can hold
up every worker through the fabric return. Across all 32 windows,
the mean of these maxima was 440, 978 and 982 keys respectively.
Using the nearest of seven sampled lengths for each T384 window
and the previous all-zero slope gives roughly 74 ms of possible
savings vs full radix over an eight-layer cold 32K prompt. The
corresponding estimate from removing even the entire remaining
repeat-exit slope is 10 ms. Treat both as optimistic estimates
because live short-prefix scores can differ from these proxies and
some work overlaps. Compare the three options on the same inputs.

Opt in with `--zero-scatter` on the four-way selector. A crossing
digit of 1024 with more candidates than needed means the ordered
keys can include zeros and small positive values. Each quarter
writes its ordinary winners, then uses the exclusive tie prefixes
to write tentative indices in the suffix. All writes are disjoint.
Every member contributes to a bitwise OR, even after the quota
has been reached. Only zero low bits on all four processors prove
that the ordered keys in the entire crossing bin are identical.
If any low bit is set, BRISC reconstructs the complete candidate
list in position order and resumes the unchanged full radix passes
with the winner prefix intact. Exact-fill bins keep their original
interleaving. The branch uses the existing synchronization and no
new CBs or counters.

The CPU mock exercised 71618707 scores across 4096 rows in randomized
quarter order. All 8388608 output indices matched the original serial
selector, including 1625 zero exits and 1617 fallbacks. It also passed
with repeat-exit enabled. Cases included both zero signs, arbitrary
words, differing final bits at the last index, subnormals, negative
ties and exact fills. All 1024 rank descriptors retained their layouts.
Local synthetic-argument Blackhole objects compiled for both movers
and all three TRISCs including the four-consumer combination. MATH
remained byte-identical in the isolated option.

Run the four-scatter check at layer 39 with `--compare-zero-scatter
--profile --check-transport` and prefixes 3712, 7808, 16000 and
32384, both normally and with `--ties`. For the 1797631551 native
capture use the same flags, omit tokens and prefixes and pass
`--replay-tail-384 --replay` with the capture path. The first 128
projected rows become additional history after all 512 source rows
have passed native verification. The 384-row interval still has
the original absolute endpoints and must match the recorded mixed
output exactly. The host tested all eight captured layers with full
and sliced input preparation and rejected corruption in trimmed rows.
Use `--paired-zero` in check_windows for the integrated timing
comparison against repeat-exit. This option took 0.15 agent h
including the new replay control within the original 0.7–1.2 agent h
combined short-path estimate. All defaults remain unchanged.

### Short score packets and fixed relay reads

Run P811008 expanded replay 1797639473 with independent flags
`--short-packet` and `--quick-pull`. Keep Q8/S6, tiled relay, peer
signals, pilot bins, handoff and paired masks. Repeat against the
paired adjacent window control at 32768/262144/811008/1044480. Both
are off by default. The control replay measured 7.847 µs/query in
scan, 1.442 in the initial region and 6.395 in streaming. Of that
stream, 1.776 went to DMA issue including credit and arrival waits.

A 32-key page needs just the front two FP32 faces. Scores occupy
the upper eight rows, bounds or masks occupy the next eight. CB7
and CB34 keep their 16 KiB allocation and hold eight 2 KiB pages.
The pack program is installed after each single-page tilization,
once on the first full pair in the contiguous tiled run, then
restored to full shape when leaving selection. A single leading
or trailing page is legal. The 256 pilot pages and all full pairs
start on even offsets, so pairs do not straddle the new capacity.
Blackhole pack Wstride addresses the full DST tile independently
of face count. Dot products, weight reductions, threshold refresh,
causal masking and tie resolution are unchanged.

The relay repeats every 80 pages. Reader rotation repeats every
six. Precompute 240 requests per worker as 2880 bytes in SUMS,
offsets [20480,23360), above the saved suffix and below the first
generation at 24576. Only the reader uses that interval between
the IQ input and QK/PV. The static path preserves all six source
and destination addresses and their order. Use the original loop
for tails and streams shorter than 960 pages. The ARRIVED watermark,
generations, reservations, DMA completion and credits are unchanged.
The synthetic Blackhole listing executes about 302 vs 172 RISC
instructions per full group with ready command buffers, excluding
setup. The actual saving depends on stalls. An earlier event model
estimated ~0.19 µs/query at 811008 from the deeper queue alone and
0.26 even assuming half-cost issue. That gives roughly 1.0–1.3 s
cold at 1M before any math improvement assuming proportional savings
over the mean 2509 shared pages. Neither estimate is board evidence.

CPU validation compared 864 rank descriptors and 108 rolling
schedules. Combined aliases and ring depth ran through 696 simulated
schedules (182918144 score tiles, 88939758 paired operations). A
randomized 19-actor DMA model checked all source and destination
addresses and request order, and delivered 36542944 pages across
3066 cases with 32/64/128-token page tables. Synthetic BH
compilation covered the live TRISCs and both RISC readers. Estimated
1.5–2.5 agent hours for this series, 0.25 h through these two trials
including the isolated two-face and merged-metadata resident tests.

### Burst pilot input and binned score pairing, optional

This builds on the short-packet patch. The study estimated 0.25–0.38 agent h. Implementation, synthetic builds, host tests and packaging took 0.16 agent h (04:13–04:23 UTC). No board results are claimed. The old relay-pilot trial 1797640049 still fed one page at a time through the two-page IK_RM queue. At P811008 the 96 private pilots read 96 × 8192 × 256 bytes per rank. Sharing 7680 keys per group of sixteen replaces 90 × 7680 × 256 DRAM bytes with on-chip transfers. The DRAM floor saving is 0.675 µs/query at 512 GB/s. The target exposed saving after accounting for compute, histogram work and scheduling is 0.30–0.55 µs/query, or 1.89–3.46 s over 786432 queries and eight layers. The candidate applies only on full windows from 262144. Active rows below 512 and earlier windows have no shared pilot.

The common interval starts at the latest of sixteen reader origins. Every one of its 240 pages is tiled in the same lane order as the existing stream. Queue 57 uses the reserved 128 KiB SORT allocation before any use of its contents. Both histogram arrays are in CUTOFF. The final LOGITS delivery to each DM follows the last common input pop. Only then may global_cutoff consume SORT. K_BLOCK, K_T and PROBS are later attention-phase aliases. Six tail loaders and spare projection workers occupy disjoint grids. No physical CB size, semaphore count, message size or data layout changes.

NCRISC fills two groups of eight pages per arrival. It releases the staging block only after the final read barrier. Launching on the second logical page ahead limits common outstanding data to at most nine pages and raw data to two. The groups start at whole half-ring offsets. Pairing consumes two separate input pages, so a wrap is legal. Pair output starts only on even LOGITS slots and never spans a raw boundary. The common interval size is divisible by 16 and 6. Loader credits and six-page requests therefore resume at their original logical boundaries. The gated loader sends exactly one release, even for empty programs.

Synthetic SFPI builds covered 20 objects for four settings. The paired binned score has identical 253 instructions apart from 32 weight addresses displaced by 64 DST rows for tile 2. Host proofs enumerated 550419 legal FIFO states and 302186880 pilot-origin schedules. Shuffled 19-actor simulations checked 55461600 page deliveries at block sizes 32, 64 and 128 for both ungated and tail-16 programs. These model through the loader release only. Independent descriptor mocks checked 1152 rank programs, 144 rolling schedules, 5040 rolling programs, 12 accepted CLI plans and 132 rejected ones. These checks cannot establish device progress or arithmetic. Compare all eight real captures with real-pair.sh first, then run window-2-pilot-burst.sh and baseline.sh from the repository root. For a loss, real-burst.sh isolates the loader. For a win, real-all.sh and window-4-pilot-burst.sh add short packets and quick pull. Keep every existing ID, score and cache check.

### Ordered append in the six-shard mask reader

The study estimated 1–2 agent h overall, 0.40 h for the first pass.
This option, its bounds and CPU tests took 0.35 h (04:56–05:17 UTC).
There are no device results for it yet. It is off by default.

On P811008, replay 1797639473 spent 6.395 µs/query streaming, including
1.897 consuming on the last worker. The skewed schedule in 1797652907
measured 5.990 and 1.356. In the FP32 capture proxy the busiest 2.8%
of four-row pages on shard five account for 48% of its mask survivors.
Queue credits alone leave these bursts visible. With five relay blocks
and paired output credits the event model at 695 cycles/page estimated
5.74 µs/query versus 5.44 with essentially unlimited relay space.
The upper bound from eliminating candidate service was 1.17 µs/query.
At 490 cycles/page with twice the output space and half-cost pulls
the corresponding bound was 1.27 µs/query.

Use `--hit-path` with `--mask-pairs`, relay peers, lookahead and
prefetch. The two data movers read each four-row packet as usual.
Two packed low halfwords give one row. Swapping their inner bytes
restores chronological order. Removing the lowest set bit and using
a 32-entry map computes each packed score address. For nonnegative
thresholds the signed bit comparison admits only positive candidates.
For a negative threshold the unsigned transform handles both zero signs
before comparing. Even a rejected candidate can write to the next dead
slot because a row enters with at most 4032 active entries and appends
at most 32. The cursor moves only for survivors. The next page uses
the new live length. At higher occupancy the original consumer still
decides compaction at every original boundary. Epochs, reduced
histograms, public CB lengths, semaphore counts and ties are unchanged.

The Blackhole compiler generated 15 or 20 instructions in the positive
or mixed-sign loops versus 25–26 per hit in the isolated control.
A host instruction interpreter checked 15300 randomized page calls per
program under UBSan. An independent two-page harness compared both
halves, thresholds including signed zeros and subnormals, maximum
finite values, all low-word masks, caller-visible lengths and every
modified live entry. The 262144 pairs included 242908 simulated
occupancy reductions. It verified calls into the unmodified fallback.
It did not simulate device ranking. A mocked descriptor comparison
covered 1152 rank programs. Only the two reader and two writer defines
changed per rank. Synthetic compilation with TT Blackhole headers
succeeded for eight read/write objects, including the binned pilot,
short packets, fast pull, team refinement and relay skew.

Charging 34 cycles/hit and 50 per active row, versus 50 and 41 in
the original model, projects 0.41 µs/query unskewed and 0.33 with skew.
A sustained 0.33 above 262144 corresponds to about 2.1 s at T1M across
eight layers. Run the 1797639473 expanded replay with `--hit-path`,
then repeat the 1797640911 windows with `--hit-path` before the
check name and `--paired-hits` after. The paired check times the
otherwise identical scalar control and requires bitwise output and
cache agreement. Keep the skewed team-refinement timing separate.

### Four K steps per score pair

Planning and implementation estimate 0.24 agent h, actual 0.12 h including the LLK review from 04:23 UTC. The control in 1797638775 took 695.53 cycles/page. Four HiFi4 dot tiles take at least 256 cycles. Reusing each IQ tile across two rows of IK removes 8192 operand bytes per pair. At a modeled aggregate 64 B/cycle that traffic represents 64 cycles/page before overlap. The scalar path uses eight individual matmul calls. The candidate replaces them with one four-step block call, including a dynamic throttle check that the individual calls lack. The two operand ports can work independently. The FPU floor is unchanged and a busy SFPU may hide the entire difference. A reduction of 20–45 exposed cycles/page across 2509 average shared pages × 2048 windows × 8 layers at 1.35 GHz would save 0.61–1.37 s.

Run `python -B models/autoports/nemochonk/job.py --timeout 420 --stall 140 tt.dsa.prefill.resident.run --row-score`. Use `--row-pack` separately only after the twin PACK control and transitions have passed. The first probe compares individual calls, four K steps per tile and four K steps for the full pair. It repeats those cases with two-face output, a shared metadata tile and twin blend. The second probe measures the PACK case and checks transitions. The existing exact-packet tests at both lengths and all four ranks remain mandatory.

The page address for depth d is 4 × page + d. The contiguous branch sets in1 column stride to four and advances K by one, restoring stride one before any copy. IK wrap uses two separate starts. The two resulting tiles traverse the original depth indices 0–3 in order, with unchanged BF16 input, HiFi4 compute, FP32 accumulation, metadata, predicates and destination ownership. No retained DST or queue change. A future live use must split any pair spanning a relay delivery into distinct waits and pops.

Synthetic Blackhole builds covered 36 TRISC objects. The expanded score paths had 544 scalar or 456 twin instructions per pair, identical within each control and symbolically equivalent on all 24 output vectors. CPU checks covered 36864 pairs per row mode including 2304 wraps, 54 mock plans with 270 injected corruptions detected, 12 invalid descriptor cases and 26 CLI launches. These checks cannot validate hardware liveness or cycle savings.

### One provisional rank for the untrimmed last shard

The optional `--fused-window` trial uses `--team-refine --rank-window`
with the six-shard masked relay and a four-block pilot. All defaults
stay unchanged. This part took 0.21 agent h, 05:17–05:30 UTC, within
the 1–2 h combined estimate. No device results are implied.

In replay 1797652907 the last index result followed the last scan by
1.517 µs/query on average at 811008. A host FP32 proxy from 128 queries
in each of eight captures found 465 of 1024 rows still carrying over
2048 candidates from shard five. Normally that shard's winners undergo
a local multi-pass selection followed by the global selection. A
Blackhole RISC-V instruction simulation of those two rankers and the
proposed combined ranker matched the exact provisional threshold,
fixed winner set and ordered near IDs across all 1024 lists. It
excluded transfers and refinement. Using peak work per layer, the
savings were 0.112 µs/query at one issue per cycle and 0.199 with
three-cycle load-use and two-cycle taken-branch penalties. Non-tail
lists of size at most 2048 additionally skip a redundant histogram
before forwarding. Target 0.1–0.25 µs/query, equivalent to roughly
0.6–1.6 s across eight layers above 262144 if sustained.

The original six source lists remain immutable through the merge.
Only a full team with an oversized tail and room for all candidates
tries the combined rank. Each 128 KiB half already fits two arrays of
12288 words, an 8 KiB histogram and 12288 halfword indices. Source
DMAs retain 32-byte alignment. The untrimmed tail's length rounds up
only for transport. Earlier list lengths include their original pads.

* Let q be the global provisional 2048th key. Discarding anything
  after the tail's own 2048th key preserves q. Require at most 2048
  tail entries in or above the 8192-wide bin containing q−8192.
  Thus every tail key that could enter refinement survives, and its
  complete radix bin fits during the first or second local pass.
* Within a single high eleven-bit bucket, these close keys stay in
  source order. If the interval crosses two buckets, the old selector
  splits higher and lower only when the lower bucket overfills the
  first pass. In that case stably partition only the tail's near list.
  The earlier lists always precede it. Strong winners outside this
  interval are independent of emission order before chronological sort.
* Failed capacity, threshold, tie or size checks take the complete
  original selector. A failed repair also reconstructs both original
  lists and reruns refinement locally on its mover. All five processors
  have finished using their assigned keys and spill areas before repair.
  The replay skips the already completed team rendezvous. Both movers
  join exactly once, even when only one attempted a combined rank.

Under UBSan a host harness using the actual selectors, window, repair
and team assignment with synthetic rescore values checked 10000 lists
and 20480000 final IDs across both chronological sorts. These included
106 stable boundary splits and 1276 failed repairs requiring replay.
A separate 16960 cases checked the non-tail fast path, including every
starting length from zero through 2119. The descriptor mock checked
1152 rank programs. Only the intended reader and writer defines changed.
Eight synthetic Blackhole reader and writer object builds succeeded.

Repeat the expanded P811008 replay with `--sparse-table --relay-skew
--team-refine --rank-window --fused-window` and the original transport
comparison. For the same T4096 trial add `--paired-window` after the
check name. It requires bitwise outputs and cache agreement with a
sibling running the original local selector before timing either.

### Chronological output from marked source ranks

The `--source-order` trial requires `--fused-window`. Estimated 0.12–0.25
agent h for an alternative to sorting absolute IDs, including the
rejected two-level bitmap. Actual 0.17 h including validation.
No device measurements yet. On a list
with 3,001 entries the Blackhole instruction interpreter counted
100,583 instructions using the ordinary digit passes and 86,241
with `--pair-digits`. A 1M-position bitmap needed 88,400 and was
discarded. Near 3,001 entries the successful mark pass takes 41,552
instructions plus one 8 KiB local NoC copy. At 1.35 GHz and 512 rows
per launch the issue-count difference against ordinary digits is
0.085 µs/query. Charging three extra cycles for load dependencies
and two per taken branch raises the difference to 0.194 µs/query.
The projected T1M saving over 786,432 queries and eight layers is
roughly 0.5–1.1 s if this mover controls the end of the merge.

A P811008 FP32 proxy using 128 IQ rows from each of eight captures
found 1,022 of 1,024 lists under the size cap with no early adaptive
reordering or oversized prefix shard. With relay skew it found 1,023.
Mean lengths were 3,007 and 2,814 respectively. Actual acceptance
also requires successful ranking and final monotonicity.

After refinement and before publication the private score vector is
dead. Its first 5,120 words fit below the disjoint ID vector at word
12,288. Mark each winning rank with its position plus one. Iterating
marks in source order and dropping zeros yields exactly the selected
multiset if there are 2,048 marks. A repeated rank loses a mark and
therefore forces fallback. Positions are nonnegative and below 2³¹−1,
so bit 31 of each unsigned difference detects every inversion. The
compacted output cannot overtake unread marks. On success a local
read and barrier publish this vector to the mover's original ID page
before releasing it. On failure the original ranks and absolute ID
vector are intact for the unmodified sort. The attempt is disabled
outside handoff, for out-of-range sizes and when local tail selection
was needed. No additional CB, semaphore or L1 scratch is allocated.

A CPU mock using the real merge, rank window, cutoff repair and both
sorts, with synthetic rescores, checked 10,000 merges under UBSan.
All 20,480,000 winning IDs matched. The isolated interpreter checked
3,600 executions, including repeated IDs and ranks, every size guard,
inversions and token zero. Descriptor comparisons covered 1,152 rank
programs. Eight synthetic Blackhole reader and writer objects built.
Run the expanded P811008 replay with `--fused-window --source-order`
and its existing transport check. For T4096 add `--paired-order` on
the window harness to compare this change alone using the same
team refinement, relay skew and sparse table on both sides.

### PACK blending on the live relay

The isolated resident replay 1797660531 produced exact score packets
on all four ranks. At 694.78 cycles/page for MATH, 504.05 for PACK
and 537.24 for the frequent ownership transitions it cleared the
540-cycle gate. Saving 190.73 cycles on 4160 pages would reduce the
P811008 scan by 1.15 µs/query before overlap. At T1M the 1536 full
windows starting at or above 262144 average 3338 eligible pages
per worker after alignment and relay skew. Eight layers give a
5.80 s arithmetic saving in isolation. The earlier relay model
exposes about 0.55 µs/query at 811008 under the existing credits.
Scaling by pages gives about 2.8 s exposed at T1M. Retiming the
integrated program is necessary.

The opt-in `--pack-blend` applies only to complete, even-aligned
masked pairs of shared tiles in the six-shard relay. Both metadata
copies and normal destination clears remain. The pilot, private
pages, leading or trailing singles, nonmasked pairs and attention
continue on MATH. Each ownership change drains old packets through
two empty exchanges. Both queues publish the final real pair before
the exit fence. There are no new CBs, semaphores or L1 allocations.

The host mock ran both original and changed score loops in 8614
schedules and compared every CB action and score input. Under UBSan
the two-credit model exercised both starting halves at depths four
and eight for 8096 ownership changes. In 1152 rank descriptors the
only difference was a compute define across 96 workers. The synthetic
Blackhole compiler built twelve objects. The gated PACK calls matched
the original 456 MATH instruction words, expanding to the same 544
instructions as the probe. Symbolic checks matched all 24 output
vectors in normal, short-packet and pilot-pair configurations.

Repeat the P811008 masked-pair replay with `--pack-blend` and
`--check-transport`. For the BF16 T4096 adjacent projection trial
add `--pack-blend` before the check name and `--paired-pack` after it
to time the otherwise identical MATH sibling. Validate every existing
ordered ID, output and cache check before comparing timings. No
retained DST, relay prefetch or alternative metadata layout is used.
Estimated integration and verification 0.30–0.45 agent h, actual
0.09 h (06:10–06:15 UTC) reusing the resident and relay harnesses.

### One SFPU traversal per score pair

Use the same real replay as paired masks with `--short-packet`
and either `--twin-score` (MATH) or `--twin-pack` (PACK).
`--quick-pull` is independent. Use the identical flags in trial
before check_windows. The resident probe supports `--twin-score`
and `--twin-pack` on their own. Require both resident lengths on
all four ranks, including ownership transitions for PACK, before
running the corresponding integrated job.

Each active reader has finished the pilot before publishing its
initial threshold. The original IQ and mix remain live until
rescoring. Each half copies its four rows of all four repeated
coefficients to the left faces of its threshold tile, moving the
conservative threshold and mask basis to the right. Base tile and
queue epochs are unchanged. The two halves use disjoint addresses.
A masked single and pair now copy one metadata tile. For a pair,
load each weight once for both columns on both pages, then execute
the original ReLU, MUL and three ordered MADs independently. The
masks still consume the unrounded scores.

Only complete aligned masked pairs delegate SFPU to PACK. Two empty
acquire/commit/wait/release sequences at each ownership change
force retirement of all old packets with two half-credits and leave
the destination half unchanged. No metadata survives PACK. The
MATH_PACK gate covers all pipelines, and a WAIT_SFPU precedes packing.
Single rows, pilot, short scans, mask-disabled windows and the
subsequent attention retain MATH ownership.

Synthetic Blackhole assembly expanded to 228 SFPU and cursor
instructions/page vs 272 original and 244 folded. The new schedule
avoids all 32 adjacent SWAP-to-dependent-product pairs of the folded
path. At 4160 pages and 1.35 GHz the 256-cycle HiFi4 floor is
1.54 µs/query, and overlapping that amount at the mean 2509 shared
pages/window gives a raw 7.80 s cold ceiling before issue stalls.
Saving another 44 instruction slots/page alone would give 1.34 s
at one cycle each. These ceilings overlap and are not additive.

Symbolic playback of generated SFPU assembly including replay found
identical ordered operation trees on all 24 score and mask vectors
for each of MATH, PACK and resident transition cases. The metadata
mock exercised 217728 half sends with 4032 published tiles. The
host credit model checked 12907 schedules and 21236 owner changes
with each starting half. Descriptor tests compared 864 rank programs,
rejected six invalid flag combinations and constructed 108 rolling
plans. CPU work through these probes totals 0.42 agent hours.

### Read six key pages ahead of draining the older score packets

The initial estimate was 0.45–0.80 agent h for implementation and
validation plus 0.06 board h. CPU work took 0.34 agent h, from 06:48
to 07:08 UTC on December 19, including the queue study. There are no
board results for this option.

Replay 1797652907 measured 5.990 µs/query for the shared span and
8.974 through the last index worker at P811008. Its 4256 longest
shared pages cost about 4.28 µs/query at 695 cycles each and 1.35 GHz.
The baseline reader can have only four score pages in flight. A
dense patch of survivors can block scoring, then delay every one
of the sixteen readers sharing that relay. The next global cutoff
also waits for the slowest of the six shards.

With `--score-ahead 24` NCRISC publishes a six-page group and issues
the next read before draining an older batch of scores. The original
five relay slots, eighteen input slots, remote addresses and credit
order are unchanged. Keep at most 25 published pages pending after a
drain, so at most 31 can be pending after the next delivery. Increase
both LOGITS aliases together to 32 FP32 pages. This adds 112 KiB per
worker, or 48 KiB with short packets. Depths 56 and 104 are available
with leads 48 and 96. The same allocation is available for eight-tile
OUT groups after the score queues drain.

Only the full shared interval from P262144 uses the grouped reader.
Both 2048-key boundaries and physical FIFO wraps split its batches.
The 8192-key pilot advances both readers by exactly 256 pages. Keep
the original traversal and fallback compaction inside each 32-key page.
Catch up through every active checkpoint on the first delivery with
at least two subsequent pages. This exposes at most seven subsequent
pages, with up to six more requested, before TRISC's existing 16-page
threshold change. Differences in origins across the sixteen readers
are at most fifteen pages. The 64 pages between relay reuse and the
last published block cover these differences and both groups.
The last delivery restores the ordinary two-page private lookahead.

A CPU event model used FP32 proxy scores for 1024 eight-layer replay
rows at P811008. It omits the current window's new keys, approximates
relay and cutoff timing and shares the same logical origin per shard.
At 695 cycles/page it gave 5.46 µs/query in the control and 5.18 with
lead 24. Varying six-page issue and completion latency, and increasing
candidate service by up to 20%, gave savings of 0.28–0.37 µs/query.
The nominal saving with `--hit-path` together was 0.45. At 504
cycles/page the corresponding nominal values were 0.36 and 0.67.
Compare whole stream and index time. The larger queue moves stalls
from score wait to input reservation inside issue. Quick pull alone
measured 6.395 to 6.373 on the unskewed pair 1797639473 and 1797663501.

Six simulated progress sweeps covered 516 window and rank cases each
with 96 readers, all depths, relay skew or pilot sharing. Each retired
over 177 million pages. The highest outstanding count was one below
the new depth. Separate UBSan host runs exercised both packet widths
and all leads using the two reader schedules, real masked consumption
and adaptive compaction, simulated DMA and a deterministic local
checkpoint filter. They matched 25,449,021 live score and ID pairs per
configuration including 566 compactions. Mocked descriptors checked
3456 rank programs and 288 rolling cases. Twenty synthetic Blackhole
reader compilations covered profile builds, short packets, pilot
sharing, PACK blending and twin scoring. Device progress, numerical
equivalence and timing still require validation.

Repeat expanded replay 1797652907 with `--score-ahead 24` for exact
heads and rank-local IDs. In the 1797640911 T4096 check add
`--relay-skew --rank-window --team-refine --score-ahead 24` before
the check name and `--paired-ahead` after it. Require bitwise output
and cache agreement. Test `--roll-six 16` separately.

### Prepare cutoff histograms while the readers are waiting

The second estimate was 0.38 agent h plus 0.06 board h. The CPU
study, implementation and tests took an additional 0.15 agent h
from 07:08 to 07:17 UTC on December 19. No board result is claimed.

The first model for `--score-ahead` still charged 0.42 µs/query of
exposed local histogram cost at P811008. The slowest shard at the
last active cutoff had 5257 live keys per four-row list on average
in the FP32 proxy. Waiting until all 81920 keys have been scanned to
count those survivors stalls the five other shards in its group.

`--idle-bins` is independent of `--score-ahead`. While a pair is
unavailable, a data mover can clear one private row or count up to
32 keys. With a deeper score queue NCRISC can count up to 64 while
it lacks space for the pending and following six-page input groups.
The polls advance no pointers and replace no waits. Even if every
poll finds work ready, the ordinary cutoff can still complete.

Each mover tracks its checkpoint and four cursors. It uses the same
64 KiB CUTOFF workspace and the same saturating 11-bit digit as the
original. Counts are exact. Each new key increments its fine bin
and the corresponding 64-bin group total. Both counts are bounded by
4096 even for ties. A compaction invalidates the four cursors together
before any list or scratch can be rewritten. At an active checkpoint
the mover either completes the append-only suffix of a prepared row
or rebuilds the row from its entire live list. The same two barriers
still bracket the six-worker reduction. No remote read, packet,
threshold publication, score value or list order changes.

Simulating the two options on the same eight-layer FP32 proxy used
all four row lengths at each 32-key boundary. At 695 cycles/page,
charging 55 cycles per poll and 23 per background key, the projected
saving was 0.33 µs/query alone and 0.59 together. Adding `--hit-path`
gave 0.75. At 504 cycles/page the histogram increment over the deeper
queue fell to 0.05 and went to almost zero under higher relay load.
With 100 cycles per poll and 31 per background key the option can
regress slightly at 504 cycles/page. These are estimates. Include
issue, score wait and all downstream workers when measuring speed.

Six UBSan host runs covered both packet widths and all three queue
depths. Each compared 24,640 complete histogram rows to a scalar
oracle and the original packed implementation. The real compactor
invalidated prepared state 386–391 times per run. The two schedules
matched 25,449,021 live score and ID pairs per configuration. Another
1080 six-shard half-collectives exercised the compiled reduction and
filter code with immutable peer histogram snapshots and simulated
NoC calls. Thresholds, published BF16 tiles, all four histogram rows
and candidate arrays agreed across 22,904,701 retained entries.
Thirty synthetic Blackhole reader and writer builds compiled.
Mocking 2304 rank descriptors changed only the four data-mover
defines. Another 288 rolling cases checked adjacent projections.

Add `--idle-bins` to the 1797652907 expanded replay, separately and
with `--score-ahead 24`. Check all eight layers' heads and rank-local
IDs. In the 1797640911 T4096 setup add `--relay-skew --rank-window
--team-refine --idle-bins` before the check name and `--paired-bins`
after it for a matched bitwise output and cache comparison. A separate
`--roll-six 16` check covers staggered adjacent projections.

### Amortize relay credits across three blocks

The estimate was 0.20 agent h plus 0.03 board h. The CPU model,
implementation and checks took another 0.09 agent h from 07:18 to
07:23 UTC on December 19. There are no board results for this option.

At P811008 the longest shared stream has 266 blocks of 16 pages.
With `--relay-depth 3` the loader can advance by up to fifteen blocks
and needs only 89 acknowledgments per reader. Each existing slot
counter now covers three consecutive blocks. The reader still receives
the original one-block notifications, and all 16 readers vote after
their last local read of every 48-page interval. One vote also covers
a partial final interval. Reuse of its first block requires all
sixteen prior votes, which cannot include a future vote because
that block has yet to be published. The final release waits for
the last interval just as it did for the last block.

Before the next overwrite the four other intervals span 192 pages
instead of 64. This covers 15 pages of skew at the checkpoints and
the outstanding six-page reads. The 240 common pilot pages occupy
five complete intervals. The fast-pull address table's original
240-page period also covers all fifteen physical blocks and the
same six-page rotation. Payload, score and threshold order are
unchanged.

SUMS starts at its original address. It grows from 16 to 48 FP32
tiles on 96 readers and six loaders. The extra 128 KiB covers ten
more 8192-byte slots while keeping both eight-tile sums and 32-tile
BF16 input groups for the following projection aligned. Peak mocked
CB bytes were 870400 with ordinary score buffering and 980992 with
lead 24. At lead 96 the upper bound was 1275904 before code and
runtime reservations. Prefer lead 24 for the combined trial.

With five counters in both cases, the P811008 event model projected
an incremental saving of 0.09 µs/query at 695 cycles/page and 0.22
at 504. On top of lead 24 and background histograms, it projected
0.07 and 0.23 respectively. The combined projected savings over
the baseline for each modeled speed were 0.66 and 0.64. A higher
relay latency, NoC congestion or a different memory layout can
change the result. The alternative remains opt-in.

Nine UBSan sweeps with mock DMA, randomized interleaving, reordered
transactions and the actual relay code processed 9198 schedules,
155284032 deliveries and 3460320 credits including registration.
They checked the reads at every reuse, partial intervals, final
release and restored tables. Variants covered 32, 64 and 128-key
blocks, pilot sharing, skew and fast pulls. Six additional progress
sweeps exercised lead 24, 48 and 96. Descriptor comparisons covered
3456 rank programs and 288 rolling projection cases. Twenty synthetic
Blackhole builds checked reader and loader combinations. Six more
checked the combined histogram and deeper relay.

Add `--relay-depth 3` to the 1797652907 expanded replay and require
exact heads and IDs. In the 1797640911 T4096 setup add `--relay-skew
--rank-window --team-refine --relay-depth 3` before the check name
and `--paired-depth` after it. Compare output and cache bytes.
Also run a separate `--roll-six 16` to exercise the W2 input alias.

### Emitting the terminal winners after exact repair

This experiment took .25 agent h from 08:24 to 08:39 UTC, December
19. Estimate 1.5–3 h for the investigation. The first design would
use all 30 processors in the six-worker group for the rescore.
On the prior 1024-row FP32 workload proxy, assuming 16.5–23k cycles
per key and a 30k-cycle rendezvous, it saved only .087–.138 µs per
query. Keep the five local processors. No device timing yet.

Replay 1797663368 with sparse page lookup, relay skew, team refinement
and rank windows at prefix 811008 took 7.454 µs per query to the last
scan and 8.949 to the last index. The opt-in `--direct-rank` targets
that gap. It requires the six-shard team and rank window and replaces
the separate `--fused-window` and `--source-order` experiments.

* Load each merged list once, including the untrimmed tail. Keep the
  original local selection for short and partial owner groups and for
  merged lists outside 2049–6144 entries. The histogram has the high
  twelve bits in its first pass and seven more bits in its second.
  Each count holds both the total and the tail population. Neither
  halfword can carry. The histogram, 6144 halfword indices and two
  small crossing arrays fit in 30408 bytes before the 32 KiB scratch
  becomes a rescore batch.
* The local tail selector leaves the global provisional 2048th key
  unchanged. Require the entire 8192-wide digit at the lower edge of
  the near interval and every higher key to fit in the tail's own
  2048 winners. Preserve near order even if the original local selector
  separated adjacent high eleven-bit buckets. Prefix pads stay in
  place and the tail DMA rounds up without changing its true length.
* Count the fixed winners without writing their indices. Convert only
  near tail IDs to absolute positions for the unchanged rescore and
  stable repair. Mark the resulting near winners and losers explicitly.
  Then the original cutoff comparison on all other keys and a single
  pass over the IDs give the chronological output. An inversion takes
  the original sort. A failed certificate or repair reruns the ordinary
  selector from immutable inputs. After a failed repair the second
  rescore stays on the one mover that requested it. Each row still
  joins the team exactly once.

A CPU proxy used all 4096 queries of 1797603235 at 811008, live
causal positions and skewed boundaries. FP32 provisional scores and
simulated checkpoints approximate candidate populations. With the
production integer rescore on the captured BF16 operands, the two
merges matched 57176 ordered near IDs and 8388608 winning IDs. All
4096 lists passed certification and repair, nine required the
high-bucket split and two needed the chronology sort. ASan and UBSan
also covered 30000 synthetic lists, 273 high-bucket splits and 3236
failed repairs. The 61440000 final IDs matched. Mocked comparisons
covered 1152 descriptors and 44 invalid paired commands. Twelve
synthetic Blackhole mover builds succeeded, including the baseline.
The ordinary candidate added 5204 and 5156 text bytes to the two
unlinked objects. Check actual JIT fit.

The Blackhole instruction interpreter included the original token
positions, both stand-alone local trim and merged rank, plus stable
repair and final ordering. It omitted DMA, barriers and the rescore
loop. At one instruction per cycle the mean of eight peak ranking
costs drops .474→.235 µs per query. With three load-dependency and
two taken-branch cycles the estimate is .801→.334. Charging each team
23k cycles per five keys and taking the maximum over the mesh gives
.226–.460 µs per query saved against rank-window and .048–.090 over
the earlier fused-window and source-order pair. The latter simulation
omits the local 8 KiB copy. A sustained .226–.460 across the last
786432 queries in eight layers is 1.42–2.89 s at 1M. No CB, barrier,
score arithmetic, launch or change to defaults is involved.

Repeat 1797663368 with `--direct-rank`. For 1797663256 add the
same option before the check name and `--paired-direct-rank rank`
after it. Use `--paired-direct-rank order` to compare against fused
ranking and source order. Keep all eight replay layers, seven window
checks, cache checks and an independent `--roll-six 16` comparison.

## Adjacent unicast chain experiment

`--chain-relay` uses the existing long BF16 relay launch with six
loaders, 96 query workers, six spare cores for W1 and two fabric
senders. Select `--score-ahead 24`, `--aligned-loaders`, `--peer-signals`
and `--mask-pairs` with the ordinary private pilot. Leave `--relay-depth`
at one. Each loader feeds the first worker of one serpentine path.
Each reader forwards the same six BF16 pages once along its path,
except at the final worker. No change to score order, candidate
selection, KV or the merge. The NoC choice follows the direction
of each logical one-hop send. Physical placement may include gaps.

A receiver's TEMP now holds eight groups of six pages, 393216 bytes
shared with the original page table. All readers save their suffix and
register before a loader may send. Each source fences the payload
before signalling its arrival. A reader retires its preceding send
at the next issue before waiting and retires the final send immediately.
Upstream permission to send group g+5 comes only after the consumer
can leave five slots free. This retires g−3, whose send was fenced when
g−2 started. Arrival and credit counts are monotone with a single
producer each. The final arrival proves there are no more incoming
writes. All outbound transfers drain before the reader restores its
table. W2 still waits for the 16 final registrations on each shard.
W1 now rounds its remaining-page trigger to a six-page boundary.

The port floor at P811008 is about 1.54 µs/query for 4160 pages at
32 B/cycle and 1.35 GHz. An event model using the original candidate
counts and a PACK score cost of 504 cycles/page projects a 4.20–4.65
µs/query shared scan. This assumes 430–600 feeder cycles/page, a
1660–1880 cycle send latency per six pages and 300–400 issue cycles.
The model projects a .16 µs/query loss against uncongested PACK relay
and a .65–.82 gain when the previous relay is congested. Loader stalls,
relay depth and shared cutoffs need device measurement.

CPU checks covered 4280 randomized transport cases and 1824 six-shard
cutoff simulations. Synthetic Blackhole builds covered both networks,
profiling, rolling projection and the plain, PACK and twin scorers.
The disabled reader and multicast objects compared byte-for-byte.
On hardware compare 1797671809 plus `--short-packet --pack-blend`
with the same options replacing `--relay-depth 3` by `--chain-relay`.
Retain all eight expansion replays and their exact heads and local IDs.
Time seven T4096 prefixes through `check_windows --paired-chain`
against three-block credits. Check rolling W1/W2 separately with
`--roll-six 16`. The profiler's ring-group count now refers to six
pages and broadcast time covers the first unicast only.

## Pipelining loader reads

`--feed-ahead` changes only shared_fetch.cpp. Split the existing
48-tile SOURCE_RM into three four-page groups. Two tagged reads may
overlap while TRISC tilizes the preceding four pages. Count the
in-flight group against the free space and publish each group only
after the tagged barrier. Drain the last group before the W2 handoff.
The index cache uses 256-byte interleaved rows in eight DRAM banks.
An aligned 32-row index advances each bank by index × 32 bytes.
The eight bank routes can therefore be cached at kernel entry.
The tilizer and peer transport keep the same BF16 data layout and
the same ordering, including a final two-page group.

In replay 1797671809 the mean non-credit cost on shard 2 was
740 cycles/page, including broadcast and notification. A feeder
bottleneck at that level would cap the chain model with PACK near
5.1 µs/query. A feeder capable of 450 cycles/page gives a modeled
4.20–4.55 µs/query. Actual DRAM stalls and the degree of overlap
require device measurements. Use the same eight replay commands with
`--feed-ahead` for either the three-block relay or the unicast chain.
`check_windows --paired-feed` toggles only the feeder. Include the
ordinary seven prefixes and a separate 7680-entry check with explicit
`--refine` through prefix 241664. Keep rolling tests on the larger table.

A CPU simulation with reordered tags covered all 480 aligned T512
windows of the 240K pool on six shards and 192 additional cases. It
verified 415324 batches, including 332017 with overlapping transfers.
A further 1070 skewed cases at 32800 entries checked 268363 batches.
Both NoCs compiled offline with 30720-byte and 131200-byte tables,
including the W2 transition. The disabled feeder objects were
byte-identical. Device accuracy, fit, liveness and timing remain open.
