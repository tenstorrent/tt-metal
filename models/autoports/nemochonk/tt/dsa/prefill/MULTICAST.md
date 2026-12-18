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
