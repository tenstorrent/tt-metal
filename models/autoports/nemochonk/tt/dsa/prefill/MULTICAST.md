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
