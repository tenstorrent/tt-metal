# sparse_dispatch_2d

`ttnn.experimental.moe_block.sparse_dispatch_2d(xbuf, route, resources, *, arena=None) -> xbuf`

The MoE block's dispatch: each chip sends its rows along the trees selected by the route words.

## Inputs and result

- `xbuf` `[1, 1, N * S, W]` ROW_MAJOR, DRAM interleaved, per chip: chip `(r, c)`'s own S rows already at slots
  `(r * C + c) * S + t` (the MoE head writes them there). Filled in place: slot `home * S + t` lands on every chip
  the row's route word names and each intermediate relay. Slots outside the tree are untouched.
- `route` `[1, 1, 1, RW * S]` uint32, per chip: a route word per own row. Up to 16 chips one word
  (`mask | order << 16 | link << 17`), beyond two (`mask`, `order | link << 1`). `order` 0 sends the row along its
  mesh row first (X), 1 along its column first (Y); `link` picks the fabric link of every hop.
- `resources`: `MoEBlockResources`. The op takes from it the mesh plan (neighbours, links, torus wrap), the port
  cores (the cells nearest their link's Ethernet core on NoC1), `plan_key()` and its persistent semaphore words (made
  at the first call).

## Program

One program for the whole mesh (merged from every chip's descriptor). Per direction (X+, X-, Y+, Y-) with a neighbour and per link, one **port core** next to the
link's Ethernet core runs two kernels:

- reader (RISCV_1, NoC0, `sparse_dispatch_2d_port_reader.cpp`): merges the port's own rows (those whose tree starts along
  its direction) with up to three input manifest rings (0: rows continuing in its direction; 1 / 2: rows turning
  into its axis that arrived moving + / -), reads each row from `xbuf` or a worker slot and hands rows plus 16-byte entries to the
  sender `group` at a time.
- sender (RISCV_0, NoC1, `sparse_dispatch_2d_port_writer.cpp`): fences with the neighbour's opposite port, writes each
  row one fabric hop to the neighbour (two rows a packet when `pack` is 2), and stages
  for the neighbour's ports the entries they need (continue / turn + / turn -), sent `manifest_batch` at a time
  with a fused write + counter increment. The block's L1 plan caps the group size at 2, 4 or 8 rows.
  Standalone dispatch can use up to 8 rows.

### Completion on lines and rings

Raw and encoded rows use the same forwarding protocol. Word 0 holds the slot, remaining hops,
axis order and L1 source flags. Only the owner checks the encoded range. Word 1 holds the
destination mask. Each sender issues all pieces on one connection before publishing an entry.

Each axis has its own maximum arm length H, computed from its ring span table or the length of
the line minus one. After local rows, each port sends H − 1 straight markers, closes its turn
streams once, then sends H − 1 more straight markers for the second leg. The reader waits for
the preceding upstream marker before advancing, using the other axis's H for incoming turns.
A missing input is already closed. Phase 2H − 1 is local and asks the sender to fence its link.
This also covers H = 1 and terminal links.

The default manifest batch holds 16 entries. On Blackhole, the factory adjusts batching for
row width, packet count and arena capacity. Straight streams may flush earlier than turns to
keep the next hop busy. Markers flush their streams immediately. Before waiting for the reader,
the sender drains all partial batches. It waits for the NoC to finish reading each batch and
header before reuse, so each stream needs one buffer.

### Lossless BF16 transport

On Blackhole, 64 non-port workers encode a suffix of complete 64-row waves. The host checks the
worker grid, virtual coordinates and arena capacity. Ports send a raw prefix while workers encode
the first wave. Each worker increments one shared counter per wave. Every port waits for 64
arrivals before reading that wave. A shared counter keeps publication at 64 increments per
wave even on chips with eight ports. Each wave has its own counter so early arrivals for the
next wave cannot release the current one.

Without an eligible layout the same ports send raw rows throughout. On a program cache miss,
the Op debug log reports the chosen transport, wave count and any reason for raw transport. To see it,
build with `TT_METAL_ENABLE_LOGGING=ON` and run with `TT_LOGGER_LEVEL=debug TT_LOGGER_TYPES=Op`.
This reports the program choice. Individual outlier rows can still go raw at runtime.

Each piece contains five to seven 1 KiB groups. The SFPU packs 16 vectors into 13 by subtracting
`0x3200` from nonzero BF16 bit patterns with exponent fields 100 through 131. Code zero represents
+0. The colliding value `0x3200`, negative zero, subnormals, out-of-range values, infinities and
NaNs force the **whole row** to travel raw. The sender checks both pieces before sending either.
On failure it reloads the original bytes, restores the raw packet count and clears the L1 flags.

The reader gathers both pieces contiguously. When they fit in one payload a scatter write lands
them in separate tile-aligned L1 pages. For example, a 12,288-byte row compresses to 10,240 bytes,
so it takes one packet with a 10,304-byte payload or two with a 6,208-byte payload. Each worker
reserves one page per source, wave and piece. On 32 chips, compact input and output FIFOs let
three waves of two-piece rows fit in a 1,280 KiB arena.

Workers initialize the last word of each of the four NoC streams per piece to `0xffffffff`.
Valid pieces have zero high halfwords there. Because
[Blackhole orders each stream](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/NoC/Ordering.md),
workers can decode complete rows while ports forward them from L1. The final link increment
requests a fabric flush, ordering earlier writes to all cores on that channel. After all incoming
links and workers signal, workers scan once more, drain the queue and fence their DRAM writes.

### State and caching

| What | Where |
|---|---|
| Manifest rings (`manifest_layout(...).total_entries` x 16 B a port core) | a CB of the program (the first one, so at the CB base: the same address on every port core of every chip, which remote senders rely on). Contents need no zeroing (consumed by count). |
| Ring counters x 3 + fence ready word | `MoEBlockResources.persistent_words("sparse_dispatch_2d/ports/sems")`, 16 B apart on every port cell of every chip, zero between calls (each call returns them to zero). |
| Rows, metadata, plan, stage CBs | `2 group row_bytes`, `2 group 16`, `plan_bytes`, `3 x manifest_batch x 16`. |
| Codec CBs | Incoming pages, encoded pages, input and output FIFOs, command queue and args on 64 non-port workers in the same arena. |
| Codec semaphores | Four program semaphores for readiness and completion, per-wave publication and their readbacks. |
| Args CB (`CB_ARGS`) | 256 B a port core: the reader's and sender's blocks of values, copied in from the DRAM args table. |

The program hash covers the resource plan key, group cap, packing and tensor specs.
The factory derives the actual group, manifest batch and worker scratch layout on cache misses.
The hash excludes addresses. Every address in the runtime args is a tensor base (xbuf, route, the semaphore words); the blocks hold
them as fixups and the kernels add the addresses from their common args (`common/args_table.hpp`). A cache hit
rewrites those common args and re-points the arena-backed CBs (`write_program_addresses`), every time. The mesh plan,
port cores and semaphore words are computed once per resources object.

### Design notes

- The head, dispatch and combine use the same L1 arena in sequence. The combine initializes
  its own storage on each core and orders that with its cross-chip start barrier.
- The manifest is a CB (above), not a per-call L1 tensor; the semaphore words are one persistent tensor (the same
  16 B words every call).
- Port placement and links come from `MoEBlockResources` (`tt_fabric::get_forwarding_eth_core`). Placement changes
  only performance, never the result.
- `group` is one of 2, 4, 8 (`kGroups`): at least 2 so the sender can pair rows, and the cap of 8 is an
  empirical choice. The factory chooses `manifest_batch` internally, starting at 16 (`kManifestBatch`).

## Tests

`tests/ttnn/unit_tests/operations/experimental/moe_block/sparse_dispatch_2d/`:

- `test_sparse_dispatch_2d_host.py` (no device): the wiring's invariants and the group / pack defaults.
- `test_sparse_dispatch_2d.py` (device, LoudBox 2x4 FABRIC_2D or Galaxy 8x4 FABRIC_2D_TORUS_XY): bit-exact against the
  torch model on random rows with uniform routing, raw and arena-backed transport, single and split packets,
  forced fallback in either piece and a cache hit with a different arena address. On a Blackhole Galaxy,
  a row of positive zeros must overwrite a marker in the receiver's encoded page. The 10,240-token split case
  checks that the first of three waves arrives in a 1,280 KiB arena.

Run `scripts/run_safe_pytest.sh models/demos/deepseek_v3_d_p/tests/moe_block/test_dispatch_paths.py`
on Blackhole ring×ring meshes. The model checks verify an encoded landing with Kimi K3.1 at
5,120 tokens on 4×4 and GLM 5.3 at 2,560 and 5,120 tokens on 8×4, using each model's arena and
fabric payload. The 4×4 Kimi test at 10,240 tokens exercises both worker counter columns, idle links, a single owner with
padded four-hop routes, and dense traffic. Two trace replays must overwrite a poisoned L1 page
with different encoded values. The test verifies the dispatched BF16 bits without checkpoint data.
