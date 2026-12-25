# sparse_dispatch_2d

`ttnn.experimental.moe_block.sparse_dispatch_2d(xbuf, route, resources, *, arena) -> PackedExpertRows`

Blackhole dispatch packs each token once on its owner, then forwards the packed bytes along the routing tree.

## Inputs and result

Dispatch supports 2 to 32 chips. A line can have up to 16 chips because each hop count
uses four bits. A ring also needs two span bytes per destination mask. The host rejects
rings of 12 or more chips because the table alone would fill Blackhole's 8 KiB of local
memory on each port RISC.

- `xbuf` holds only the local BF16 owner rows in interleaved row-major DRAM, shape
  `[1, 1, S, W]`. Each chip owns S tokens of width W. The head writes local row t.
- `route` contains S entries in a row-major uint32 tensor of shape `[1, 1, 1, RW * S]`.
  With up to 16 chips, each entry uses one word, `mask | order << 16 | link << 17`.
  Larger meshes use two words, `mask` and `order | link << 1`. Order 0 sends the row
  along X first and order 1 along Y first. The link stays the same across hops.
- `resources` supplies the mesh plan, port cores, persistent semaphore words and packed
  DRAM storage. Dispatch creates the persistent buffers on the first call.
- `arena` is the block's shared L1 allocation. It must cover all ports and the encoder grid.

Dispatch leaves the head's BF16 input intact. It returns `PackedExpertRows` for
`routed_experts_combine`. The owner and each destination can read token t at global
slot `home * S + t`, where `home = r * C + c`. Relays may also receive that slot.
Other slots may contain stale bytes. The next call on these resources reuses the storage.

### Capacity per chip

Let P be the packed bytes per row, `W + 64 * ceil(W / 1024)`. The head reserves
`2 * S * W` bytes for BF16 inputs. Dispatch reserves `N * S * P` bytes, one P-byte
page per global token, as a persistent row-major uint32 tensor. Use the padded
slots in one split when calculating S. There is no per-layer copy.

For GLM 5.3 with 10,240 slots and width 6,144, each chip on an 8×4 mesh holds
320 BF16 rows (3.75 MiB) and 10,240 packed pages (63.75 MiB). On 4×4 the local
input grows to 640 rows (7.5 MiB). The packed allocation stays the same size.

Each port normally buffers two groups of packed rows in the shared L1 arena. At a group size
of eight, GLM uses `2 * 8 * 6528` bytes (102 KiB) per port for rows. The arena
also serves other ops, so reducing this buffer need not reduce the arena allocation.

On the 4×4 line × ring, Flash F1 uses 160 rows per chip. With the 7,232-byte fabric
profile and sufficient arena space, a port buffers four groups of eight 1,664-byte
rows (52 KiB). The reader alternates two transaction IDs for payloads and polls
wave counters on a third. It publishes rows and metadata together in FIFO order
and drains before waiting for another port. The wire format stays the same.

## Program

One program covers the mesh. Each chip uses an 8×8 worker grid to pack its own rows
and store incoming rows. Each direction and link with a neighbour has a port core
near its Ethernet core. Two kernels run on each port.

- The **reader** (RISCV_1, NoC0) merges local rows with up to three incoming manifest
  rings. Ring 0 carries rows continuing straight. Rings 1 and 2 carry turns from
  the two directions on the other axis. The reader fetches packed rows from worker L1
  and hands them to the sender in groups of 2, 4 or 8, with a 16-byte entry per row.
- The **sender** (RISCV_0, NoC1) fences with the opposite port and sends each row one
  hop. It batches forwarding instructions for the neighbour's ports, using a fused
  write and counter increment to publish each batch.

### Completion on lines and rings

Word 0 holds the slot, remaining hops and axis order. Word 1 holds the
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

### BFP8 transport for routed experts

The block's indexed expert reader takes BFP8 input. Dispatch performs that conversion
before transmission and writes the same bytes to the owner and destination DRAM slots.
There is no BF16 reconstruction between dispatch and the expert. Quantization is lossy
relative to BF16. The correctness check compares expert and block outputs against the
same BFP8 conversion in the original injector.

#### From one row to a transport tile

The head writes one contiguous BF16 row per token. A worker reads a piece of that row
into L1. Every 2,048 bytes already fit a tile slot. The [codec](device/kernels/compute/sparse_dispatch_2d_codec.cpp)
runs one `copy_tile` into destination registers and one `pack_tile` to BFP8_b per slot.
It needs no transpose, SFPU arithmetic or other tokens.

| Layout | Contents of one full tile |
|---|---|
| Source in L1 | 1,024 adjacent BF16 features of one token, in four consecutive 256-value faces |
| Packed row | 64 exponent bytes followed by 1,024 sign-and-magnitude bytes |
| Expert matrix | 32 selected tokens × 32 adjacent features, stored as four 16 × 16 faces |

The first 32 features occupy two consecutive rows of the first source face.
Each group of 16 features shares its largest exponent. The native packer rounds each
value to E8M6 before rounding at that shared exponent. For example, with a group maximum
of 1.0, 38.25/64 becomes 38.5/64 and then 39/64. Rounding directly would produce 38/64.
Dispatch preserves the expert's BFP8_b inputs. This conversion discards BF16 precision.

Kimi K3.1 has 3,584 routed features. Its four copy/pack pairs produce three full tiles
and a final slot with only two live faces. L1 holds 4 × 1,088 = 4,352 bytes. The last
slot contributes its entire 64-byte exponent area and just 512 value bytes to the
packet and DRAM page, so both carry 3 × 1,088 + 576 = **3,840 data bytes**.

#### Fabric bytes per token per forwarding hop

The [port writer](device/kernels/dataflow/sparse_dispatch_2d_port_writer.cpp) sends the
actual payload length. If the row exceeds the configured limit it splits at the midpoint,
which must fall on a whole-tile boundary. Both pieces must fit. Each packet in the tested
Blackhole 2D builds adds a 96-byte `HybridMeshPacketHeaderT<36>`.

| Model | Features | Transport tiles | Payload limit | Payload sent | Packets including headers | Total per hop |
|---|---:|---:|---:|---:|---:|---:|
| Kimi K3 and K3.1 | 3,584 | 3½ | 7,232 B | 1 × 3,840 B | 1 × 3,936 B | 3,936 B |
| DeepSeek V4.1 Flash | 5,120 | 5 | 10,304 B | 1 × 5,440 B | 1 × 5,536 B | 5,536 B |
| GLM 5.3 and Mistral Large 4 stage | 6,144 | 6 | 6,208 B | 2 × 3,264 B | 2 × 3,360 B | 6,720 B |
| MiniMax M3 and Mistral Large 4 whole mesh | 6,144 | 6 | 12,352 B | 1 × 6,528 B | 1 × 6,624 B | 6,624 B |
| MiniMax M4 | 7,168 | 7 | 14,400 B | 1 × 7,616 B | 1 × 7,712 B | 7,712 B |

Local delivery sends no fabric packets. Each forwarding link carries the row again.
Totals exclude control traffic, acknowledgments and physical link framing.

#### From packed rows to expert matrix tiles

The [expert reader](../flat_routed_expert/device/kernels/x_injector_reader.cpp) gathers
the same feature segment from up to 32 token pages selected for one expert. It issues
two reads per live row per segment into separate L1 planes. The value plane has a
1,024-byte row stride. Each row of the exponent plane reserves 64 bytes, one per
group of 16 values.

- GLM gathers six 1,024-feature segments, reading 6 × (64 + 1,024) = 6,528 bytes per row.
- Kimi gathers seven 512-feature segments, reading 7 × (32 + 512) = 3,808 bytes per row.
  Its 3,840-byte DRAM page includes 32 unused exponent bytes in the last partial tile.
  The reader skips those bytes and reads each live exponent only once.

For each half tile the reader copies 32 exponent bytes into the matching half of the
L1 slot. The lower half uses offset 0 at both ends and the upper half uses offset 32.
This keeps the source and destination addresses congruent modulo 64 for Blackhole
DRAM reads and preserves the hardware tilizer's layout.

The [fast tilizer](../flat_routed_expert/device/kernels/x_injector_tilize_compute.cpp)
unpacks the planes and repacks four compute tiles at a time. In the first output tile,
each token contributes features 0–15 to the left face and 16–31 to the right face.
Token positions 0–15 fill the upper faces and 16–31 fill the lower faces. The exponent
groups stay intact. No BF16 intermediate goes back to DRAM.

Across the full width, each group of 32 routed tokens produces **112 compute tiles for
Kimi** or **192 for GLM**. Only the source row pieces travel over fabric.


#### Overlap and completion

The host checks the worker grid, virtual coordinates and arena capacity. Each wave
covers up to 64 owner rows. All 64 workers publish readiness, including idle workers in
the last wave. Every port waits for that wave's counter before reading its packed pages.

Dispatch runs in one device launch. Each worker can track 16 wave counters and
160 landing pages, with one page per source chip per wave. On 8×4, 32 source chips
leave room for five waves of 64 rows each. A 20,480-token GLM forward has 640 rows
per chip. The kernels process rows 0–319, then reuse the same L1 pages for rows
320–639. The fabric connections stay open and the route plan is read once.
Both passes use the original route indices and write to disjoint slots of one
packed DRAM tensor. A short final pass encodes only the waves it needs.

Only the packed pages need to stay live for forwarding. Each worker reuses up to two
BF16 input pieces, so it can read the next piece while the packer converts the current one.
For Kimi, this FIFO uses 8 KiB per worker for one wave and 16 KiB for two or more waves.
The worker buffers fit inside the shared MoE arena. Forwarding reads the packed L1 pages directly.

Incoming pages precede the owner's encoded pages in each worker's arena. The worker marks
the last word of each of four 16-byte NoC streams with `0x80808080`. The trailing bytes
are mantissas. The [packer](https://github.com/tenstorrent/tt-isa-documentation/blob/main/TensixTile/TensixCoprocessor/Packers/FormatConversion.md)
clears the sign of a zero magnitude, so a valid mantissa cannot equal `0x80`.
Once all four words have changed, the piece is ready because
[Blackhole orders each stream](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/NoC/Ordering.md).
Ports can forward from L1 while workers write packed rows to DRAM.

Program semaphore addresses can differ between hosts in the same mesh. Opposite
ports exchange start and completion signals through their persistent READY words,
which have the same L1 address on both chips. Each exchange consumes one increment.
The completion signal flushes the preceding writes on that link. After receiving it,
the port increments its own chip's completion counter over the local NoC.

Before reusing any pages, workers wait for every incoming link to flush and every
local port reader to finish its forwarding reads and clear its manifest counters.
Workers then scan once more and fence their DRAM writes.
Once all workers have reset the page markers, ports exchange readiness with their
neighbors and can send the next pass. Readiness and completion use separate
cumulative counters so a late reader cannot be mistaken for a ready worker.

### State and caching

| What | Where |
|---|---|
| Manifest rings (`manifest_layout(...).total_entries` x 16 B a port core) | a CB of the program (the first one, so at the CB base: the same address on every port core of every chip, which remote senders rely on). Contents need no zeroing (consumed by count). |
| Ring counters x 3 + fence ready word | `MoEBlockResources.persistent_words("sparse_dispatch_2d/ports/sems")`, 16 B apart on every port cell of every chip, zero between calls (each call returns them to zero). |
| Rows, metadata, plan, stage CBs | `2 × group × P`, `2 × group × 16`, `plan_bytes`, `3 × manifest_batch × 16`. |
| Codec CBs | Incoming pages, encoded pages, BF16 input FIFO and args on 64 non-port workers in the same arena. |
| Codec semaphores | Four program semaphores for readiness and completion, per-wave publication and their readbacks. |
| Args CB (`CB_ARGS`) | 256 B a port core: the reader's and sender's blocks of values, copied in from the DRAM args table. |

The program hash covers the resource plan key, group cap and tensor specs.
The factory derives the actual group, manifest batch and worker scratch layout on cache misses.
The hash excludes addresses. Every address in the runtime args is a tensor base (xbuf, packed storage, route, semaphore words); the blocks hold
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
- `group` is the number of rows in a reader-to-sender handoff. The supported values are 2, 4 and 8.

## Tests

`tests/ttnn/unit_tests/operations/experimental/moe_block/sparse_dispatch_2d/`:

- `test_sparse_dispatch_2d_host.py` (no device): wiring invariants, and ring table limits.
- `test_sparse_dispatch_2d.py` checks routing, single and split packets, and program-cache
  reuse after moving the arena. Exact integer rows isolate routing from rounding in BFP8 mode.

Run `scripts/run_safe_pytest.sh models/demos/deepseek_v3_d_p/tests/moe_block/test_dispatch_paths.py`
on Blackhole ring × ring meshes. The Kimi K3.1 and GLM 5.3 cases check native double rounding
and negative values that round to zero at the completion markers. They also check that
owners and destinations have identical payloads. GLM at 15,360 and 20,480 tokens covers
partial and full second passes. The final two rows check reuse of a previously written
page and a route that changes between passes. The Kimi 10,240-token case also covers
idle links, four-hop routes, untouched chips on single-hop routes and replay with changed data.
