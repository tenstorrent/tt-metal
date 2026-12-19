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
- `route` `[1, 1, 1, RW * S]` uint32, per chip: a route word per own row. Up to 16 chips one word
  (`mask | order << 16 | link << 17`), beyond two (`mask`, `order | link << 1`). `order` 0 sends the row along its
  mesh row first (X), 1 along its column first (Y); `link` picks the fabric link of every hop.
- `resources`: `MoEBlockResources`. The op takes from it the mesh plan (neighbours, links, torus wrap), the port
  cores (the cells nearest their link's Ethernet core on NoC1), `plan_key()` and its persistent semaphore words (made
  at the first call).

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

Each port buffers two groups of packed rows in the shared L1 arena. At a group size
of eight, GLM uses `2 * 8 * 6528` bytes (102 KiB) per port for rows. The arena
also serves other ops, so reducing this buffer need not reduce the arena allocation.

## Program

One program for the whole mesh (merged from every chip's descriptor). Per direction (X+, X-, Y+, Y-) with a neighbour and per link, one **port core** next to the
link's Ethernet core runs two kernels:

- reader (RISCV_1, NoC0, `sparse_dispatch_2d_port_reader.cpp`): merges the port's own rows (those whose tree starts along
  its direction) with up to three input manifest rings (0: rows continuing in its direction; 1 / 2: rows turning
  into its axis that arrived moving + / -), reads each packed row from a worker slot and hands rows plus 16-byte entries to the
  sender `group` at a time.
- sender (RISCV_0, NoC1, `sparse_dispatch_2d_port_writer.cpp`): fences with the neighbour's opposite port, writes each
  row one fabric hop to the neighbour, and stages
  for the neighbour's ports the entries they need (continue / turn + / turn -), sent `manifest_batch` at a time
  with a fused write + counter increment. The block's L1 plan caps the group size at 2, 4 or 8 rows.
  Standalone dispatch can use up to 8 rows.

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

#### How a row fits in a tile

The sender reads consecutive values of **one token** into the native packer. A full tile
holds 1,024 values from that row. Its four faces contain 64 groups of 16 adjacent values.
Each group has its own exponent. No other token participates in the conversion.

```text
one BF16 row        [values 0..1023] [values 1024..2047] ...
one BFP8_b tile     [64 exponent bytes][1,024 sign and magnitude bytes]
receiver            write packed pieces into a global P-byte page
expert injector     gather rows by expert, then tilize for matrix multiplication
```

The native packer rounds each value to E8M6 before rounding at the group's shared exponent.
For example, with a group maximum of 1.0, 38.25/64 becomes 38.5/64 and then 39/64.
Rounding directly would produce 38/64. The expert reader preserves the exponent groups when assembling compute tiles.

The host, port kernels and codec workers use the same packet plan derived from the BF16
row size and fabric payload. Each piece occupies three or four tiles. A half-full last tile
sends the entire exponent section and only the two live faces. When two pieces fit in one
packet, the receiver scatters them into separate tile-aligned pages. The fabric payload
remains the model's configured size.

| Model | Values per row | Raw bytes | BFP8 bytes | Payload bytes | Packets per encoded row |
|---|---:|---:|---:|---:|---:|
| Kimi K3 and K3.1 | 3,584 | 7,168 | 3,840 | 7,232 | 1 |
| DeepSeek V4.1 Flash | 5,120 | 10,240 | 5,504 | 10,304 | 1 |
| GLM 5.3 and Mistral Large 4 stage | 6,144 | 12,288 | 6,528 | 6,208 | 2 |
| MiniMax M3 and Mistral Large 4 whole mesh | 6,144 | 12,288 | 6,528 | 12,352 | 1 |
| MiniMax M4 | 7,168 | 14,336 | 7,680 | 14,400 | 1 |

#### Overlap and completion

The host checks the worker grid, virtual coordinates and arena capacity. Each wave
covers up to 64 owner rows. All 64 workers publish readiness, including idle workers in
the last wave. Every port waits for that wave's counter before reading its packed pages.
Unsupported geometries fail at program creation.

Only the packed pages need to stay live for forwarding. Each worker reuses up to two
BF16 input pieces, so it can read the next piece while the packer converts the current one.
Kimi uses 16 KiB per worker for these input pieces, regardless of the number of waves. The worker buffers
fit inside the shared MoE arena. Forwarding reads the packed L1 pages directly.

Incoming pages precede the owner's encoded pages in each worker's arena. The worker marks
the last word of each of four 16-byte NoC streams with `0x80808080`. The trailing bytes
are mantissas. The [packer](https://github.com/tenstorrent/tt-isa-documentation/blob/main/TensixTile/TensixCoprocessor/Packers/FormatConversion.md)
clears the sign of a zero magnitude, so a valid mantissa cannot equal `0x80`.
Once all four words have changed, the piece is ready because
[Blackhole orders each stream](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/NoC/Ordering.md).
Ports can forward from L1 while workers write packed rows to DRAM. The last increment on each link
requests a fabric flush. After all links and workers signal, workers scan once more, drain
the queue and fence their DRAM writes.

### State and caching

| What | Where |
|---|---|
| Manifest rings (`manifest_layout(...).total_entries` x 16 B a port core) | a CB of the program (the first one, so at the CB base: the same address on every port core of every chip, which remote senders rely on). Contents need no zeroing (consumed by count). |
| Ring counters x 3 + fence ready word | `MoEBlockResources.persistent_words("sparse_dispatch_2d/ports/sems")`, 16 B apart on every port cell of every chip, zero between calls (each call returns them to zero). |
| Rows, metadata, plan, stage CBs | `2 × group × P`, `2 group 16`, `plan_bytes`, `3 x manifest_batch x 16`. |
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
owners and destinations have identical payloads. The Kimi 10,240-token case also covers
idle links, four-hop routes, untouched chips on single-hop routes and replay with changed data.
