# sparse_dispatch_2d

`ttnn.experimental.moe_block.sparse_dispatch_2d(xbuf, route, resources, *, arena=None, expert_bfp8=False) -> xbuf`

The MoE block's dispatch: each chip sends its rows along the trees selected by the route words.

## Inputs and result

Dispatch supports 2 to 32 chips. A line can have up to 16 chips because each hop count
uses four bits. A ring also needs two span bytes per destination mask. The host rejects
rings of 12 or more chips because the table alone would fill Blackhole's 8 KiB of local
memory on each port RISC.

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
and axis order. Every hop identifies the encoded suffix from the slot number. Word 1 holds the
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

The block passes `expert_bfp8=True` when the injector consumes BFP8. This moves the
injector's quantization ahead of the fabric transfer. **The BF16 buffer can change on
receiving chips.** Standalone dispatch defaults to exact BF16. Keep the default whenever
another consumer needs the original activation bits.

#### How a row fits in a tile

The sender reads consecutive values of **one token** into the native packer. A full tile
holds 1,024 values from that row. Its four faces contain 64 groups of 16 adjacent values.
Each group has its own exponent. No other token participates in the conversion.

```text
one BF16 row        [values 0..1023] [values 1024..2047] ...
one BFP8_b tile     [64 exponent bytes][1,024 sign and magnitude bytes]
receiver            unpack each piece into the same row-major BF16 slot
expert injector     gather rows by expert, then tilize for matrix multiplication
```

The native packer rounds each value to E8M6 before rounding at the group's shared exponent.
For example, with a group maximum of 1.0, 38.25/64 becomes 38.5/64 and then 39/64.
Rounding directly would produce 38/64. Matching the injector's rounding and group boundaries
allows it to repack the received values without further precision loss.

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

On Blackhole, 64 non-port workers encode a suffix of complete 64-row waves. The host checks the
worker grid, virtual coordinates and arena capacity. Ports send a raw prefix while workers encode
the first wave. Each worker increments one shared counter per wave. Every port waits for 64
arrivals before reading that wave. A shared counter keeps publication at 64 increments per
wave even on chips with eight ports. Each wave has its own counter so early arrivals for the
next wave cannot release the current one.

Without an eligible layout the same ports send raw rows throughout. On a program cache miss,
the Op debug log reports the chosen transport, wave count and any reason for raw transport. To see it,
build with `TT_METAL_ENABLE_LOGGING=ON` and run with `TT_LOGGER_LEVEL=debug TT_LOGGER_TYPES=Op`.

Only the packed pages need to stay live for forwarding. Each worker reuses up to two
BF16 input pieces, so it can read the next piece while the packer converts the current one.
Kimi uses 16 KiB per worker for these input pieces, even at nine waves. The worker buffers
fit inside the shared MoE arena. Dispatch allocates no additional DRAM activation buffer.

Incoming pages precede the owner's encoded pages in each worker's arena. The worker marks
the last word of each of four 16-byte NoC streams with `0x80808080`. The trailing bytes
are mantissas. The [packer](https://github.com/tenstorrent/tt-isa-documentation/blob/main/TensixTile/TensixCoprocessor/Packers/FormatConversion.md)
clears the sign of a zero magnitude, so a valid mantissa cannot equal `0x80`.
Once all four words have changed, the piece is ready because
[Blackhole orders each stream](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/NoC/Ordering.md).
Ports can forward from L1 while workers unpack complete rows. The last increment on each link
requests a fabric flush. After all links and workers signal, workers scan once more, drain
the queue and fence their DRAM writes.

### State and caching

| What | Where |
|---|---|
| Manifest rings (`manifest_layout(...).total_entries` x 16 B a port core) | a CB of the program (the first one, so at the CB base: the same address on every port core of every chip, which remote senders rely on). Contents need no zeroing (consumed by count). |
| Ring counters x 3 + fence ready word | `MoEBlockResources.persistent_words("sparse_dispatch_2d/ports/sems")`, 16 B apart on every port cell of every chip, zero between calls (each call returns them to zero). |
| Rows, metadata, plan, stage CBs | `2 group row_bytes`, `2 group 16`, `plan_bytes`, `3 x manifest_batch x 16`. |
| Codec CBs | Incoming pages, encoded pages, input and output FIFOs, command queue and args on 64 non-port workers in the same arena. |
| Codec semaphores | Four program semaphores for readiness and completion, per-wave publication and their readbacks. |
| Args CB (`CB_ARGS`) | 256 B a port core: the reader's and sender's blocks of values, copied in from the DRAM args table. |

The program hash covers the resource plan key, group cap, packing, expert transport choice and tensor specs.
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

- `test_sparse_dispatch_2d_host.py` (no device): wiring invariants, ring table limits and group / pack defaults.
- `test_sparse_dispatch_2d.py` checks routing, single and split packets, and program-cache
  reuse after moving the arena. Exact integer rows isolate routing from rounding in BFP8 mode.
  Standalone calls exercise arbitrary BF16 data, including NaN payloads.

Run `scripts/run_safe_pytest.sh models/demos/deepseek_v3_d_p/tests/moe_block/test_dispatch_paths.py`
on Blackhole ring × ring meshes. The Kimi K3.1 and GLM 5.3 cases check native double rounding
and negative values that round to zero at the completion markers. They also check that
the raw prefix retains its BF16 bits. The Kimi 10,240-token case
covers both counter columns, idle links, four-hop routes, untouched chips on single-hop
routes and replay with changed data. The GLM 5.3 8×4 determinism test at 5,120 tokens
compares the block output bit for bit with a warmup using raw BF16 dispatch.
