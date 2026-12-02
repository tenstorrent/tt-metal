# ttnn.bringup.gather_engine (gather_engine_ttnn)

## What it does
A device-side "download manager" for a packed chunk's history / index-key sends (deepseek_v41_flash_d_p GE.1, not a
fork: a new native C++ op). Two programs, one plan each (`ttnn.bringup.gather_engine_plan`, made once):

- **engine** (kind 0): a home core and one port core a fabric direction and link (2D fabric), on the gather
  sub-device's cores. One launch walks a static piece table (a `[1, 1, P, 64]` uint32 DRAM buffer the host writes
  once a chunk, P <= 255 pieces; the model's P = 16: per piece the destination buffer, its owner-slot rows R, the group axis (0: the whole mesh, 1: a mesh
  column), the page size, pages a packet, pages a quantum, the row range, a ready-event bit, a deadline slot, a flag
  (out of band) and up to 6 entries (source buffer, [lo, hi)) with a 4-bit chip -> entry map). Each core walks from
  its own cursor (an L1 global-semaphore word that survives launches, tagged with the chunk) a quantum at a time.
  A region launch stops before a quantum when its control word says STOP (a started quantum completes), waits while
  it says BACK-OFF, and stops at a piece whose ready bit is not in the launch's mask; a drain launch sends every piece
  before `upto`, then the home core waits for the arrivals of the drained deadline slots (a mask) and takes them back.
  A quantum's send is tt/owned_gather.py's owned send (every chip sends its rows of entry seg(d) to every chip d of
  the group whose route starts in a port's direction; DRAM-bank runs of <= K pages a packet; the runs of link l the
  chunks c % L == l); the last packet of a (quantum, destination, link) carries the pages it sent as a fused atomic
  increment of d's slot counter, so receivers count pages and senders may stop between any two quanta.
- **signal** (kind 1): one core writes the control word (`gen << 2 | state`, state 0 run / 1 back-off / 2 stop) into
  every engine core of its chip, in queue order on its sub-device (after the compute step before it).

- **select** (kind 2, IX.2): the selective history fetch, one launch after a KV source's indexer top-k. W worker
  cores (32) turn the chip's top-k rows (uint32 `[1, 1, QR, KW]`, history-buffer rows `q R + l`, 0xFFFFFFFF none) into
  one request bitmap an owner (R bits) and the rank bases; the port cores (the engine's) exchange the requests (one
  packet an owner, fused +1 on its request counter); each owner reads the rows each requester named from the
  requester's segment entry (record buffers A / B, rows < h from A) and sends them ascending, 19 records a packet (one
  destination DRAM bank class a packet), into the requester's history buffer at `[me R, me R + count)`, the last
  packet with a fused count increment; the workers remap the top-k rows in place to those compact rows. The home core
  leads the phases (a go word in every core), copies the chip's own rows locally, waits for every arrival and takes
  every counter back. Outputs: the same records in the same order as a gather of the whole history (sparse attention
  reads bit-identical inputs).

Every per-call value (mode, generation, ready mask, upto, drained slots, tag, piece count, out-of-band piece; the
signal's word) is a runtime-arg slot: one program a plan, none a layout.

## Consider it instead of
`ttnn.chunk_program` kind OWNED_SEND (tt/owned_gather.OwnedSend) launched once a piece from the host, when the pieces
should be paced on the device (stop at a compute region's end, resume in the next region) instead of planned and
launched by the host.

## Options
- Placement: any core list (the plan's consts): deepseek_v41_flash_d_p uses the grid's last column (`col11`) in the
  model; `row0` (the first row, under the Ethernet row) is benched (tests/perf/test_gather_engine_ab.py).
- Quantum: per piece (`W_Q` pages; the model sizes it from GATHER_ENGINE_QUANTUM_US).
- Multicast (GS.1): per piece, `Engine.piece(..., mcast=True)` (flag F_MCAST): a whole-mesh piece whose every chip
  receives the same entry is sent by each port as its direction's branch of a 2D multicast (N / S half rings with
  E / W teeth, E / W half rows) instead of a unicast a destination. Needs a 2D torus (`Engine.mcast_ok`). Default off.
- Lookahead (GZ.1, OV-108): per region launch (launch value 8; `Engine.region(..., look=True)`): a piece whose ready
  bit is not in the mask is passed over and the next ready one in table order walked (table order stays the
  priority; a started quantum completes). Off: the walk stops at the first not-ready piece (GE.1). Each core keeps its
  quanta sent a piece in its progress page of the table buffer (pages `pbase + ci`, launch value 9; zeroed by the
  host's table write a chunk; read at a launch's start, written back at its end), so any piece may be partly sent and
  resumed later. Drains are unchanged (every piece before `upto`, whatever its ready bit).
- Device ready word (GZ.1): launch value 8 bit 1 (`Engine.region(..., dyn=True)`): before each quantum the walk ORs
  in the ready bits a device program wrote into the plan's second semaphore (sems[1], GE.1's unused cursor word) as
  `((gen & 0xFFFFFF) << 8) | bits` (a stale generation is ignored); written by a one-core signal plan on that
  semaphore (`Engine.ready_bits(bits)`, the model's `rplan`), so a piece becomes ready inside the region it is
  produced in (the model: a source's index keys after that source's decodes). When nothing is selectable the walk
  ends (it does not wait for the word).

- SELECT (IX.2): `gather_engine_plan(2, ...)` with its own consts (below); diagnostic phase skips in the high byte of
  the R value (select_common.hpp `diag_bits`; tests only, outputs then wrong; the model sends 0).

## Measured
- SELECT (IX.2), 8x4 Galaxy, 4 segments x 8 chips, 320 B records, 256 x 512 top-k a chip, ~7.5 % of the rows
  selected: R 8192 (a 1M slot's layer-2 history): 18.8k rows a chip fetched, 0.75 ms a launch back to back (0.92 ms
  host-synced) vs 2.55 ms for the engine's drain of the whole history it replaces; R 16384: 35k rows, 1.37 / 1.53 ms
  vs 4.95. Split at R 8192 (diag skips): skeleton (launch, exchange, barriers) 0.13 ms, request merge 0.14, remap
  0.02, the owners' record reads 0.26 (one 320 B read a row: issue-bound on the busiest direction's ports), the sends
  0.14. Byte-exact on every chip (tests/packed/test_selective_fetch_op.py).
- 8x4 Galaxy (blackhole), a 1M slot's history (4 segments x 8 chips, 8192 rows of 320 B an owner, 81 MB a chip
  received), drain alone: column 11 2.75 ms (29.5 GB/s a chip), row 0 2.71 ms (29.9 GB/s); the owned send it
  replaces 3.20 / 3.17 ms. Outputs bit-identical to the owned send on every chip
  (models/demos/deepseek_v41_flash_d_p/tests/packed/test_gather_engine_op.py).
- 8x4 Galaxy, a 1M single request's records (16000 rows of 320 B an owner, the whole mesh, 155 MB a chip received),
  drain alone: unicast 5.05 ms (31 MB/ms a chip), F_MCAST 2.62 ms (60 MB/ms), the serial high_bw_all_gather it
  replaces 1.13 ms (140 MB/ms); outputs bit-identical on every chip (tests/test_single_gather_op.py).
- In the model: results/GE.1_report.md and results/GS.1_report.md of deepseek_v41_flash_d_p (galaxy_8x4-full ledger).
- GZ.1 (packed, lookahead + ready word + per-consumer deadlines): every deadline drain 0.014 ms at 524k-1M, exposure
  a chunk 2.6 -> 0.7 ms at 1M, walls -1.9 to -2.7 ms at 786k-1M (results/GZ.1_report.md).

## Limits
- Every buffer a table names DRAM interleaved (one accessor config, page sizes at run time); pages multiples of 64 B,
  <= the fabric payload (6208 B at most).
- <= 64 chips, <= 6 entries a piece, <= 32 pieces a table (the walk's L1 scratch; the model allocates 16), the table
  buffer: pieces then one progress page an engine core (the model: MAXP + PROGP pages), <= 65535 quanta a piece,
  deadline slots: the plan's NSLOT (the model 12 since GZ.1), <= 32 ready bits.
- 2D fabric only (`#error` otherwise, agent rule 4).
- F_MCAST: the whole mesh (axis 0), one entry for every chip, a 2D torus on both axes; still X-link bound (24 of 31
  link crossings a byte on the E / W links of an 8x4): about half the ring all-gather's rate alone.
- No cross-chip handshake a launch: a destination buffer's previous readers must be done before any chip starts the
  next table (the model: every reader of a history / key buffer runs before its layer's MoE all-to-all).
- Every wait is bounded (SPIN polls): a hang guard, not a result.
- SELECT: R < 2^24, a request page (R bits, 64 B multiple) <= the payload (R <= 49k rows an owner at 6208 B), <= 64
  chips, the top-k rows in DRAM interleaved pages of KW x 4 B; a port's destinations are those whose route starts in
  its direction (d % L its link): on an 8x4 the busiest direction carries most destinations, so the record reads are
  issue-bound there (the next step: reads on the port core's second RISC, or worker cores reading for the ports).
  The fabric packet header pool holds 8 headers a RISC: the port uses at most 8 (one a DRAM bank class); more hang in
  `PacketHeaderPool::allocate_header` (DS41-453).

## How to call
The model's wrapper is `models/demos/deepseek_v41_flash_d_p/tt/gather_engine.py` (`Engine`: builds the plans once,
the table words, the launches). Raw calls:
```python
# load time: the plans (consts: n, C, L, NS, NW, BATCH, SPIN, TW, payload, NSLOT, home x, y, ports, port x, y ...;
# groups: per chip [peer r, peer c, link, link index] a direction and link; sem_addr: control, cursor, NSLOT slots)
plan = ttnn.bringup.gather_engine_plan(0, mesh_rows, mesh_cols, consts, groups, sem_addr)  # engine
splan = ttnn.bringup.gather_engine_plan(1, mesh_rows, mesh_cols, [sx, sy, ncores, x0, y0, ...], [], [sem_addr[0]])
# a chunk: the table (uint32 [1, 1, P + cores, 64], one 64-word page a piece, then the cores' progress pages, zero)
ttnn.copy_host_to_device_tensor(host_table, table)
# a region (inside the gather sub-device split): launch, compute ops, then STOP
# (GZ.1: 10 values: ..., oob piece, lookahead 0 / 1, the first progress page = the table's piece pages)
ttnn.bringup.gather_engine([table], plan, [0, gen, ready_mask, 0, 0, tag, n_pieces, 0xFFFFFFFF, look | 2 * dyn, P])  # REGION
rplan = ttnn.bringup.gather_engine_plan(1, mesh_rows, mesh_cols, [sx, sy, ...], [], [sem_addr[1]])
ttnn.bringup.gather_engine([table], rplan, [((gen & 0xFFFFFF) << 8) | bits])  # ready word (dyn regions)
...  # the region's compute
ttnn.bringup.gather_engine([table], splan, [(gen << 2) | 2])  # signal: ST_STOP (0 run, 1 back-off)
# a deadline: every piece before upto sent, then the slots' arrivals (bit mask) awaited
ttnn.bringup.gather_engine([table], plan, [1, gen, 0, upto, slot_mask, tag, n_pieces, 0xFFFFFFFF, 0, P])  # DRAIN
```
SELECT (IX.2; the model's wrapper `tt/selective_fetch.Select`):
```python
# consts: [N, C, L, SPIN, PAYLOAD, NS, W, RB, QR, KW, SLOTS, home x, y, ports, (x, y) x ports, (x, y) x W workers]
# sems: [requests, data, barrier, expected (home core), go (every port and worker core)]
plan = ttnn.bringup.gather_engine_plan(2, mesh_rows, mesh_cols, consts, groups, sem_addr)
# values: [gen, R | diag << 24, 2^32 // R + 1, chip -> entry map (8 words, 4 bits a chip), (A addr, B addr, h) x NS]
ttnn.bringup.gather_engine([topk_rows, history_buffer, scratch_3N_x_RB], plan, values)
```
Tests: `tests/unit/test_gather_engine.py`, `tests/unit/test_select.py`; the model's op tests
`models/demos/deepseek_v41_flash_d_p/tests/packed/test_gather_engine_op.py` (batching branch: bit-identity with the
owned send) and `models/demos/deepseek_v41_flash_d_p/tests/test_single_gather_op.py` (single-request pieces, unicast
and F_MCAST; model_bringup's unit test runs this one).

## Used by
deepseek_v41_flash_d_p (tt/gather_engine.py, tt/gather_hide.Hide under PACKED_GATHER_ENGINE=on (batching branch only);
tt/single_gather.py under SINGLE_GATHER_ENGINE=on, F_MCAST under SINGLE_GATHER_MCAST=on (both branches)); SELECT: tt/selective_fetch.py under PACKED_SELECTIVE_FETCH
(tt/gather_hide.Hide.fetch, tt/packed_glued.GluedCall._sel_rows; batching branch).
