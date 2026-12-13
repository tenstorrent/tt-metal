# moe_tail

`ttnn.experimental.moe_block.moe_tail(y_own, shared_expert, *, resources, row_blocks, active_blocks=0, w_up=None, math_fidelity=HiFi2, output=None)`

The last op of the MoE block: it brings the routed experts' combined rows back into the residual's layout
`[1, 1, S/SP, H/TP]` and adds the shared expert's output. The TP group is the mesh row.

The optional grouped schedule for whole groups of live chunks plans the latent projection with BF8
`W_up` weights. Use the primary schedule for BF16 weights. Activations and outputs remain BF16.

## What it does

In practice it is one of two fused ops, picked by the model (`resources.dims().latent_dim`):

| case | models | equivalent ops |
|---|---|---|
| all-to-all (most models) | GLM-5.3, K2.7, GLM-Flash, DSv4.1-Flash | `tilize(y_own) + shared_expert`, then a TP all-to-all (each chip keeps its `H/TP` column block of every chip's rows) |
| latent engine | Kimi-K3 and K3.1 | a TP all-gather of the latent rows, `rmsnorm(latent) @ W_up[:, this chip's H/TP columns] + shared_expert` |

Inputs: `y_own` is the combine's output - this chip's owned rows, row-major (`[S/N, H]`, or `[S/N, latent_dim]` for
the latent engine); `shared_expert` is moe_head's shared expert output (TILE). The latent engine also takes `w_up`,
made once a layer by `prepare_moe_tail_weights(latent_up, latent_norm, *, resources, dtype=bfloat8_b)` (the norm
weight folded in, laid out for the engine).

## How

One device operation (`ttnn::prim::moe_block_tail`), two program factories; one program for the whole mesh.

**All-to-all** (`TailAllToAllFactory`, `device/kernels/all_to_all/`):
- Worker cores handle up to eight tile columns of `H` each. `worker_input_reader` reads the combined rows.
  The reader or writer fetches the shared expert when present. `worker_tilize_add_compute` tilizes and adds.
  `worker_output_writer` writes the local block to the output and leaves remote blocks in L1 or DRAM staging.
- port cores (one per direction and fabric link, next to the link's Ethernet core): `port_staging_reader` reads the
  completed row from worker L1 or DRAM. `port_fabric_sender` sends it over the fabric (2D multi-hop) into
  the destination chip's output, with an arrival count the destination waits for.

For dense GLM-5.3 on a TP4 ring with two links per direction, the plan assigns six tile
columns to each of 32 workers in row order, skipping the fabric ports. Each worker keeps
up to 20 tile rows (240 KiB) in L1. If fewer than 32 cores are free, the plan uses 24 workers
with eight columns each (up to 320 KiB). Dense and padded calls cache their layouts separately.

The reader fetches the combined rows on NoC 0, keeping its 32 reads per tile row off the
fabric sender's NoC. Workers issue the first row in one burst to start the fabric early.
Later rows use two batches of 16 reads to reduce contention with incoming fabric writes.
The reader gets the starting column, shape and delay directly from runtime arguments.
The writer starts reading the shared-expert output on NoC 1 while loading its argument table.

With 32 workers, both inputs follow the same schedule for the first tile row. The first
destination on each direction starts immediately. The direct neighbor sharing a link with
the two-hop destination starts 2,100 cycles later, and local workers wait 4,200 cycles.
These offsets reduce DRAM contention on the Blackhole Galaxy. The readiness counters
enforce all dependencies regardless of timing.

Each destination has its own counter in each row's 16-byte ready slot. A port can pull a
destination's tiles from L1 when its workers finish. The two-hop destination goes first.
Each link sends eight three-tile packets per destination per row, striped over four DRAM banks.
The reader alternates two NoC transaction IDs. It publishes the first packet immediately
and then reads the next packet while the previous one lands. The second destination starts
one bank later in the link's bank order. During the ready handshake the sender expands
one route per group of eight packets and copies that header into the other seven slots
using local NoC reads. It releases slots after eight packets and overlaps
connection teardown with the last arrivals. Calls with padding metadata, no shared expert,
larger working sets or other packet layouts use the DRAM path.

**Latent engine** (`TailEngineFactory`, `device/kernels/latent_engine/`):
- Pairs of workers each project one K half. The gather ports send latent rows into L1.
  `engine_row_exchange_writer` shares them across each logical row, and
  `engine_norm_projection_compute` accumulates the squares and projection in FP32.
  `engine_dram_reader` loads W', local rows and shared-expert tiles, then writes output over NoC 0.
- The default layout uses a rectangular projection grid and four gather ports in the last column.
  The folded two-block schedule below uses first-row ports and five additional output workers.

The plans (geometry, schedules, port cores: `device/moe_tail_plan.hpp`) are built once per `MoEBlockResources`. Each
data-movement kernel's per-core args live in a per-chip DRAM table (`common/args_table.hpp`), so all chips run one
program; the tensor addresses are fixups the kernels add from their common args, which a cache hit rewrites every time
(`write_program_addresses`). Counters only count up or are re-armed by their waiters, so traced replays need no reset.

A padded forward (moe_head's `actual_start` / `actual_end` or `metadata`): the all-to-all skips the row tiles with no
real row and writes zeros to the output's padding row tiles. The latent engine computes every row of each active
block. For a chunk-aligned plan, pass both `row_blocks` and `active_blocks` from the head. Both tails limit compute and
communication to that prefix. The writer zeros the remaining output so the residual retains its packed shape.
The all-to-all tail allocates one staging buffer sized for the larger grouped block, even when the first
forward is partial. Each smaller block reuses the start of that buffer.

## Tests

- `tests/ttnn/unit_tests/operations/experimental/moe_block/test_moe_tail_lb.py` (a LoudBox, SP 2 x TP 4; GLM-5.3 and
  Kimi-K3): accuracy vs torch, determinism and traced device time.

- `tests/ttnn/unit_tests/operations/experimental/moe_block/moe_tail/test_moe_tail_loops_galaxy.py`
  compares consecutive one-block calls with a single multi-block call on an 8×4 torus.

## Selecting the Blackhole latent schedule

The head divides each split into row blocks. The tail uses the rows per TP group per block,
`split_tokens / SP / row_blocks`. For example, 2,560 tokens on 4×4 and 5,120 on 8×4
both give a single 640-row block. Always use the head's actual block count. At 10,240
tokens it can give two 1,280-row blocks on 4×4 and two 640-row blocks on 8×4.

The seven-tile layout requires a 12×10 Blackhole worker grid, SP on axis 0, TP 4, two links,
a 3,584-wide latent input, 1,792 local output columns, BFP8_B weights and the model's
7,232-byte payload. The planner checks local memory before widening any landing slot.
The block requires a torus on at least one axis for latent models.

| Rows per block | Blocks | TP ring | TP line |
|---:|---:|---|---|
| 640 | 1 | Four steps with a direct send to both ports | Four steps with staged sends |
| 640 | 3 | Three independent windows if they fit | Reuse one window |
| 640 | Other multi-block | Reuse one window | Reuse one window |
| 1,280 | 1 | Eight steps with edge workers if they fit | Same |
| 1,280 | 2 | Folded layout with two windows if they fit | Rectangular layout with one window |

Other row shapes retain the general schedule. On a TP line an endpoint has only one
neighbor and intermediate chips forward complete rows. Both the direct two-port start
and the folded relay require a ring. The all-to-all path used by nonlatent models has
its own port layout and kernels.

### Three 640-row blocks

At 7,680 tokens on a 4×4 TP ring the head supplies three four-step blocks.
One projection slot holds 56 BF16 tiles and 11 FP32 tiles (159,744 bytes).
Trading one of four slots leaves three projection slots and pays for two extra
landing windows of 57,344 bytes plus 912 bytes of counters each. The host
also checks the ports' separate staging budget.

The ports wait for the initial gate once. While the engine projects one block,
the reader fetches the next block's local rows and compute tilizes them at step one.
The writer publishes their readiness to the next window. It carries the number
of rows already published and multicast into that block, then resets both
counts before preparing the following block. Each block retains its own counters
and data until the call completes. The output layout and payload remain unchanged.

## K3.1 on the Blackhole 4×4 carve

The benchmark keeps the model's 7,232-byte fabric payload. For the 4×4 K3.1 layout with
BFP8_B weights, eight columns per K half each send seven BF16 tiles. They split the
14,336 bytes into two contiguous 7,168-byte packets. The second packet starts halfway
through the fourth tile. Staging reserves four pages per packet and the receiver stores
the bytes contiguously. Each relay direction carries 28 tiles in eight packets.

The 2,560 and 5,120-token layouts use columns 1–4, 6–8 and 10. At 10,240
tokens the columns are 0, 1, 3–6, 9 and 10. All three schedules stage
groups of three packets. The 2,560-token ports have four groups in the
staging buffer. At 5,120 the ports also use four groups in their local
landing buffer, alternating between the two buffers. Each staging group
uses 12 pages. A landing group adds two padding pages to wrap at 56 pages.
Only the engine workers receive remote writes into their landing buffers.
The port kernels save the common base address before advancing any buffer.

At 10,240 tokens the staging buffer holds eight groups. The reader releases
the first full group as soon as its reads complete. Subsequent groups use
overlapping reads. The serialized receiver diagnostic retains groups of
eight packets at this size. At 2,560 and 5,120
tokens each owner receives a flushed increment with its second packet. At 10,240
tokens the second owner in each pair signals the group and forwards readiness to
the first. Columns without a share still project and reduce
in the same order. If the larger landing slots would reduce ring depth, the host keeps
the whole-tile schedule with at most three tiles per packet and ten packets per panel.

At 5,120 and 10,240 tokens each of the eight staging groups has three
packet slots. The reader places the 7,168 data bytes at offset 1,024 in
each 8,192-byte slot. The sender initializes the route just before the
data and updates the destination and command for each packet. One NoC
write carries both header and data to the fabric. The group flush
protects both until the transfer has left L1. This changes only the
local staging layout. The ready handshake, 7,232-byte fabric payload and
remote landing offsets stay the same. The four-group path at 2,560 and
the serialized two-block diagnostic retain separate headers.

Each gather port probes the current tile row's landing counters on NoC read transaction ID 3.
Payload groups use IDs 1 and 2, so waiting on the counters leaves both groups in flight.
If a counter is still short, the reader releases its pending packets before waiting on that share.

At 10,240 tokens the forward port starts the first 28-tile panel
of the next row before sending the second panel of the current row. This
advances the first chunk consumed after the local input. The reader checks
each panel's landing counters separately. The sender uses the same order.
The backward port keeps the two panels of each row together. On the pipelined
path each relay sends two owners from each panel. For the final three
rows of block two, both relays send the three first-panel groups before
the three second-panel groups. For all other rows they alternate panels
in row order. The
forward relay takes columns 0, 1, 5 and 6. The backward relay takes 3, 4, 9 and 10.
The folded row starts later than its partner. In the second block the lower
link in each direction first relays the folded row's first two owners, using
the row-zero coordinates in its column table. The upper link skips that group.
This moves four packets per direction and changes the two links' packet
counts from 240 each to 236 and 244 in that block. Both links still check
readiness at the source. Each two-owner group stays on one link and retains
its flushed increment.
For these relay groups, the staging reader and fabric sender generate the two
7,168-byte packets per owner directly. Local sends and other layouts use the
per-column K ranges.
The serialized gather diagnostic keeps a full panel per relay. At 2,560 and 5,120 tokens both ports
keep each row together. They check local readiness once per row.

At 2,560 each relay checks two batches of rows, first pairs 0–2 and then 3–4.
For the first panel it polls column 4 on pairs 2 and 4. For the second it polls
column 10 on pairs 2 and 3. Each panel arrives on one ordered link. Its flushed
increment follows all earlier payload writes on that link, so one counter covers
the entire batch. The backward stream sends pair 4 before pair 3.

At 5,120 both incoming streams use pairs 0–4 in order, twice per chunk.
For each of the two steps the relay checks pair 2 before reading pairs 0–2
and pair 4 before reading pairs 3–4. The counter address includes the step.
The first panel uses column 4 and the second uses column 10. This reduces
the number of initial counter reads from 40 to four per relay. A counter
that is still short must be polled again.

At 10,240 the pipelined relay polls one counter per two-owner group.
The four packets of each group arrive on one link in order. The flushed
increment on the second owner covers both shares, even when the lower link
relays the folded row's first group. The reader resolves the second owner's
coordinates separately because adjacent logical owners can occupy different
physical rows. It still reads each payload from its own landing address.
This reduces the initial relay counter reads from 800 to 160 per chip
across both windows. Local input polling and the serialized gather diagnostic
keep their existing paths.

At 2,560 tokens each K half starts with a direct copy from the first two owners
of pair zero. After tilization, columns 1 and 2 each write their seven tiles to
both ports, starting with the backward port. The two disjoint shares occupy the
first 14 pages of each port's unused 28-page landing buffer. The worker translates
the logical positions in `short_ports.hpp` using its chip's firmware table.
The worker waits for both copies to complete before signaling either port.

The port sender's gate semaphore receives three independent increments. The
leader adds one to open the startup gate. Owners 1 and 2 add two and four
respectively when the copies arrive. The sender tests bit zero before the ready
handshake, waits for the corresponding owner bit before reading each share, and
clears the word after all three signals. The two packets per share use the
original destinations and notifications. A flush protects their headers before
reuse. The reader skips these four packets and publishes the first full staging
group immediately. The relay still reads all of its packets from the workers.

At 2,560 tokens the backward port sends its own five pairs in order 0, 4, 1, 2, 3.
The forward port and both relays retain their original order. Pair 4 takes the
backward neighbor before the forward neighbor, so the pair receiving the last
forward row can begin with the second backward row. Its landing slots are
0, 2, 1, 3. Output and shared expert indexing use the corresponding original
row. All other pairs keep their usual order.

On the two-block K3.1 seven-tile schedule the five worker pairs can issue
their main weight requests together after the input barrier. Pair zero prefetches the first
weight range on all lower-half workers and on the upper half of the six-tile column. The output
worker for this column needs both halves. On pair one, upper-half workers with no
initial NoC 0 input start 16 KiB of the next weight range before the zero gate.
The reader fences nonempty second-window inputs even on these workers. Each pair checks the preceding range
before multicasting its own weights. The four-step schedule waits for the
preceding multicast before issuing each weight range except for the final
range in the six-tile column.

At 2,560 tokens the six-tile column and the row reducer split each
weight range between the networks. The reader leaves a 24 KiB suffix
for the row writer before opening the startup gate. The writer begins
once its local input has arrived and the previous range is ready.
The unused column-nine arrival slot for step zero carries the size,
bank and two addresses. The writer changes the size word to one when it issues the read
and clears it after its read barrier.
The reader checks that completion and its own barrier before multicasting
the full range. No weight data is cached between calls.

At 5,120 tokens the NoC 0 readers of pair zero that have no local input reads start
8 KiB of weights before the zero gate. An empty input slot can advance while this read
is pending. Where the NoC 1 writer fills the input, its ready word still gates input
publication. The remaining pairs start up to 32 KiB of their range one multicast
early. Pair 1 starts when the weight gate opens, and pairs 2–4 wait for the flag
two ranges back. Each waits for the immediately preceding flag before issuing the
rest of its range. A NoC 0 read barrier covers both pieces before the multicast.

At all three sizes the seven-tile schedule links each NoC 0 weight multicast
to a four-byte ready flag on the same route. The sender can use
its range after its DRAM read barrier. Other workers wait for their local copy of
the flag before publishing that range. Each subsequent sender checks the preceding flag
before multicasting its own range. The five flags use
the first three steps of the unused share slots for columns 0 and 5 on the
rectangular layout or 2 and 7 on the folded layout. The reader clears those slots
before the start gate. The displaced peer receives its flag after a separate
NoC 1 unicast completes. Full-width rows link each share to its arrival word.

On the 4×4 K3.1 seven-tile schedule, pairs zero and one start reading
their first local tile row while their per-core argument tables are in flight.
The common runtime arguments give the current input address. Each logical
worker coordinate and the transport mask identify its local share, including
the shifted lower half and the folded top row in the two-block layout.
Both data movers use transaction ID 3 for the argument table and ID 1
for the first local input. Waiting for the table leaves those input reads
in flight. Each side still waits for its own input before publication.
The reader reserves the first, initially empty input slot before advancing
the buffer. All other pairs keep the usual read schedule.

At 2,560 tokens only the ten row reducers initialize and wait for the all-ones tile.
The reader gets the same reducer assignment as compute. The other 100 workers can
start reading their inputs sooner. Longer calls retain the original fill timing because
skipping those fills gave no repeatable improvement in the isolated measurements.

The first fabric panel spans logical columns 0 through 4. The writer can
expose a different number of contiguous K tiles to local compute. At 2,560
tokens, workers in columns 5–7 need the first 31, 36 and 41 tiles respectively
to square their inputs. Their writers wait for six owners through column 7,
publish 42 tiles and then publish the remaining 14. Projection pauses at
tile 42 if the last two owners have yet to arrive. Other columns publish
28 tiles at a time. The reduction keeps its original split and FP32 addition order.

In the six-tile output column at 2,560 tokens, pair 3 signals pair 4 just
before its weight multicast in each half. This lets pair 4 fetch its own
weights while the previous range is in flight. It still waits for pair 3's
weight flag before multicasting. The read signal reuses the step 3 column 0
arrival word, cleared by the zero gate. Column 0 has no transport owner and
the five weight flags occupy unused words in steps 0 through 2.

Projection uses `matmul_block_k` for consecutive K tiles, with the row MOP on Blackhole.
The first projection splits each run at weight arrival boundaries. Workers that start on
the first panel also split at the panel boundary. Later steps reuse the resident weights.
This preserves K order. The row sum has its own fidelity settings.

At 2,560 tokens the seven-tile schedule has four steps. The reducer
publishes its local squares and starts projection as the other columns send theirs.
For the first three steps it finishes both panels before reducing the row.
On Blackhole with full DEST synchronization and no matmul throttle, the last
step projects 14 K tiles before the row sum. The five partial outputs stay in
DEST tiles 0–4 while tile 5 holds the sum. The packer returns the same bank
without clearing it after packing the sum. Projection resumes at K tile 14
in the original order and the normal release clears the bank. Other configurations
retain the full projection before reduction on all four steps.
The writer publishes both panels before waiting for the row sum.

On that same Blackhole configuration the last step in columns 8–10
needs the second panel for the local squares. While it arrives, these
workers project the first 20 K tiles into DEST tiles 0–4. They use
tiles 5–7 for the five squares, pack the local sum without clearing
the partials and resume projection at K tile 20. Columns 5–7 still
start the squares when 42 input tiles are available.

The eight-step schedule with edge workers reduces before projection on
the first step while weights are arriving. On steps 1–7 it projects 24 K
tiles from the first panel before reducing the row. As on the four-step
path, the row sum uses DEST tile 5 and the five partials stay in tiles 0–4.
This overlap requires Blackhole with full DEST synchronization and no
matmul throttle. The other eight-step and two-block schedules reduce
before projection.

On the final step of the two-block 10,240-token pipeline, each worker
publishes 28, then 21, then 7 K tiles per half. Columns 0–4 can start
projecting at 28 and continue to K tile 49 before waiting for the last
seven. Columns 5–8 can square after 49 tiles. Columns 9–10 need all 56.
Publication follows the last complete owner in each range, at columns
4, 9 and 10. The last two owners share a fabric notification, but their
row multicasts finish separately. The worker keeps its FP32 partials
in DEST and preserves K order. The schedule uses the existing ring slots.

On the final step at 5,120 tokens, columns 5–8 get 28, 21 and 7 tiles
from the writer. They project 14 K tiles early, square after seven owners
have supplied 49 tiles, then resume projection at tile 14. They wait for
the remaining seven tiles at K tile 49. Columns 9 and 10 project 24 tiles
early and need all 56 for their squares. Both groups retain five FP32
partials in DEST tiles 0–4. They square three inputs into tile 5, then
reuse tiles 6 and 7 for the last two inputs. The packer publishes the
local sum without clearing the partials. Both accumulations keep their
original order.
This path requires the same Blackhole, full DEST and throttle settings as
the reducer overlap above. There is no additional L1 buffer.

At 10,240 tokens each nondelegated five-tile projection splits into two contiguous
ranges of two and three tiles. The packer writes the partner range first,
then the local range. It finishes both ranges before releasing DEST and
publishing the two circular buffers. The six-tile column and the delegated
steps of the reducer still send their full projection to the output workers.
The diagnostic and single-block schedules keep the original packing order.

A single worker per row reduces the FP32 squares in column order. On the seven-tile schedule it
packs its local partial directly into the row slot and signals the writer through `CB_MY_SQUARES`.
The other ten workers send one tile each. The writer waits for the local pack and all ten remote
arrivals before exposing the row to compute. The packer indexes from its fixed base while the writer
alone advances the row buffer. The reducer configures its matmul during the wait. The reducer packs the result into
the reserved sum slot and signals the writer through the same buffer. The writer distributes
the result to the other ten workers. Other schedules keep the original loopback transfers.
With one K3.1 block, the reducer distributes the result by a single row multicast.
The ready word follows on the same multicast channel and excludes the reducer to keep its arrival counter
intact. With two blocks, separate writes keep the next row multicast moving. Both layouts deliver
22 tiles per step in each row including local copies. The earlier all-to-all exchange delivered 121.
The usual partner exchange sends just the projection tiles the partner finishes and the sum tile.

With seven-tile transport and eight steps per block, each pair processes the
first row tile from each neighbor before the second from either neighbor. In
compute order, the landing slots are 0, 1, 2, 4, 3, 5, 6 and 7. The fabric
still writes landing slots in the original layout. The row writer uses the
same slot for its arrival check and its input data. The shared expert reads
and final writes, including those on output helpers, follow that slot back to
the original row. Ring buffers, exchange slots and output ownership advance
in compute order. Whole-tile transport keeps its original order.

The ordinary five-tile columns split output work between the two K halves. By default the upper half
finishes tiles 0 through 2 and the lower half finishes tiles 3 and 4. With the seven-tile transport
and reader exchange, the lower half takes tile 2 on even steps in a four-step block and odd steps in
an eight-step block, counting from zero. Two columns in the pipelined two-block layout
give the lower half two additional turns per block. Column 1 adds steps 0 and 4, and
column 10 adds steps 2 and 6. Both halves still project all five tiles. The partials sent
to the peer and the shared expert reads follow the same split. Each half writes only its own
contiguous range of the original output row.

The finished, shared expert and output buffers each use two fixed slots of three pages on this
schedule. Only two pages are valid when a half finishes two tiles. The previous step's output uses
its own tile count, even after the current step has projected a different number. The six-tile
column and the output helpers keep their original split. The serialized two-block diagnostic also
keeps the original split.

The reduction multiplies each partial by an all-ones tile in SrcA. On the Blackhole K3.1 panel
path with the unthrottled row MOP, only HiFi4 phases 0 and 2 contribute. Phases 1 and 3 multiply by
the low mantissa bits of 1.0, which are zero. The reducer issues two phases with a fidelity increment
of two. This retains both parts of the SrcB mantissa in the original order. The next projection
initializes its own address modes. The fallback uses the full HiFi4 loop. Projection fidelity stays
at the configured value.

All 32 columns of a row have the same scale. The SFPU evaluates the scale on the left faces and
applies it to both faces of each half-row. Receipt of every column's squares for step `g` also establishes that
the preceding step's input and squares are no longer in use. The reducer's reply carries that information to
the rest of the row. Each worker
has also consumed the sum for step `g-2` before sending its squares for step `g`, so the reducer can safely
reuse the double-buffered sum slot. The next input step must fit alongside the current one for this to work.

At 2,560 tokens each pair has one local tile row on the seven-tile schedule.
Both networks read parts of that row into `CB_OWN_ROWS`. They rotate the starting
row by the pair and the share number. In the first 28-tile panel NoC 0 reads
the first six rows of this rotation and NoC 1 reads the remaining 26. The
second panel reverses the counts. All NoC 1 reads and the NoC 0 reads on pairs
zero and one start before the gate. Other NoC 0 reads start after the counters clear.
At 5,120 and 10,240 tokens NoC 1 reads whole shares starting at tile 28 or
later within each 56-tile K half of the first block. On the pipelined 10,240-token
path it also reads tiles 0–27 on pair zero. This leaves NoC 0 free for the first
weight range on this pair. Both networks keep their original barriers.

The writer waits for the gate to confirm the ready word is clear. It then
waits for its NoC 1 reads before setting that word. Only the reader advances
the buffer, after both the NoC 0 barrier and any required NoC 1 signal.
The reader handles every local share for later blocks.

On the Blackhole K3.1 panel schedule with four or eight steps per block, the DRAM reader
also owns both partner exchange buffers. The row writer publishes the partner coordinates
and a cumulative sum count in two spare words of the block's window. This lets the writer
advance to the next input without waiting for the current projection or the partner's reply.
The reader sends the partials and sum on NoC 0. It waits for the write barrier before
signaling the partner, retiring the send pages and exposing the peer's result to compute.
Compute cannot pop the sum until the peer result is visible, so the double buffer protects
the reader's source. The preceding partner wait also confirms that the peer has produced
step `g-1` and consumed at least through `g-3` before step `g` can reuse the receive slot.
Each block has a separate window of counters. The six-tile column on the two-block path
continues to send its entire projection to a dedicated output worker.

At 2,560 tokens on the split-input schedule, the reader waits for each of the
first three projection packs before reading that step's shared-expert tiles.
The first pack requires all five local weight ranges. Waiting until then keeps
these residual reads out of the worker's weight transfer. The reader still
waits for the row sum before sending the packed tiles to its partner. Compute
uses residual `g` after projecting `g+1`, so the read can overlap that next
projection. The final read stays early because no further projection follows.
Each send buffer is waited on once and popped only after the write barrier.

The DRAM reader queues the shared-expert tiles for step `g` before it drains output `g-1`. The residual
buffer holds at least two steps. Keeping both DRAM streams on NoC 0 leaves NoC 1 available for the row
exchange and the fabric senders. The reader waits for writes to leave L1 before releasing their source
tiles and waits for DRAM acknowledgments before finishing the block.
On the pipelined 10,240-token path, the reader rotates the unicast virtual channel
for output writes by step. Each step writes a distinct row of the tensor. The
block barrier covers all four channels. Partner exchanges keep their original channel.

For a single block the writer limits row multicast to two outstanding steps to reduce contention with the ports.
With two eight-step blocks and enough L1, the program trades one ring slot for a second set of landing slots and
arrival words. Each address is written for only one block. The second block's local shares can be sent while the
first block is still projecting. Other layouts reuse one window behind the block gate.

On the four-step and two-block K3.1 paths, each writer can multicast steps 0 and 1 at startup.
Once it has published both panels of step `g`, it can send `g+1` while it waits for the local
squares. At 2,560 tokens this overlaps multicast with the reducer's projection. At 10,240
tokens it also paces transfers through the block boundary. The single-block eight-step path
waits for the row sum before advancing. Early publication requires at least three ring slots.
The oldest slot that `g+1` could reuse last held `g-2` or an earlier step. The row sum for
`g-1` already confirms that every column has released that input. The sum and partner
exchange buffers retain their own synchronization.

### Single-block port placement

On the seven-tile K3.1 path at 2,560 and 5,120 tokens, the upper K half uses
columns 0–10 in rows 0–4 and the lower half uses columns 1–11 in rows 5–9.
Both halves retain contiguous rows and weight columns. Each gate reaches
both rectangles. The four ports use the following logical coordinates.

| Tokens | Forward 0 | Forward 1 | Backward 0 | Backward 1 |
|---:|---:|---:|---:|---:|
| 2,560 | (11,0) | (0,9) | (0,5) | (11,2) |
| 5,120 | (11,0) | (0,8) | (0,5) | (11,2) |

### Output workers at 5,120 tokens

The eight-step rectangular K3.1 engine moves the six outputs of column zero
to five otherwise unused workers. Pairs 0 through 4 use (0, 6), (11, 1), (0, 7), (11, 3), (0, 9)
respectively. The four ports and both multicast rectangles stay in place.
Each helper receives six FP32 partials and the sum from each K half,
combines the halves and adds the shared expert in two groups of three.
Each step has a separate 14-page slot. Both halves signal arrival only
after their writes have completed. The input order swaps steps 3 and 4,
so the helper applies that same permutation to the residual and output.
Column four still reduces the row and finishes its own outputs.
The four-step schedule keeps all output processing on the engine.

With seven-tile owners the first four columns need 6, 11, 16 and 21 input tiles
respectively to square their K ranges. The row writer publishes 7, 14, 21 and 21 tiles
to these workers as soon as their owners have arrived. Each starts its local squares
and projects the published prefix, still waiting for the corresponding weight ranges.
It waits for the remainder of the first 28 tiles before continuing and for the full
56 tiles at the original panel boundary. All columns keep their original K order.

### Two-block placement and output workers

The specialized path requires a 12×10 Blackhole grid, a non-transposed mesh with a four-chip TP ring,
two blocks of 1,280 rows, K=3,584, 1,792 local output columns,
BFP8_B weights, two links and the 7,232-byte payload. It also checks L1 space and ring depth.
Single-block calls use the layouts above.

Each chip selects four distinct workers from logical x=0,1,2,3,11 in the first row. The host
minimizes the longest directed NoC1 distance from a worker to its forwarding Ethernet core,
then the sum of distances and the sum of squares. The placement comes from the actual chip
and its two neighbors. An unused port in the mesh-wide set takes part in the gates.

All 110 projection workers remain active. Logical row zero runs down column 11, with the
last two workers at (4,0) and (5,0). On the seven-tile schedule each sender writes six tiles
to column 10 and then column 9. It multicasts the complete share and its ready flag to columns
0–8 on the same route. It then writes the seventh tile to each of columns 10 and 9 and waits
for both transfers before signaling those two workers. The regular upper rows forward an
extra copy of their W' range to the displaced peer.

The early weight reads overlap the start gate. In the first block on the seven-tile path,
pair zero reads two local tile rows on NoC 1 with transaction IDs 1 and 2. The writer waits
for each read group separately and signals slots 3 and 4 of the share words in order.
The reader can publish the first row for tilization while the second read is outstanding.
The other pairs keep one signal. The NoC 0 weight barrier precedes multicast independently
of these signals. Multicasts still follow the original K order.

For outputs of two tiles on this schedule, the partner sum in DEST tile 4 has been consumed
once the mean is available. Tiles 3 and 4 can then hold the two shared-expert tiles beside
the local and partner projections. The SFPU scales each sum and adds the shared expert in
one pass. A separate FP32 multiply preserves rounding before the addition. Three-tile groups
and the single-block schedules keep separate passes.

Column zero projects six tiles. On the seven-tile transport schedule column seven
reduces the row squares and projects five tiles. It has no activation share to send.
Each pair uses one output worker at (6 + pair, 0) to finish those two columns in
order. The remaining columns use the ordinary partner exchange. Without the
seven-tile transport, column zero retains the reduction and uses the helper alone.

Each helper has 16 slots. Each K half owns seven FP32 pages in a slot, up to six
partials and a sum. Each producer signals its own arrival counter only after its
writes complete. A helper using two columns fills all 16 slots in block zero. It
returns a credit to both producers of a column after reserving the slot again,
which requires compute to have finished with it. No extra landing space is needed.

On the final step, column seven finishes locally while the helper drains column zero.
Its reader still owns the sum buffer. It copies the local sum into the second half
of an otherwise empty peer buffer so compute receives both sums together.
The output workers retain three-page slots even for the last two tiles of the
five-tile column. Only valid pages are read, normalized and written to DRAM.

At 5,120 and 10,240 tokens, Blackhole workers that project five tiles and
finish their own outputs can overlap the next two operations. After math
commits a projection, the packer reads DEST slots 0–4. The unpacker can
load the preceding step's two or three partner partials into slots 5–7
as soon as they arrive. The packer releases the projection without
clearing DEST. Math waits for that release before reusing slots 0–4.
Every output operand overwrites its slot before use, and the output pack
restores the normal clear. The first projection, delegated outputs, the
final output drain and the four-step layout use the original handoff.

On the seven-tile schedule, normalization uses the same FP32 unpack configuration for
the sums and both projection halves. The first SFPU pass stores the mean square in
FP32 before adding epsilon. The next pass evaluates the guarded reciprocal square root
once per four-row group. Adjacent Blackhole SFPU vectors hold even and odd columns
of those same rows. Since the all-ones reduction repeats the sum across the row,
both vectors in both faces can use the same scale. A final pass adds
the shared expert values across the output tiles. The five extra output workers use the
same arithmetic at 10,240 tokens. The projection fidelity and accumulation order are unchanged.

Projection workers keep the FP32 pack format from the square pass through the
projection. When a local output slot is available, the packer switches to
BF16 before waiting for the output arithmetic. This overlaps the format
change with normalization and residual addition. Starting at step two,
workers that finish their own outputs also
reuse the BF16 tile-copy setup left by the shared expert read. Workers that
delegate output still initialize the copy at every step.

On the Blackhole K3.1 seven-tile schedules, the local square calculation
uses `SFPLOADMACRO` to load a BF16 value into an FP32 vector register
and schedule its multiply-add on the next cycle. Two independent vector
sums alternate, keeping two cycles between dependent operations and
preserving the K order within each sum. This applies to complete groups
of five or six tiles. The split three-plus-two square calculation keeps
its original arithmetic.

The projection workers also pair
the normalized result load with a scheduled addition of the shared
expert and a store to the original slot. The two register pairs alternate
across the full face. Three final SFPU no-ops drain outstanding stores.
Builds
with `DISABLE_SFPLOADMACRO` use the original SFPU loops.

At 2,560 and 10,240 tokens the projection workers also schedule
the scaling of two or three outputs. Each group of four rows uses one
reciprocal square root computed from the FP32 mean and epsilon.
The math thread loads this scale into L6. Three register pairs
rotate through the two partials, the sum and the scaled result.
A local load schedules its partner addition two SFPU instructions
later. The multiply follows after two more instructions and the
store after another two. Both delay counters advance on issued SFPU
instructions so an issue gap cannot move the store ahead of the
multiply. The residual addition still follows the rounded product.
The grouped two-output case at 10,240 now uses the same two passes
as the three-output case. The fallback keeps its combined pass.

Dedicated output workers at 5,120 and 10,240 prepare their BF16
packer before math begins and use the same scheduled residual
addition as the projection workers. With full DEST synchronization
on Blackhole, both halves finish the same rows. The first half
computes the reciprocal square root from the two FP32 sums and
retains it in tile 0 while packing tiles 1–3. The packer returns
the same bank without clearing it. The second half reuses tile 0
and releases the bank normally. Only the first half reads the sums.
Both halves keep their own projection and shared expert values.
Each helper reads both halves of the shared expert before one
read barrier. It publishes six pages, with padding for the five-tile
group. The two consumers still process three pages at a time.

### Timing the isolated tail

From the repository root in the release environment, run the following command on the high-power Galaxy.

```bash
tests=models/demos/deepseek_v3_d_p/tests
MOE_TAIL_RUNS=21 "$tests/run_subtorus_4x4_tests.sh" --expect 3 -s "$tests/perf/benchmark_moe_tail.py"
```

The benchmark uses seeded synthetic BF16 inputs, the model's packed weights and the physical block counts 1, 1, 2.
It compares eager and traced results across all 16 chips and prints one `TAIL_RESULT` JSON record per size.
Compare the SHA-256 values across builds to catch numerical changes. Each latency sample uses the slowest chip in
one traced replay. The mesh barrier is excluded. The performance thresholds are reported separately from correctness.

To measure the GLM-5.3 all-to-all on the same carve, run

```bash
MOE_TAIL_MODEL=glm53 MOE_TAIL_RUNS=301 "$tests/run_subtorus_4x4_tests.sh" --expect 4 -s "$tests/perf/benchmark_moe_tail.py"
```

The GLM cases use 2,560, 5,120, 7,680 and 10,240 tokens in 1, 1, 3 and 2 row blocks.
Each compares the dense eager and traced results with the DRAM path using all-live metadata.
For T tokens, a chip owns B = (T / 16) × 6,144 × 2 bytes. One quarter stays local and the
other three travel 1, 1 and 2 hops. With balanced routes and four outgoing 25 GB/s links,
the ideal fabric time is B / 100,000 µs when B is expressed in bytes. This excludes protocol
overhead. DRAM traffic drops from 4.5 B to 3 B by avoiding the write and read of the remote ¾ B.

For a receiver-side measurement with the local rows and weights already in L1, run this in a new process.

```bash
tests=models/demos/deepseek_v3_d_p/tests
profiler_dir=$(mktemp -d)
mkdir -p "$profiler_dir/.logs"
TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=64 \
TT_METAL_PROFILER_DIR="$profiler_dir" MOE_TAIL_GATHER=1 MOE_TAIL_RUNS=5 \
    "$tests/run_subtorus_4x4_tests.sh" --expect 3 -s "$tests/perf/benchmark_moe_tail.py"
```

A temporary copy of the kernels delays row multicast and measures `TL-GATHER` from port release until all local
receivers have counted in. This includes the ready handshake, staging reads, fabric relays and receiver notifications.
The two windows are serialized for this diagnostic. The benchmark sums their times on each chip before taking the
maximum. These intervals overlap projection in the production schedule, so subtracting them from ordinary timings
would give a misleading compute estimate.

For `T` tokens, each chip receives three remote BF16 shards of shape `[T/16, 3584]`. Four directed links at
25 GB/s give a link-only lower bound of `0.01344 × T` microseconds. The median budget is 1.25× that bound and the
p90 budget is 1.35×. Passing this isolated check alone does not establish full-block performance.

| Tokens | Link SOL (µs) | Median limit (µs) | p90 limit (µs) |
|---:|---:|---:|---:|
| 2,560 | 34.41 | 43.01 | 46.45 |
| 5,120 | 68.81 | 86.02 | 92.90 |
| 10,240 | 137.63 | 172.03 | 185.79 |
