# Matmul + DRAM Prefetcher Design

This document describes the contract between the gather-in0 matmul receiver
and the two DRAM prefetcher implementations that feed it: the worker-core
prefetcher (`ttnn.dram_prefetcher`) and the Tensor prefetcher
(`ttnn.experimental.start_tensor_prefetcher`). It exists so that a future maintainer
touching either side can read one file and learn what is invariant across the
two paths, without having to reverse-engineer the kernels.

If you change the kernel structure or the per-tensor RTA layout in either
prefetcher — or the receiver matmul's wait/pop contract — update this doc in
the same commit. The Tensor prefetcher includes a sync-check pass
specifically to catch such drift.

## 1. Overview

The prefetcher streams weight tensors (and similarly-shaped activation
helpers) from DRAM into a ring of worker cores running a gather-in0 matmul.
The matmul kernel reads its in0 (activations) from L1 and its in1 (weights)
from a remote buffer the prefetcher fills -- a global circular buffer (GCB) for
the worker-core prefetcher, DRAM-sender PrefetcherPipes for the Tensor
prefetcher. The prefetcher's job is to keep it full so the matmul never stalls
on a DRAM read.

Two prefetcher variants exist:

- **Worker-core** (`ttnn.dram_prefetcher`, `ttnn/cpp/ttnn/operations/prefetcher/`):
  runs a pair of kernels (BRISC reader + NCRISC writer) on a worker tile next
  to each DRAM bank, with a triple-buffered local CB sitting in worker L1.
  Most flexible (handles heterogeneous shapes/dtypes per launch), and has
  ~1.5 MB of worker L1 to play with for the local CB.
- **DRAM-core** (`ttnn.experimental.start_tensor_prefetcher`, `tt_metal/distributed/`):
  runs a single kernel on a DRISC core (i.e. on the DRAM core itself), doing
  GDDR DMA and NoC push from the same RISC. Closer to the GDDR controller and
  can run at higher throughput on production shapes, but its DRISC L1 working
  region is only ~70 KB total, which constrains the staging strategy.

The worker-core prefetcher feeds the legacy gather-in0 receiver:
`bmm_large_block_zm_fused_bias_activation_gathered.cpp` (compute) +
`reader_bmm_tile_layout_in1_ring_all_gather.cpp` (in1 reader). The Tensor
prefetcher feeds the Metal 2.0 mcast-in0 and gather-in0 bodies over
PrefetcherPipes (§6). Either way a receiver sees the same per-block byte layout.

Production usage on Llama-3.1-8B (single Blackhole, ring=64): the DRAM-core
path covers FF1, QKV, and O matmuls; FF2 (K=14336) uses a separate
DRAM-sharded matmul without a prefetcher.

## 2. The ring

Each tensor is *width-sharded* across `num_senders` DRAM banks, then each bank
fans out to `num_receivers_per_sender` worker-core matmul receivers in a
ring. The ring size `ring_size = num_senders * num_receivers_per_sender` is
fixed for the launch.

```
senders (DRAM banks, num_senders=S):
  +---+---+---+---+---+---+---+---+
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |     each holds N/S cols of every K-row
  +---+---+---+---+---+---+---+---+
     |       |       |       |
     v       v       v       v        (each bank pushes its cols to its receivers)
receivers (worker cores, ring_size = S * recv_per_sender):
  [r0][r1][r2]...[r_{ring-1}]         each gets one page per block per layer
                                       per tensor
```

The round-robin gather itself happens inside the matmul (the gather-in0 reader
walks the ring), not in the sender→receiver transfer.

For the worker-core prefetcher each sender has its own GCB sender interface and
each receiver its own GCB receiver interface; the GCB topology (which senders
feed which receivers) is fixed at GCB creation time and visible via
`GlobalCircularBuffer::sender_receiver_core_mapping()`. For the Tensor
prefetcher each DRAM sender core drives one PrefetcherPipe, whose receivers are
fixed when `CreatePrefetcherPipesForTensorPrefetcher` carves it and visible via
`GetPrefetcherPipeSenderReceiverMapping()`.

## 3. What is a "block"

A **block** is one of the `num_blocks = ring_size` K-stripes the tensor's K
dimension is split into (each `k_block_w_tiles` tile-rows tall). A block spans
all of this DRAM core's columns, so it carries data for every receiver this
core feeds. Each receiver's portion of a block is its
`k_block_w_tiles × n_per_recv_tiles` tile region — `block_height_in_tiles`
K-rows, each `coalesced_num_pages` tensor pages wide, so a receiver generally
gets more than one tensor page per block. The GCB or pipe carries that whole
portion as a single fifo page (pipe entry), and each receiver is sent
`num_blocks` of them per layer per tensor (one per block).

```
Tensor (K rows x N cols), tiled (each cell = 32x32 tiles):

        N-cols, sharded across S DRAM banks
        <------ n_per_bank tiles per bank ------>
        +-----------+-----------+-----------+...
k_tiles |  bank 0   |  bank 1   |  bank 2   |   <- K-row 0
rows    |           |           |           |
        +-----------+-----------+-----------+
        |           |           |           |   <- K-row 1
        +-----------+-----------+-----------+
        ...        (k_tiles K-rows total)

Split K into ring_size strips:
        K-block 0:  rows 0  .. kw-1
        K-block 1:  rows kw .. 2kw-1
        ...        (kw = k_tiles / ring_size = "k_block_w_tiles")

One block (e.g. K-stripe blk, bank b):
        +-----------+
        | kw x n/S  |   <- sender b's kw x n_per_bank stripe; split across
        +-----------+      its receivers (each gets a kw x n_per_recv slice),
                           once per layer per tensor
```

Definitions:

- `k_tiles = K / TILE_HEIGHT` (32).
- `n_per_bank_tiles = (N / num_senders) / TILE_WIDTH`.
- `k_block_w_tiles = k_tiles / num_blocks` (K-rows per block).
- `block_height_in_tiles = k_block_w_tiles` (synonym used by the worker-core
  factory and the receiver matmul).
- `n_per_recv_tiles = n_per_bank_tiles / num_receivers_per_sender`.
- `tile_bytes = tt::tile_size(dtype)` — e.g. 2048 for bf16, 1088 for bf8_b.
- `coalesced_page_size = n_per_recv_tiles * tile_bytes` (bytes per K-row per
  receiver). With multi-tile receivers, `coalesced_num_pages` splits this
  width further; for ring=64 production shapes it's 1.

The on-receiver layout of one block is `block_height_in_tiles` contiguous
K-rows, each `coalesced_num_pages * coalesced_page_size` bytes wide.

### Per-block source tiles

For block index `blk` (in `[0, num_blocks)`) pushed by sender bank `b` to its
receiver with local index `r` (in `[0, num_receivers_per_sender)`), the page
bytes correspond to the global-tensor tile range

- K-rows: `[blk * k_block_w_tiles, (blk + 1) * k_block_w_tiles)`
- N-cols: `[b * n_per_bank_tiles + r * n_per_recv_tiles, b * n_per_bank_tiles + (r + 1) * n_per_recv_tiles)`

laid out K-row-major: row `h` of the receiver page contains tiles
`(blk * k_block_w_tiles + h, b * n_per_bank_tiles + r * n_per_recv_tiles + n)`
for `n` in `[0, n_per_recv_tiles)`, contiguous in K-row order.

This holds verbatim for both prefetcher variants and across the fit-ladder
sub-band/M-chunk paths — the receiver's per-block byte layout is
sub-band/chunk-order invariant (see §6 for how the DRAM-core path splits a
block into sub-bands/chunks). The
PrefetcherPipe validator
(`tests/tt_metal/tt_metal/test_kernels/misc/prefetcher_pipe_validator_receiver.cpp`)
relies on this mapping to derive expected bytes from the source tensor via
`TensorAccessor`.

## 4. The receiver matmul contract

This section is the worker-core prefetcher's consumer; the Tensor prefetcher's
pipe consumers (§6) keep the same per-receiver page contract. The receiver
matmul reader is
`ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/reader_bmm_tile_layout_in1_ring_all_gather.cpp`.
Its in1 input arrives via the GCB:

```c++
constexpr uint32_t num_blocks = get_compile_time_arg_val(5);   // = ring_size

for (uint32_t b = 0; b < batch; ++b) {
  experimental::remote_cb_wait_front(remote_cb_id, num_blocks);   // wait for ring_size pages
  /* iterate ring positions, multiply, accumulate */
  experimental::remote_cb_pop_front(remote_cb_id, num_blocks);
}
```

So **the prefetcher must push exactly `num_blocks = ring_size` pages per
receiver per layer per tensor**, each page being the on-receiver block layout
described in §3. The receiver doesn't care how those bytes were assembled —
multiple NoC writes from the prefetcher are fine, as long as:

- the page bytes are contiguous in the GCB slot before the receiver wakes up;
- `pages_sent` is bumped exactly once per page per receiver, by
  `fifo_page_size / REMOTE_CIRCULAR_BUFFER_ALIGNED_PAGE_SIZE`.

`fifo_page_size` (the receiver's notion of one page) is set by the sender via
`experimental::resize_remote_sender_cb_interface(...)` and equals
`block_height_in_tiles * coalesced_num_pages * coalesced_page_size`.

## 5. Worker-core prefetcher

### Architecture

```
For each DRAM bank b in [0, num_senders):
  one worker core, two kernels:
    BRISC  -> reader_dram.cpp        (DRAM -> reader_cb local CB)
    NCRISC -> writer_l1.cpp          (reader_cb -> GCB remote write)
  reader_cb sits in worker L1, triple-buffered (3 x max_block_size).
```

The reader does page-sized NoC reads from DRAM and pushes to the local
reader_cb. The writer waits on reader_cb, reserves one remote-CB page on every
receiver, then issues `remote_cb_push_back_and_write_pages` which does the
multi-receiver multi-row contiguous write + the `pages_sent` increment in one
call.

### Per-tensor derivations (program factory)

`ttnn/cpp/ttnn/operations/prefetcher/prefetcher/device/dram_prefetcher_program_factory.cpp`:

- `num_blocks = num_readers * num_receivers_per_reader` (= ring_size).
- Per tensor, `t`:
  - `height_in_tiles = round_up(shard[0] / TILE_H, num_blocks)` — round-up
    handles tensors whose K doesn't divide ring_size; no FATAL.
  - `tensor_block_num_tiles[t] = height_in_tiles * width_in_tiles / num_blocks`.
  - `tensor_tile_size[t] = tile_size(dtype[t])`.
  - `(page_size[t], block_num_pages[t]) = get_max_page_size_and_num_pages(8192,
    block_num_tiles[t], tile_size[t])` — picks the largest `page_size <= 8 KB`
    that's a multiple of `tile_size` and divides `block_num_tiles * tile_size`.
  - `(coalesced_page_size[t], coalesced_num_pages[t]) =
    get_max_page_size_and_num_pages(8192, width_in_tiles / num_receivers,
    tile_size[t])`.
  - `block_height_in_tiles[t] = height_in_tiles / num_blocks`.

These per-tensor values flow through RTAs to the reader and writer kernels;
the compile-time CB sizing uses worst-case across all tensors
(`max_block_tiles`, `max_tile_size`). The reader CB is sized
`max_block_size_per_reader_core * 3` for triple-buffering.

### Why it handles arbitrary shapes / dtypes

Everything that varies per tensor is per-tensor in the RTAs: page size, num
pages, coalesced page size, num coalesced pages per row, num rows, tile size.
Heterogeneous tensors in one launch each get their own values. The only
cross-tensor invariant is `num_blocks` (= ring_size), enforced because it's a
single compile-time arg.

### Why staging budget isn't a problem

Worker L1 has ~1.5 MB of CB space, so even a `3 * max_block_size` reader CB
fits comfortably for production shapes.

### Delivering into PrefetcherPipes

`ttnn.dram_prefetcher(..., prefetcher_pipes=pipes)` delivers into worker-sender
PrefetcherPipes instead of the GCB. A Program binds a pipe only through a
ProgramSpec, and a GCB and a pipe cannot share a Program, so this path is a
second program factory (`DramPrefetcherPipeSpecFactory`, a Metal 2.0 spec
factory) beside the GCB's descriptor factory; the geometry above is shared.

- Senders: the pipes' sender cores are the reader cores. In the order given,
  the i-th pipe's sender reads DRAM bank i, as the GCB path's i-th sender in
  `sender_receiver_core_mapping` does; pipes beyond the reader count are not
  used, and the readers' senders must be distinct.
- Receivers: every reader's pipe has the same receiver count R. Receiver r, in
  the order the pipe's `receiver_cores()` lists them, gets column slice r of
  every block row (`PrefetcherPipe::write_strided`, the same split as
  `remote_cb_push_back_and_write_pages`). So for an mcast-in0 consumer, pipe
  b's receivers in that order must be the workers at row-major positions
  `b * R .. b * R + R - 1`.
- One block per entry: each receiver is sent one block's slice per pipe entry,
  so the entry size is `block_num_tiles[t] * tile_size[t] / R` and follows the
  tensor. The writer re-sizes its pipe (`set_entry_size`) at each tensor
  switch; a consumer attaches at its own tensor's size. An entry must fit the
  ring; the ring need not hold a whole number of entries.
- Staging: a DFB cannot borrow a pipe's ring, so the reader's triple-buffered
  staging is program-local L1 on the reader cores, rather than the GCB sender
  L1 the GCB path places it on.
- `pipe.barrier()` replaces `remote_cb_sender_barrier` at the end of each
  layer, and the pipe's destructor commits its cursors (what
  `update_remote_cb_config_in_l1` does for the GCB).
- NoCs: both kernels use NOC 0, as on the GCB path, but in dynamic-NOC mode
  (a ProgramSpec rejects two dedicated-NOC kernels pinned to one NOC). In
  that mode the two RISCs share the per-core NoC counters, which the reader
  re-syncs from the hardware at exit because performance mode skips the
  per-read counter updates; the writer releases the reader through a
  one-entry sync DFB only after its pipe is quiet, so the re-sync never races
  the writer's traffic.

## 6. Tensor prefetcher

### Architecture

```
For each DRAM bank b in [0, num_senders):
  one DRISC core, one kernel: tensor_prefetcher.cpp
    do GDDR DMA into a ping-pong stage in DRISC L1
    NoC push from stage into each receiver's pipe ring
  no local reader_cb; stage IS the working buffer.
```

The kernel uses `experimental::dma_async_read` (defined in
`tt_metal/hw/inc/experimental/gddr_dma.h`) for GDDR reads and each pipe's
sender config page (receiver NOC XY table, credit counters, write cursors; see
`tt_metal/hw/inc/internal/prefetcher_pipe_dram_sender.h`) for NoC pushes. Both share the DRISC's working L1 region (see the
"L1 budget" subsection below).

### Two purpose-built helpers (kernel-private)

The DRISC kernel does **not** call
`experimental::remote_cb_push_back_and_write_pages`. That API conflates data
movement and bookkeeping (it bumps `pages_sent` and the receiver semaphore as
a side effect of every call), which makes "write a partial page and finalize
later" impossible without abusing internal state. The DRAM-core kernel
instead defines two helpers, each doing one thing:

```c++
// Writes one sub-band chunk from `src_l1_addr` to `dest_l1_base` on the given
// receiver subset. No pages_sent, no semaphore, no write-cursor advance.
// Layout matches the receiver-side block layout described in section 4.
FORCE_INLINE void prefetcher_write_chunk(
    uint32_t src_l1_addr,
    uint32_t dest_l1_base,                       // start of this page on the receiver
    const volatile uint32_t* recv_xy,            // noc_x/noc_y for chunk's receivers
    uint32_t num_receivers_in_chunk,
    uint32_t num_rows,
    uint32_t coalesced_num_pages_per_row,
    uint32_t coalesced_page_size,
    uint8_t noc);

// Bumps local pages_sent + remote NoC semaphore for all of the pipe's receivers
// by one round (with wrap-gap adjustment), advances the pipe's write cursor.
// Called once per block (K-row-major) or per batched round (receiver-
// contiguous), after all chunks of it have been written via
// prefetcher_write_chunk.
template <bool skip_ptr_update>
FORCE_INLINE void prefetcher_finalize_block(
    PipeSender& snd,                              // the pipe's config page + write cursor
    uint32_t bytes_per_recv,                      // bytes per receiver this round
    uint8_t noc);
```

### L1 budget

DRISC L1 total: 128 KB. The relevant slice for the prefetcher kernel:

```
[UNRESERVED, UNRESERVED + kSenderStateZoneSize)   sender-state zone     (1 KB; pipes'
                                                  sender config pages)
[UNRESERVED + kSenderStateZoneSize, END)          kernel_working_region (~92 KB)

  kernel_working_region:
    +--- signal slots          (per-CQ fence slots, then op signal slots, one L1_ALIGNMENT
                                apiece; see "Ordering against device work")
    +--- request socket        (config + FIFO of request pages)
    +--- selector scratch      (512 B, DRAM-aligned: the mask a request's group selector names)
    +--- stage ring            (the rest; split into rotating slots: two halves
                                for the K-row-major path, three thirds for the
                                receiver-contiguous path)
```

See `tt_metal/impl/buffers/drisc_l1_arena.hpp` (specifically
`kernel_working_region_base()` / `kernel_working_region_size()`). On
Blackhole the kernel-region-minus-overhead works out to ~70 KB of stage
budget; the K-row-major path uses `ring_half = stage_budget / 2 ≈ 35 KB`
and the receiver-contiguous path uses `stage_third = stage_budget / 3 ≈
23 KB`.

This is why the DRAM-core path can't pre-allocate a full block (let alone 3
for triple-buffering): on production Llama shapes a single block is 100+ KB.
The stage is sized to fit a *sub-band* of a block, not the whole block.

### Ordering against device work

The prefetcher reads DRAM when its DRISC reaches a request, which is not ordered against any command
queue. Two kinds of `WAIT_SIGNAL` request order it after device work. Both name a slot in one per-core
table of uint32 counters that only grow, and both spin until the slot reaches the count in the page.

- **CQ fence** (`WaitForCqOnTensorPrefetcher`). The host bumps a per-CQ count and has the dispatcher
  write it into slot `cq_id` behind the work already on that queue. It is a host call, so it cannot be
  captured into a trace.
- **Op signal** (`QueueTensorPrefetcherWaitForSignal` / `ttnn.experimental.queue_tensor_prefetcher_wait_for_signal`).
  A device kernel raises op signal `s` with `experimental::tensor_prefetcher_signal(addr)`
  (`api/dataflow/tensor_prefetcher_signal.h`), which atomically increments slot `kNumCqSignalSlots + s`
  on each bank's free sender; `ttnn.experimental.signal_tensor_prefetcher` is an op that does only that.
  `addr` comes from `GetTensorPrefetcherSignalAddress` and is the same on every device, so one program
  signals a whole mesh.
  - **Where the counter lives.** A bank's two senders are its free subchannel and its NOC1-endpoint
    subchannel. The free one keeps both NIUs in stream mode, so a plain local address reaches its L1 on
    either NoC. The NOC1-endpoint one keeps its NOC 1 NIU in NOC2AXI mode (`experimental/drisc_mode.h`),
    which no signal survives: that NIU drops NoC atomics outright (`tt_nor_niu.sv`:
    `mem_slv_req_at_en = axi_enable ? 0 : ...`), and its NoC-to-AXI write slave repeats a register write
    every cycle until the overlay acks it (`tt_noc2axi_slv_wr.sv`, `REG_WR_ISSUE`), so a stream autoincrement
    lands about three times. Signals therefore reach only the free sender. When the free sender passes a
    WAIT on an op signal it NoC-writes its count into the same slot of the NOC1-endpoint sender over NOC 0,
    and that sender, which gets the same WAIT, spins on its own slot. So the NOC1-endpoint sender passes a
    wait only after the free sender has passed it too. The host hands the free sender its partner's
    coords as a runtime arg.
  - **Firmware table.** Which DRAM core is a bank's free sender differs per device under DRAM harvesting,
    so the kernel never sees the coords. The host writes them, per device, into the firmware table
    `tensor_prefetcher_signal_noc_xy` (one entry per bank: `pick_unused_dram_logical_core`) right after
    the bank-to-NoC tables, and BRISC/NCRISC firmware load it at boot.
  - **NoC.** The caller signals on its own NoC, or on either in dynamic NoC mode. Like the PrefetcherPipe
    credit atomics, the increments skip the watcher's NoC check, which knows DRAM cores only as GDDR
    endpoints and does not list a bank's free subchannel at all.
  - Waits and signals pair up in order, per device. A queued wait carries no count: the host worker
    counts the waits on each signal as it takes them and builds each one's page with the next count, so
    a wait captured into a trace, re-queued on every replay, waits for the signal raised in that run,
    not the one the capture saw. A signal that lands before its wait still counts.

The host zeroes the table before launching the kernels and restarts its counts with it, so an increment
that lands before the kernel's first instruction is not lost.

### Fitting algorithm (per tensor)

Per `compute_tensor_geom`, run this ladder to pick `(rows_per_sub, M)`:

1. If `k_block_w_tiles * n_per_bank * tile_bytes <= ring_half`
   -> `rows_per_sub = k_block_w_tiles`, `M = 1`. Single push per block.
2. Else if `n_per_bank * tile_bytes <= ring_half` (one K-row fits)
   -> pick the largest `rows_per_sub <= k_block_w_tiles` such that the
   sub-band fits `ring_half` and is a clean factor; `M = 1`. K-sub only.
3. Else `rows_per_sub = 1`; pick the smallest `M | num_receivers_per_sender`
   such that `(n_per_bank / M) * tile_bytes <= ring_half`. K-sub plus
   N-chunking. M-chunking with `rows_per_sub = 1` reads a contiguous N-stripe
   of a single K-row.
4. Else TT_FATAL with shape, budget, and a hint to grow the ring.

The combination `(rows_per_sub > 1) and (M > 1)` is not supported and never
chosen: it would need a row-strided DMA (multiple K-rows interleaved with
multiple N-stripes), which the DMA engine doesn't expose. The ladder always
collapses to `rows_per_sub = 1` before allowing `M > 1`.

### Per-tensor derivations

Computed by `compute_tensor_geom` in `tensor_prefetcher_manager.cpp` (the
DRAM-core analogue of the worker-core's per-tensor derivations in §5):

- `(coalesced_page_size[t], coalesced_num_pages[t])` — same `pick_page_size`
  algorithm as worker-core's `get_max_page_size_and_num_pages` (file-local
  copy in the manager; algorithm identical but kept duplicated by design —
  no shared header).
- `rows_per_sub[t]`, `num_sub[t]`, `M[t]`, `sub_chunk_bytes[t]` —
  DRAM-core-specific. Derived from the fit ladder above.
- `sub_stride_bytes[t] = rows_per_sub × n_per_bank × tile_bytes` — GDDR
  byte stride between sub-bands within a block.
- `block_stride_bytes[t] = k_block_w_tiles × n_per_bank × tile_bytes` —
  GDDR byte stride between ring-blocks.
- `page_bytes_per_recv[t] = k_block_w_tiles × coalesced_num_pages ×
  coalesced_page_size` — total bytes pushed per receiver per block (the
  entry size the kernel re-grids the pipe to before delivering the tensor).

### Layout modes (per-tensor)

The DRAM-core path supports two buffer layouts, selected implicitly per
tensor based on the buffer's `BufferDistributionSpec::num_shards()`:

- **K-row-major** (`num_shards == num_senders`, or no BDS): the legacy
  layout. Each DRAM bank holds a single `(K, n_per_bank)` shard,
  K-row-major. This is what §6.1–§6.6 describe; the manager calls
  `compute_tensor_geom_krow_major`.
- **Receiver-contiguous** (`num_shards == ring_size > num_senders`): each
  bank holds `num_receivers` slabs of shape `(K, n_per_recv)`, stacked
  vertically (slab `s` at bank-local offset `s * K * n_per_recv * tile_bytes`).
  Per `(receiver, block)`, the source bytes are a single contiguous DRAM
  region. The manager calls `compute_tensor_geom_recv_contig`; the kernel
  takes the receiver-contiguous branch in its per-tensor main loop.

The caller selects receiver-contiguous mode by allocating the weight via
`ttnn.MemoryConfig(BufferType.DRAM, NdShardSpec(Shape([K, n_per_recv]),
dram_cores, ROUND_ROBIN_1D))`. BDS round-robin places shard m at bank
`m % num_senders` slab `m // num_senders`; the caller pairs this with a
strided bank pairing (bank b → ring positions
`[b, b + num_senders, b + 2 * num_senders, ...]`) so that shard index ==
ring position and no host permutation is needed.

#### Per-bank slab layout (receiver-contiguous)

```
bank b (bank-local offset 0):
  [ slab 0 : K x n_per_recv tiles, K-row-major ]    <- receiver at ring pos b
  [ slab 1 : K x n_per_recv tiles, K-row-major ]    <- receiver at ring pos b+num_senders
  ...
  [ slab R-1 : K x n_per_recv tiles ]               <- receiver at ring pos b+(R-1)*num_senders
```

#### Address formula

Per (receiver slab `r`, block `blk`, sub-band `sb`):

```
src = bank_local_base[t]
    + r   * recv_stride_bytes        // recv_stride_bytes = K_tiles * n_per_recv * tile_bytes
    + blk * block_stride_bytes       // block_stride_bytes = k_block_w * n_per_recv * tile_bytes
    + sb  * sub_stride_bytes         // sub_stride_bytes = rows_per_sub * n_per_recv * tile_bytes
```

#### Matmul consumer contracts

Two 1D matmul consumers drain the Tensor prefetcher's pipes (and the unified matmul, which takes
mcast-in0's contract; see below):

- **Ring gather-in0:** `block_count = receiver_count`. Batched mode uses no rotation and needs the
  whole layer resident. `stream_in1=true` uses an identity rotation request so each receiver sees its
  ring-rotated K-block sequence and can consume from a two-block ring.
- **Mcast-in0:** `block_count = K_tiles / in0_block_w`. Every receiver sees K-blocks
  `0..block_count-1` in natural FIFO order, so the request has an empty rotation and
  `stream_in1=false`. The reader still consumes each block as it arrives, allowing the same
  two-block ring. This mode requires one output block per receiver and one effective activation
  batch, so each prefetched stream is consumed exactly once.

For both contracts one pipe entry contains `(K_tiles / block_count) * per_core_N` weight tiles for
one receiver, and the pipes' receiver set must exactly match the matmul output workers.

Both consumers work on either DRAM layout. The per-receiver page stream is what the consumer sees,
and neither layout constrains it: the receiver-contiguous NdShardSpec provides one full-K,
`per_core_N`-wide shard per receiver, while the K-row-major layout divides each bank's shard into the
requested `block_count` K-blocks and slices every block across that bank's receivers. Streaming is
the one exception — a per-receiver rotation is receiver-contiguous only — so a K-row-major gather
consumer is always batched, whereas K-row-major mcast is not (its natural FIFO order needs no
rotation).

#### Mcast-in0 over PrefetcherPipes

Mcast-in0 drains PrefetcherPipes (`ttnn.linear(..., prefetcher_pipes=pipes)`) through the
Metal 2.0 factory (`create_program_mcast_in0_artifacts`): either the DRAM-sender pipes from
`CreatePrefetcherPipesForTensorPrefetcher`, or worker-sender pipes fed by another producer.

- Every pipe is a `PrefetcherPipeParameter` of the ProgramSpec, and the in1 reader binds them all
  under one accessor (`pipe::in1`); exactly one is present on each worker. The pipe objects arrive in
  the run args, so a cached program keeps the pipes it was built against (their identity is in the
  cache key).
- The pipes carry one K-block (`in0_block_w * per_core_N` tiles) per entry, which is what the
  producer writes. The in1 buffer is a relay DFB over the pipes' rings paged by tile, so nothing is
  copied and compute consumes in1 exactly as it does from DRAM (`wait_front` / `matmul_block` /
  `pop_front` of a block's tiles). A relay may page each pipe entry as a whole number of its own
  entries (`DFBAdvancedOptions::prefetcher_pipe_relays`; on Quasar only with a single-threaded relay
  producer). The ring may be any size
  that holds at least two K-blocks (the reader publishes a block while the previous one drains): the
  pipe re-grids it to whole K-blocks and skips any trailing gap at the wrap, and the relay covers
  those whole K-blocks, so a block's tiles never wrap.
- `transpose_b=false`, and the pipes' receivers must be exactly the workers that compute an output
  block: the receiver at row-major position `i` computes output column block `i` and must be sent that
  block's K-blocks in K order.
- Tensor prefetcher (DRAM-sender) pipes add the prefetcher's contract: a bank pairing that sends
  worker `i` the weight's columns for output block `i` -- shard `i` of a receiver-contiguous weight, or
  slice `i % R` of bank `i / R`'s shard of a K-row-major one, which needs one pipe per bank, each with
  the same `R` receivers. The matmul cannot check what a worker-sender pipe's producer sends, so there
  that contract is the producer's.

#### Unified matmul over PrefetcherPipes

The Quasar-native matmul (`ttnn.experimental.quasar.matmul(..., prefetcher_pipes=pipes)`,
`MatmulUnifiedProgramConfig`, `ttnn/cpp/ttnn/operations/experimental/quasar/matmul/`) drains the pipes as
mcast-in0 does: each core is a pipe receiver computing all of M for one N slice, the cores in row-major order
take the N slices in order, and a pipe entry is one K chunk (`K_chunk_tiles` by the N slice). Over Tensor prefetcher pipes the op queues
its own request (`block_count = K_tiles / K_chunk_tiles`, no rotation), since only its plan knows the K
chunk. Over worker-sender pipes the caller runs the producer (`ttnn.dram_prefetcher`, whose entries are
`K_tiles / receivers` deep) and must set `K_chunk_tiles` to its entry depth: the op cannot see it. B_slice is a relay over the rings that the reader publishes with the same one-block window
(`prefetcher_pipe_in1_window.hpp`); the reader is single-threaded and on NOC 0, where a DRAM sender's
NIU takes the credit atomics. The weight contract is mcast-in0's, with `in0_block_w = K_chunk_tiles` and
`per_core_N` the N slice. The Tensor prefetcher needs Blackhole; worker-sender pipes run on every arch.

#### Gather-in0 over PrefetcherPipes

Gather-in0 drains PrefetcherPipes the same way, through the Metal 2.0 factory
(`create_program_gather_in0_artifacts`), which builds only this transport; every other gather-in0
in1 source stays on the legacy MeshWorkload builder.

- Compute takes each worker's K-blocks in ring order, its own first, as the in0 shards come round.
  With `stream_in1=true` the pipe delivers them in that order (the identity rotation
  `prefetch_and_linear` queues), and the in1 reader publishes each as it lands with one block of
  lookahead, as mcast-in0 does. With `stream_in1=false` they arrive in K order and the ring holds the
  whole layer, as a batched GCB does. Compute walks it in ring order with plain waits and pops: it
  steps over the K-blocks before its own, and after the layer's last over the rest of the ring, which
  holds none of the layer, back round to the layer's first. The in1 reader publishes those spans for
  it to step over, and hands the layer back to the sender only once compute is done. A layer already
  delivered is consumed without waiting on DRAM.
- One pipe entry is one K-block, an in0 shard wide by `per_core_N`, and the relay pages it by tile.
  When K does not fill the ring the last shards are padded: compute accumulates only the K each
  shard holds, and the ring readers skip sending empty shards. The Tensor prefetcher cuts each
  receiver's slab into `ring_size` equal K-blocks, so a padded ring needs the weight's NdShardSpec K
  padded to `ring_size * shard width`. The ring holds at least two K-blocks and may leave a trailing
  gap.
- The pipes' receivers are exactly the ring workers, with the bank pairing that sends worker `i`
  weight shard `i`. Hop cores carry the ring's link from its first worker round to its last: each
  runs a forwarder (`reader_bmm_tile_layout_in0_ring_hop_metal2.cpp`) that binds `in2`, so `in2` has
  the workers' address there and pushes each shard once it has passed it on, and a compute kernel as
  `in2`'s consumer that pops each shard without reading it. One weight.

#### Sparse matmul over PrefetcherPipes

`ttnn.sparse_matmul(..., prefetcher_pipes=pipes)` runs the MoE expert projection with the experts
streamed by the Tensor prefetcher, and only the experts its sparsity mask selects. Routing happens on
device, so the selection is made on device too: the op queues `(weight, block_count, [], sparsity)`
itself, and the request carries the mask page's location, not its contents.

- **Grouped weight.** The fused `[1, E, K, N]` expert weight is receiver-contiguous with an
  NdShardSpec shard of `[E, K, N / ring_size]`: every receiver slab stacks all E experts, each a
  `K x n_per_recv` block, so expert `e` of slab `r` starts at
  `bank_local_base + r * recv_stride_bytes + e * group_stride_bytes`, with
  `group_stride_bytes = K_tiles * n_per_recv * tile_bytes` and `recv_stride_bytes = E * group_stride_bytes`.
  The layout carries `group_stride_bytes` and the request entry `num_groups`; a grouped weight queued
  without a selector streams every expert.
- **Selector.** The entry names the mask page as a NoC endpoint (virtual coordinates, NOC 0: a DRAM
  page's bank endpoint that forwards DRAM reads, or the L1 core holding it) and its address. When the
  DRISC kernel reaches the entry it NoC-reads the mask (16-bit words, up to 256 experts) into a 512 B
  scratch carved between the socket FIFO and the stage ring, then streams each expert whose word is
  non-zero, in ascending order, exactly as it would stream an ungrouped weight. The in1 reader of the
  matmul skips the masked-out experts before touching the pipe, in the same order, so both ends agree
  on how many K-blocks arrive. A traced request replays the mask read, so it follows a mask the
  device rewrites between replays.
- **Consumer.** The sparse op selects a Metal 2.0 spec factory when pipes are given, which runs the
  dense mcast-in0 body over pipes with its `SPARSITY` paths on: the in0 sender and the in1
  sender/writer each self-loop a one-entry DFB holding the mask page, the in0 kernels run on BRISC
  (they hand batch validity to compute through the BRISC mailbox), and the receivers and compute loop
  `nnz` times or, with `nnz` unset, take each expert's validity from the in0 sender. Without a
  sparsity block the dense program is unchanged.
- **Request.** The op builds the request from its own arguments: the K-blocking its program config
  implies, and `sparsity` as the selector. It validates first, then queues the request on the
  calling thread's current queue (so a trace recording there captures it), then launches. A request
  queued for a matmul that is then rejected would leave the DRISC kernel blocked on a ring nothing
  drains, and `stop_tensor_prefetcher` behind it. Under a NO_DISPATCH graph capture it queues
  nothing.
- **Contracts.** The mask must be in place when the prefetcher reaches the request and must not change
  until the matmul has run; otherwise the prefetcher and the matmul disagree on which experts arrive
  and the pipes deadlock. A host write is fenced with `wait_for_cq_on_tensor_prefetcher`. A mask an op
  writes on device -- the MoE router, inside the same trace -- is ordered with an op signal: the router's
  kernel raises signal `s` (or `signal_tensor_prefetcher` runs after the router), and the caller queues a
  wait on `s` before calling the matmul, which puts it ahead of the matmul's request; in a trace both are
  captured with the rest (see "Ordering against device work"). The matmul takes no part in it. `nnz` keeps its
  exact-count contract (#45943), and over pipes a wrong `nnz` also stalls the prefetcher, so prefer
  `nnz=None`. Mask mode only (no `indices`, no per-group `bias`), `is_input_b_sparse=True`, one mask
  page (no outer batch), interleaved activation and output, one output block per worker, and a ring
  of at least two K-blocks.

#### Fit ladder (receiver-contiguous)

The receiver-contiguous path rotates through three stage slots
(`stage_third = stage_budget / 3`), not the K-row-major path's two halves,
so the fit constraint is tighter:

```
bytes_per_recv_per_block = k_block_w * n_per_recv * tile_bytes

# Rung 1: full block fits in one stage third.
if bytes_per_recv_per_block <= stage_third:
    rows_per_sub = k_block_w
    num_sub      = 1
# Rung 2: single block exceeds stage_third — K-split within one slab.
else:
    pick rows_per_sub | k_block_w such that
         rows_per_sub * n_per_recv * tile_bytes <= stage_third
    num_sub = k_block_w / rows_per_sub
```

The manager additionally computes `target_per_visit_pages` (= `6 *
stage_third / page_bytes_per_recv`, clamped to ≥ 1) as the static ceiling
on the kernel's per-receiver visit batch size.

## 7. Llama-3.1-8B fit table

Production ring=64 (8 banks x 8 recv/sender), bf8_b (tile_bytes=1088),
stage_budget ≈ 70 KB so `ring_half ≈ 35 KB`:

| Op  | K     | N     | k_tiles | k_block_w | n_per_bank | full block | one K-row | (rows_per_sub, M) |
|-----|-------|-------|---------|-----------|------------|-----------:|----------:|-------------------|
| FF1 | 4096  | 14336 | 128     | 2         | 56         | 121 856    | 60 928    | (1, 2)            |
| QKV | 4096  | 12288 | 128     | 2         | 48         | 104 448    | 52 224    | (1, 2)            |
| O   | 4096  | 4096  | 128     | 2         | 16         |  34 816    | 17 408    | (2, 1) — fast path|
| FF2 | 14336 | 4096  | 448     | 7         | 16         | 121 856    | 17 408    | not used (DRAM-sharded variant) |

Notes:

- For FF1 / QKV even one K-row exceeds `ring_half`, so the fit ladder lands at
  step 3 (`rows_per_sub = 1`, `M = 2`). 60 928 / 2 = 30 464 ≤ 35 008.
- For O the full block just fits (34 816 ≤ 35 008), so we use the fast path.
- FF2 isn't fed by this prefetcher in production, but if it were, the ladder
  would pick `(rows_per_sub = 2, M = 1)`.

Under the **receiver-contiguous** layout (`num_shards = ring_size`) the
per-receiver per-block bytes shrink to
`k_block_w * n_per_recv * tile_bytes`, and the rung/`target_per_visit`
math uses `stage_third = stage_budget / 3 ≈ 23 KB` (not `ring_half`):

| Op  | n_per_recv | bytes_per_recv_per_block | rung | (rows_per_sub, num_sub) | target_per_visit |
|-----|-----------:|-------------------------:|------|-------------------------|------------------:|
| FF1 |          7 |                   15 232 | 1    | (2, 1)                  | 9                 |
| QKV |          6 |                   13 056 | 1    | (2, 1)                  | 10                |
| O   |          2 |                    4 352 | 1    | (2, 1)                  | 32                |

All three Llama production shapes land on rung 1 with `num_sub = 1` — no
K-row splitting needed (each fits in one `stage_third`). The N-chunking
sub-row path required for FF1/QKV under K-row-major (`M = 2`) is
unnecessary here. `target_per_visit` (= `floor(6 * stage_third /
bytes_per_recv_per_block)`) is the upper bound on B for that tensor; the
kernel further clamps by downstream free space and fifo-wrap distance.

## 8. Cross-component invariants

Whoever changes prefetcher or receiver code must preserve these:

1. **Per-tensor page bytes match.** The prefetcher's per-page push bytes equal
   `block_height_in_tiles[t] * coalesced_num_pages[t] * coalesced_page_size[t]`,
   and the receiver sees this many bytes per `wait_front(1)`-equivalent slot.
2. **Receiver `num_blocks` compile arg equals ring_size.** Enforced because
   both prefetchers derive `num_blocks = num_senders * num_receivers_per_sender`
   from the GCB or the pipes.
3. **One `pages_sent` increment per page per receiver per layer per tensor.**
   The DRAM-core kernel's `prefetcher_finalize_block` is the single
   `pages_sent`-bumping primitive; `prefetcher_write_chunk` never touches it.
   The worker-core writer gets the same property by issuing exactly one
   `remote_cb_push_back_and_write_pages` per block.
4. **All tensors in a launch share `num_blocks`** (= ring_size). The kernel
   takes a single `num_blocks` compile-time arg; all other geometry is
   per-tensor.
5. **The pair `(rows_per_sub > 1, M > 1)` never occurs** in the DRAM-core
   fit ladder. The kernel uses this invariant to assume DMAs are linear
   reads (no row-strided DMA support).
6. **`page_bytes_per_recv` is layout-mode-invariant.** Both K-row-major
   and receiver-contiguous push the same
   `k_block_w * coalesced_num_pages * coalesced_page_size` bytes per
   receiver per block. Only the GDDR source layout and the per-chunk NoC
   write granularity differ.

## 9. Where to look in the code

- Receiver matmul reader:
  `ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/reader_bmm_tile_layout_in1_ring_all_gather.cpp`
- Receiver matmul compute:
  `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation_gathered.cpp`
- Mcast-in0 over PrefetcherPipes: `create_program_mcast_in0_artifacts` in
  `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_1d_program_factory.cpp`,
  with the `_metal2` in1 reader under `ENABLE_PREFETCHER_PIPE`; the relay's pages-per-entry
  alignment is in `tt_metal/hw/inc/internal/prefetcher_pipe_init.h`.
- Gather-in0 over PrefetcherPipes: `create_program_gather_in0_artifacts` in the same factory file,
  with the `_metal2` forks of the ring kernels (`reader_bmm_tile_layout_in0_ring_all_gather_metal2.cpp`,
  `bmm_large_block_zm_fused_bias_activation_gathered_metal2.cpp`), the hop-core kernels
  (`reader_bmm_tile_layout_in0_ring_hop_metal2.cpp`, `gather_in0_hop_sink_metal2.cpp`, sharing
  `kernels/dataflow/in0_ring_forward.hpp` with the ring reader) and the pipe-only in1 reader
  `reader_bmm_tile_layout_in1_prefetcher_pipe_metal2.cpp`. How much of K each padded in0 shard holds
  is in `kernels/gather_in0_shard_k.hpp`, shared by the ring's dataflow and compute kernels.
- Unified matmul over PrefetcherPipes: `plan_unified_matmul` (`B_from_pipes`) in
  `ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/config/matmul_unified_plan.cpp`, the factory
  and `unified_matmul_reader.cpp` under `B_FROM_PREFETCHER_PIPES` beside it.
- Both in1 readers drain ring-order pipes through `kernels/dataflow/prefetcher_pipe_in1_window.hpp`,
  which holds the one-block lookahead window the host sizes the ring for. A K-order gather layer is
  published by the gather reader itself and handed back whole.
- Worker-core prefetcher:
  `ttnn/cpp/ttnn/operations/prefetcher/prefetcher/device/dram_prefetcher_program_factory.cpp`,
  `kernels/reader_dram.cpp`, `kernels/writer_l1.cpp`.
- Tensor prefetcher:
  `tt_metal/impl/buffers/tensor_prefetcher_manager.cpp`,
  `tt_metal/impl/buffers/kernels/tensor_prefetcher.cpp`.
- Op signals: `tt_metal/hw/inc/api/dataflow/tensor_prefetcher_signal.h`; the firmware table in
  `tt_metal/hw/inc/internal/firmware_common.h` and its host side in
  `RiscFirmwareInitializer::generate_tensor_prefetcher_signal_table`; the op in
  `ttnn/cpp/ttnn/operations/experimental/tensor_prefetcher/device/`.
- GCB / remote CB API (worker-core prefetcher):
  `tt_metal/hw/inc/api/remote_circular_buffer.h`,
  `tt_metal/impl/buffers/global_circular_buffer.cpp`.
- DRAM-sender PrefetcherPipes (Tensor prefetcher):
  `tt_metal/impl/buffers/prefetcher_pipe.cpp`, `tt_metal/impl/buffers/prefetcher_pipe_dram_sender.cpp`,
  `tt_metal/hw/inc/internal/prefetcher_pipe_dram_sender.h`.
- DRISC L1 arena: `tt_metal/impl/buffers/drisc_l1_arena.hpp`.
- DRISC GDDR DMA: `tt_metal/hw/inc/experimental/gddr_dma.h`.
