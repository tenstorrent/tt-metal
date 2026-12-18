# NemoChonk QB2 generator and model boundary

The plugin adapter in `serving/adapter.py` owns scheduler argument conversion.
`tt/generator.py` owns the scheduler-slot map, resident decode inputs, sampler,
traces and host readback. `tt/model.py` owns the device layers, their KV and
recurrent storage, and prefill execution. All three share one 1×4 ring on CQ0.

## Model API

- `Model(mesh, ckpt, capacity, max_seq_len, *, cache_dir=None)` loads weights.
  `ckpt` is a `reference.fp32.Checkpoint`. The packed weights directory may be
  overridden independently of the model snapshot. `capacity` is the number of real
  request slots, at most 16.
- `allocate_kv_cache(pages, block_size)` returns an opaque object kept unchanged
  for the model lifetime. The plugin supplies 32-token pages including reserved
  page 0. Only scheduled positions in physical pages 1 through `pages-1` may
  update KV. Recurrent state has `capacity` independent physical lanes.
- `warmup_prefill(cache)` compiles prefill variants before decode trace capture.
- `reset(cache)` clears any recurrent history and warmup metadata without
  replacing captured storage. Inaccessible old KV may remain in place. The
  generator calls this only during warmup.
- `prefill(cache, chunks, starts, page_table, slots, final)` consumes lists of
  1-D CPU integer token tensors, absolute start positions, physical state lanes
  and end-of-prompt flags. The generator processes the scheduler batch in
  request order. With four or more server lanes and snapshots off, it
  can group consecutive complete cold prompts of 5–128 tokens using
  [packed traces](packed.md). Groups of 3–4 use four segments.
  Groups of 14–16 can use sixteen. An explicit eight-lane option
  admits groups of 6–8. Every segment has its own state ID, page table,
  final-row metadata and logits. Inactive segments receive zero
  valid rows. Other requests use singleton prefill calls. Each output
  row is copied before the head reuses storage. The launcher selects
  the physical prompt length, scheduler budget and packing width
  according to the [server memory policy](../README.md#memory-and-request-state).
  Use `--pack-prefill 0` to disable all packing.
  `page_table` is a CPU int32 matrix,
  padded with page 0 to the decode width. Row i represents only
  `[starts[i], starts[i] + len(chunks[i]))`. For a zero start the model must
  initialize the lane, including convolution and recurrent history. Otherwise
  it resumes the existing lane at the exact token boundary, including inside
  a KV block. Advance every row. If any row is final, return row-major TP4 FP32
  logits for the last token. For a non-final row return None. The generator
  fills non-final rows with zeros when the plugin requests a mixed batch. No per-prompt-token
  logits cross this boundary.
- `bind_decode(cache, tokens, positions, page_table, state_ids, batch)` returns
  `(run, logits)`. Bind once per bucket. Calling `run()` submits one model step
  including embedding and head without allocating persistent outputs, mutating
  input slots, advancing positions, sampling or synchronizing the host. Every
  captured address stays valid for the lifetime of the binding. Scratch storage
  may be shared among bucket bindings with nonoverlapping execution.

| Decode tensor | Per-rank shape | Type | Meaning |
|---|---|---|---|
| tokens | [1,32] | uint32 | Next input token IDs |
| positions | [1,32] | int32 | Absolute next input positions, −1 for padding |
| page_table | [batch,width] | int32 | Logical block to physical page |
| state_ids | [1,32] | int32 | Decode row to physical recurrent lane |
| logits | [batch,64,1024] | float32 | 65,536 vocabulary scores per row on each rank |

All are row-major DRAM buffers. Inputs are replicated. The four vocabulary
slices concatenate in rank order. Width is ceil(max_seq_len / 32) rounded up to
a multiple of 32. Batches use powers of two through 16, rounding a partial
final bucket up internally. A padded row may alias lane 0 and has no authority
to read or write recurrent history, convolution state or KV. Always gate those
accesses on the row's position.

## Warmup and replay

The plugin first calls eager prefill and eager decode warmup. The generator
binds persistent inputs, runs the model and sampler at every bucket using valid
first-page mappings, then clears dummy state. The second decode warmup captures
warmed commands, with program-cache misses disabled. The model and sampler
are separate traces so host sampling can request the model trace alone.
Use the same persistent tokens and positions for adjacent model and sampler
steps. Release every trace at shutdown while the mesh remains open.

Full reloads upload token, position, page and state-lane inputs. Page-only
refreshes upload the page table alone. Steady device sampling ignores stale
host tokens and positions, including during overlapped requests. The sampler
writes feedback and increments each active position. For async reads, enqueue
a host copy before the next replay, return its event, and convert the owned
host data only after the plugin has waited on the event.

## State ownership and reuse

The plugin's remap assigns logical destination i the previous owner at
`slot_remap[i]`. Gather the full permutation before either host or device
sampling, preserving lanes omitted from this step. The generator changes
the small lane map instead of moving the whole recurrent cache. Release of
a logical slot invalidates its continuation. Reuse starts from position zero.
A request can continue a partial prefill using earlier KV and its existing
physical recurrent lane. Replaying all preceding tokens is unnecessary.

Cross-request reuse defaults to disabled. With `--prefix-slots N`, the
scheduler can reuse vLLM KV pages only up to a matching model snapshot
of recurrent state and convolution history. An exact hit restores into
the new physical lane before processing the suffix. A scheduler miss or
eviction falls back to a shorter match or a fresh prefill. A nonzero
start without matching lane state or a pinned snapshot is an error.
See [snapshot sizing and tests](prefix/notes.md).

## Checks

Exercise mixed final flags and unaligned chunks, compaction including dormant
slots, host/device switches, page-only updates with stale host tokens, nested
async readback ownership and release/reuse. The CPU generator tests use a
model and runtime double. Real device checks must run through the serialized
job queue against a committed snapshot. `tt.terminal.check GOLDENS --feedback`
isolates head, sampler and embedding with fixed final-layer inputs.
