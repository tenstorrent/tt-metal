# HS.4 report: the chunk setup before layer 0 in one C++ call (HOST_SETUP_CPP)

Switch: `HOST_SETUP_CPP` (tt/settings.py, call-time, default on; acts with IDS_READ_ASYNC=on). on: the serving
chunk's ids un-shuffle map, every segment's engram tails (the engine's window or the slot's history), the slots'
id-history notes, the C++ chain's tables and its start, in ONE C++ call for all segments
(tt/csrc/engram_host.cpp `chunk_setup`, via tt/model.py `_setup_plan` -> tt/ids_read.py `PendingIds.start_setup`).
off: the same work in Python (take_engram_tail / note_tail, adapter._pending_ids / packed_device._nat_from_rows,
_chain_plan + PendingIds.start). Bytes: identical by construction (CPU test bit-equal; device: 0 of 21 layers differ
in all 16 cells).

## 1. Stamps: what runs between the entry and layer 0 (before the change, one load, 5 rounds, 131072)

Host ms from the serving entry to layer 0's call; the device clock reaches layer 0 0.04 ms after the host call (the
device idles the whole span). Inclusive host ms of the main pieces (tests/perf/test_hs4_setup_stamps.py):

| cell | entry -> L0 | biggest pieces |
|---|---|---|
| single steady / resumed | 2.15 / 2.18 | embed 0.52-0.57, PendingIds issue 0.47-0.51, take_engram_tail 0.21, _begin_engram_chain 0.16-0.18 (allocate_tp 0.11-0.13), _chain_plan 0.14 |
| 4x2k steady / resumed | 3.02 / 2.75 | begin_packed 1.34-1.56 (PackedChunk / GluedCall 0.60: gather_hide.Hide 0.30, derive.begin 0.12-0.16; _begin_engram_glued 0.23; _window_policy 0.07-0.22; _chain_plan 0.18; note_tail 0.12), pending_ids_from_input 0.63-0.71 (issue 0.43-0.48, _nat_from_rows 0.10-0.11), embed 0.40, glued_dev_ids 0.12 |
| 8x1k steady / resumed | 3.73 / 3.31 | begin_packed 1.84-2.27 (PackedChunk / GluedCall 0.78, Hide 0.38; _window_policy 0.13-0.49; _begin_engram_glued 0.31-0.33; _chain_plan 0.23; note_tail 0.20), pending_ids_from_input 0.68, embed 0.42 |

Most of the span is ttnn calls: the ids read issue, the embedding, the gather plan's buffers and the allocations.
The pure Python bookkeeping is ~0.4 / 0.8 / 1.3 ms. This change ports the part of it the chain consumes: tails,
history notes, the map and the chain plan. The window policy and the per-segment fields read the slots' Python
state (window rings) and stay in Python. The gather plan (gather_hide.Hide) is not bookkeeping and stays.

## 2. Op probe (mesh only, 60 rounds, both sides in one process; tests/perf/test_hs4_op_probe.py)

| case | off ms | on ms |
|---|---|---|
| ids issue (PendingIds constructor) | 0.256 | 0.278 (Tensor.cpu_shards: not cheaper, not taken) |
| setup single (issue + window tails + chain plan / start) | 0.454 | 0.352 |
| setup 4x2k | 0.483 | 0.365 |
| setup 8x1k | 0.584 | 0.380 |

Not in these numbers: the map's Python build that the on path also removes (_nat_from_rows 0.10-0.14 ms,
server_rows ~0.05 ms).

## 3. Model probe (held model, layers 0-20, DECODER_SKIP=decode, chunk 8192, the gate's walls env; 10 seeded-random off/on rounds a cell; tests/perf/test_hs4_probe.py)

sync = previous chunk, sync, timed chunk to sync (ms); b2b = previous and timed chunk back to back, the pair's wall.
L0 / end = device-clock stamps from before the entry to layer 0's start / the chunk's end (worst chip).
First engram wait = layer 1's wait for its rows.

| cell | sync off | sync on | gain | slower /10 | b2b pair off | b2b pair on | gain | L0 stamp off | L0 on | end stamp off | end on | first engram wait off / on | layers differing | builds | stress bad |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steady 4x2k 131072 | 91.25 | 90.82 | +0.42 | 2 | 184.18 | 183.50 | +0.68 | 2.464 | 2.184 | 92.32 | 91.91 | 0.93 / 0.45 | 0/21 | 0 | 0 |
| resumed 4x2k 131072 | 91.32 | 91.06 | +0.25 | 5 | 183.47 | 182.56 | +0.91 | 2.403 | 2.018 | 92.45 | 92.11 | 0.01 / 1.87 | 0/21 | 0 | 0 |
| steady 8x1k 131072 | 92.58 | 93.08 | -0.50 | 4 | 185.40 | 184.28 | +1.12 | 2.983 | 2.526 | 93.69 | 94.16 | 0.01 / 0.01 | 0/21 | 0 | 0 |
| resumed 8x1k 131072 | 94.40 | 93.15 | +1.25 | 4 | 186.32 | 184.88 | +1.45 | 2.904 | 2.400 | 94.88 | 94.22 | 0.01 / 0.01 | 0/21 | 0 | 0 |
| steady 4x1792s 131072 | 92.38 | 92.09 | +0.30 | 3 | 184.44 | 184.94 | -0.50 | 2.758 | 2.434 | 93.63 | 93.25 | 0.01 / 0.01 | 0/21 | 0 | 0 |
| resumed 4x1792s 131072 | 91.43 | 90.95 | +0.48 | 4 | 183.22 | 183.62 | -0.39 | 2.434 | 2.141 | 92.39 | 91.91 | 0.01 / 0.01 | 0/21 | 0 | 0 |
| steady single 131072 | 90.67 | 88.74 | +1.93 | 1 | 180.32 | 178.73 | +1.59 | 1.620 | 1.044 | 91.77 | 89.65 | 3.80 / 2.20 | 0/21 | 0 | 0 |
| resumed single 131072 | 93.61 | 90.76 | +2.85 | 1 | 183.14 | 181.07 | +2.06 | 1.534 | 1.018 | 94.67 | 91.78 | 4.10 / 3.21 | 0/21 | 0 | 0 |
| steady 4x2k 1024000 | 114.31 | 114.26 | +0.05 | 4 | 226.97 | 224.34 | +2.63 | 2.806 | 2.383 | 115.35 | 115.45 | 0.01 / 0.01 | 0/21 | 0 | 0 |
| resumed 4x2k 1024000 | 114.92 | 114.89 | +0.04 | 3 | 226.48 | 226.29 | +0.19 | 2.738 | 2.481 | 115.87 | 115.93 | 0.01 / 0.01 | 0/21 | 0 | 0 |
| steady 8x1k 1024000 | 121.83 | 121.33 | +0.49 | 6 | 236.72 | 237.31 | -0.59 | 3.830 | 3.544 | 122.84 | 122.66 | 0.01 / 0.01 | 0/21 | 0 | 0 |
| resumed 8x1k 1024000 | 119.36 | 119.84 | -0.48 | 5 | 235.61 | 237.35 | -1.74 | 2.962 | 2.605 | 120.56 | 120.88 | 0.01 / 0.01 | 0/21 | 0 | 0 |
| steady 4x1792s 1024000 | 116.55 | 116.03 | +0.52 | 2 | 230.05 | 229.81 | +0.24 | 2.882 | 2.786 | 117.38 | 117.02 | 0.01 / 0.01 | 0/21 | 0 | 0 |
| resumed 4x1792s 1024000 | 115.00 | 115.68 | -0.68 | 7 | 228.16 | 226.37 | +1.79 | 2.634 | 2.494 | 116.36 | 116.79 | 0.01 / 0.01 | 0/21 | 0 | 0 |
| steady single 1024000 | 112.48 | 109.83 | +2.64 | 0 | 221.37 | 221.19 | +0.18 | 1.627 | 1.092 | 113.10 | 110.48 | 3.52 / 1.95 | 0/21 | 0 | 0 |
| resumed single 1024000 | 114.12 | 111.25 | +2.87 | 2 | 224.10 | 224.32 | -0.22 | 1.726 | 1.078 | 115.30 | 112.15 | 0.98 / 0.92 | 0/21 | 0 | 0 |

- Bytes: 0 of 21 layer outputs differ off vs on in every cell. 6 back-to-back stress chunks a cell on the on side
  match the off side's digests. 0 program builds after warm-up.
- Layer 0 starts earlier in all 16 cells, by 0.10-0.65 ms (median 0.37).
- Single served entry (prefill_chunk with prev_token_ids): sync +1.93 / +2.85 (131072) and +2.64 / +2.87 (1024000).
  0-2 of 10 rounds are slower. The device-clock end moves by about the same (-2.1..-2.9 ms): layer 0 is 0.5-0.65 ms
  earlier, and layer 1's engram wait is shorter (3.8 -> 2.2 ms at 131072 steady). The single chunk's chain (hash +
  gather of 8192 rows, ~4.5 ms) is the critical path into layer 1, and it starts earlier. Back to back:
  +1.6 / +2.1 ms a pair at 131072, ~0 at 1M.
- Packed (4x2k, 8x1k, 4x1792s): sync -0.68..+1.25 ms, median +0.27, within the rounds' spread. Layer 0 is
  0.10-0.50 ms earlier, but at these shapes the packed chunk's later host-bound layers absorb most of that (DS41-507).
- Overall: sync median gain +0.45 ms over the 16 cells. b2b pair median +0.46 ms.
- Verdict: pays, on the single served entry. Packed is neutral within noise and bytes are identical; the change only
  removes host work. The owner decides from the A/B whether the packed side's ~0 is acceptable.

## Not done (scope)

- (3) "the single served path's embedding from the engine's device ids": already the case on the serving env.
  POS_DYNAMIC=on: adapter._run hands `model.reorder_ids` -> ServerIds to `model.embed`, and the reorder is the
  embedding's reader (NC.9). The stamps show reorder_ids called once and no host upload.
- The rest of begin_packed's host time (GluedCall / gather_hide.Hide 0.30-0.38 ms, window policy 0.07-0.49 ms, the
  ttnn ids issue 0.26 ms) is ttnn calls or Python state outside the chain's data. It is not ported here.
