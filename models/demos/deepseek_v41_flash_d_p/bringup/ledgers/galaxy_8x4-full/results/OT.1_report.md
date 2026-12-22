# OT.1 fix.1: packed history gather past a slot's capacity (STOPPED: the fix is outside this brief's paths)

## Cause
KC.1's `test_long_golden_packed_l02` (four 2048-token segments, each at 522240 of a 524288-token slot, chunk 8192)
fails in `tt/history_gather.owned_tails_prepare` (:979-981). `nb = ceil((st + chunk) / chunk)` treats every segment as
a whole chunk, so it gives 65 periods x M = 128 rows = 8320 rows. The slab has 8192 rows. The segment's real end is
522240 + 2048 = 524288, which needs ceil(524288 / 8192) = 64 periods = 8192 rows. That fits exactly.

The overseer note says "the rest of the owned path already knows it". The code says otherwise. The same `start + chunk`
end is computed in five places, and a fix in `history_gather.py` alone cannot pass the gate:

| site | file (allowed?) | what it computes |
|---|---|---|
| owned tails, host | `tt/history_gather.py:979` (yes) | `nb = ceil((st + chunk)/chunk)`: the failing assert |
| gather-engine table | `tt/gather_hide.py:754` (no) | `e_tents` with the same `nb`; `_e_tails` (:1021) asserts `owned_tails_prepare`'s rows == `e_tents` (GE.1) |
| non-engine tails | `tt/gather_hide.py:560` (no) | same `nb` for `tail_prepare` |
| reader | `tt/sparse_attention.py:188` (no) | `_compressed`: `nb = ceil((start + chunk)/chunk)`, `assert nb*stripe <= ckv.rows` (rows = 64 stripe here, so it fails next), then `gather(ckv, nb*stripe/r, start)`; called with `r.start` only from `tt/packed_glued.py:1426` (KC.1's uncommitted file, frozen by the brief) |
| gather engine, device | `ttnn/ttnn/bringup/ds41/gather_engine/device/kernels/engine_derive.cpp:84` (yes) | D_TAIL `hi = (c + 1 + (start % C > 0)) M` from the header's actual_start; the header also carries actual_end (`hw[3 + 4 seg]`), which it does not read |

A change to `history_gather.py` alone breaks traffic that passes today. Take a segment at st = 6144 with 2048 tokens:
the old formula gives nb 2, the segment end gives nb 1, so the GE.1 assert in `gather_hide._e_tails` fires on every
packed chunk with such a segment (the served isolation, determinism and compress_kv_served units). If `history_gather`
is only clipped to the slab, the reader's assert in `sparse_attention._compressed` fails instead. So the edit that
passes the gate needs files this brief does not allow (`gather_hide.py`, `sparse_attention.py`, and the frozen
`packed_glued.py`). I changed no code (agent rule 2).

## The fix (for the next brief: allow tt/gather_hide.py, tt/sparse_attention.py, tt/packed_glued.py:1426 or an equivalent call site)
Each entry's end is its segment's end, `e = min(st + chunk, SegRun.run_end)`; `run_end` (packed_device.py:116) is
PREFILL_END of the segment. Then `nb = ceil(e / chunk)`. A whole-chunk segment and a single request have
e = st + chunk, so their bytes stay identical.
1. `OwnedGroup` gains `ends` (from `r.run_end` in `owned_group`, beside `starts`). `owned_tails_prepare` uses
   `nb = ceil(end / chunk)`.
2. `gather_hide.py:560` and `:754` use the same end (`r.run_end`, `g.ends`).
3. `sparse_attention._compressed(ckv, start, end=None)`: `nb = ceil((end or start + chunk) / chunk)`.
   `packed_glued.py:1426` passes `r.run_end`. The `loc <= rows` assert then holds.
4. `engine_derive.cpp` D_TAIL: when the entry reads a header segment, `hi = ceil(actual_end / C) * m` (header word
   `hw[3 + 4 seg]`, already sent every chunk, so serving rule 20 holds and no program rebuilds). It keeps the current
   formula for SEG_VALUE (a single request: end = start + C).
5. An isolation test that reaches the new branch: a 4x2k packed chunk with one segment at st % C = 6144 (end on a
   period boundary). It must give the same output as before, because the dropped period holds rows past the segment's
   end, which nothing reads.

The rows dropped are always past the segment's end: never written in this chunk, never selected by top-k (the causal
limit). So the fix moves fewer bytes and does not change the attention output.

## 512k accuracy numbers per request
None. No device run: the gate cannot pass with the allowed paths, and running it would only reproduce the recorded
failure (log: runs/galaxy_8x4-full/run1/logs/KC.1.units.shared/KC.1_test_long_golden_packed_l02.log, AssertionError
(8320, 8192) at history_gather.py:981).

## Serving reach
Any packed segment whose st + chunk passes its slot's capacity hits this, as does a request's last partial chunk at a
non-chunk-aligned start in a full slot (the same `_compressed` formula). It is a crash (an assert), not a silent error.
