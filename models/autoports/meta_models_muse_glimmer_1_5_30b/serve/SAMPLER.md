# Device sampler: temperature, top_k to 64, top_p, 64-bit seeds

The served default (temperature 1, top_p 0.95, top_k 64) must be drawn on the device: a step sampled on the host reads
back 16 x 202048 logits. Files: `tt/sampler.py` (the program), `tt/kernels/sampler/` (kernels; `core.hpp` is the
arithmetic), `tt/sampling_ref.py` (the same rule in Python: the reference, and the stand-in's sampler).

## Why not an existing one
- `models/common/sampling` + `ttnn.sampling`: bf16 values only (steps of 0.125 for logits in [16, 32): wrong
  probabilities, many false ties); correct for top_k ≤ 32 (our recipe needs 64); one random tile per call, seeded per
  program, not per request; several ops with their program gaps.
- GLM-5.3-Flash's megakernel (`mk_head.py`, `topk_select.cpp`): right structure (candidates picked where the logits are,
  merged, drawn in the program), but bf16 keys, soft-float weights, and a generator state per slot, which has to follow
  the request through slot moves and preemption.

## The rule
Best K = min(top_k, 64) by value (ties: lower id) -> softcap 20 tanh(raw s / 20) on those only (it keeps the order) ->
weights exp((v - v0) / T) as Q31 integers -> top-p: the shortest prefix reaching p, never empty -> one 32-bit draw,
Philox4x32-10 of (request seed, index of the drawn token). All integer after the fp32 inputs, so the four chips agree
without talking, and Python, C++ on the host and the kernels give the same token. The draw depends on seed and index
only: no state to move with a slot, and a preempted request goes on with the draws it would have had.
Against exact softmax: probabilities within 2e-5 (tests/test_sampler_ref.py).

## The program (one per chip, after the LM head)
1. **Logits cores** (26), all five RISCs: the maximum of each tile's row -> the row's owner core.
2. **Owner** (one core per row): the top_k best tiles by maximum contain all of the row's top_k best values (each of
   those values' tiles has a maximum at least as good). It reads only those tiles' 32 values and keeps the best top_k.
3. **Hub** (one core): the rows' lists in one packet (16 rows x 512 B = 8 KB) to the three other chips; the four lists go
   back to the owners.
4. **Owner**: merge, weights (five RISCs), draw, token -> `tokens` on the hub core; its position advances. An idle row
   (position -1) gives 0.

`tokens` is one L1 page per chip, replicated: the next step's embedding can read it in place, and the host reads one
chip's. Vocab padding: whole tiles, never scanned.

## Measured (QB2, tests/test_sampler_device.py)
Tokens: 14 random cases of 16 rows and 28 of 1 row, 3 steps each (normal, sharp, all-negative, tied, flat, clustered and
wide logits; seven recipes; idle rows): 0 differ from `sampling_ref.py`, all four chips alike.
Time per step, repeated back to back in a trace (synthetic logits, so with every one of the 64 candidates alive):

| rows | recipe | normal logits | peaked | all negative |
|---|---|---|---|---|
| 16 | T 1, k 64, p 0.95 | 142 us | 140 us | 128 us |
| 16 | greedy | 58 us | 58 us | 57 us |
| 1 | T 1, k 64, p 0.95 | 81 us | 104 us | 95 us |
| 1 | greedy | 26 us | 26 us | 26 us |

Parts, 1 row, recipe: scan ~4 us, choose tiles 37, their values 18, sort 6, exchange ~2, weights and draw 14. What made
the difference: the RISCs' L1 cache, off by default (`set_l1_data_cache<true>()`; 178 -> 142 us at 16 rows), and the
weights on five RISCs (33 -> 14 us). Left: only the owner's BRISC chooses; its four idle RISCs could share the passes
over the maxima (perhaps 25 us at either batch size, not tried), and the scan could run on the SFPU (perhaps 30 us at 16 rows).

## Using it
`Sampler(mesh, logits_cores=..., tiles=..., first_id=..., vocab_chip=51200, vocab=202048, owners=..., hub=...)`, then
`program(logits_address)` once and `run(program)` in the trace; `set_params`, `set_positions` on a reload only. Input
contract: fp32 tiles (16 or 8 rows high, `face_rows`), raw logits before the softcap, row = slot, same L1 address on all
logits cores, those cores in ascending id order. The logits cores, owners and hub must be distinct cores, and the
scratch it allocates is about 4.6 KB per logits core, 17.4 KB per owner and 64.5 KB on the hub at 16 rows. The hub opens link 0 to both neighbours, so nothing else may hold those connections
while it runs. Prefill's last token: the same program with one row.
Inside a persistent decode program: `scan()` can run on the stream cores' RISCs as soon as the head's last tile is packed,
and owner and hub become loops; the buffers between cores of one chip then need the hub's two-parity scheme as well.

## Penalties, if they are ever wanted on the device
Host today (`supports_device_penalties` False): the recipe has none, and only requests that set them pay. The route:
the penalised ids of a row are few (its distinct tokens), so nothing need be stored per vocab entry. Before the scan, the
core holding id i patches that one fp32 word: softcap, penalty from its count, inverse softcap (integer code beside
`tanh_q30`). Owners send each drawn token to the core that holds it, which appends (row, id, count) to its list; a reload
writes the lists. Cost: about one L1 read-modify-write per distinct token of a row, spread over 104 cores. The LM head
rewrites its output every step, so nothing has to be undone. Selection, exchange and draw stay as they are. Logprobs
need the sum over the whole vocab and stay on the host.
