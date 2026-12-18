# PLE decode program (layer 1)

Files:
- `kernels/ple_layer.cpp`: the program (one source for NCRISC, BRISC and TRISC).
- `tt/fused/ple.py`: `PleLayer`, `PleHost`, weight packing, `golden_step`.
- `tests/test_fused_ple.py`: the device test.

It runs right before layer 1's attention program. It reads the hyper state `hin` and writes `hout`, using the same
layout as the GDN layer.

## Math (per user row r, from `reference/qwen4_ref.py ple()`)

1. `emb` [2048]: 16 n-gram rows × 128, gathered on the host.
2. `key = emb @ Wk` [8192 = 4 streams × 2048] and `val = emb @ Wv` [2048].
3. `d_s = <rms1p(key_s, wk), rms1p(h_s, wq)> / sqrt(2048)`, then `gate_s = sign(d) sqrt(max(|d|, 1e-6))` and
   `gv_s = sigmoid(gate_s) val`.
4. `cin_s = rms1p(gv_s, wc)`, then `conv = w0 st[0] + w1 st[3] + w2 st[6] + w3 cin`.
5. `out = h + gv + silu(conv)`. The state becomes `[st[1..8], cin]`.

The kernel uses these identities:
- **d.** `d_s = (sum_c key_c h_c (1+wk_c)(1+wq_c)) · rk_s · rq_s / sqrt(2048)`, where
  `rk/rq = rsqrt(mean(x_s^2) + eps)`. So each core only needs partial sums over its own channels: `sum key^2`,
  `sum key·h·(1+wk)(1+wq)`, `sum h^2`, `sum val^2`.
- **cin norm.** `mean(gv_s^2) = sigmoid(gate_s)^2 · mean(val^2)`, so `cin_s = val · cs_s · (1+wc)` with
  `cs_s = sg_s · rsqrt(sg_s^2 · mean(val^2) + eps)`.
- **Gate.** The device computes `gate = d · rsqrt(sqrt(d^2 + 1e-12))`. This equals the reference for |d| ≥ 1e-6.
  Below that, both give |gate| ≤ 1e-3 and sigmoid ≈ 0.5.

## Design (per chip; both chips do identical work, so there is no exchange)

**64 workers.** Placement matches the LM head: 8 per DRAM bank on the bank's row (`lmhead.bank_rows`), with bank 0
read on NOC1.
- Worker j owns hidden column tile j of all 4 streams: Wk columns `s*64+j` and Wv column j.
- All of its DRAM traffic stays in bank j%8: weights, h, conv state, norm vectors, output.
- The weights are **bank-packed** at load time by `pack_ple_weights` (cache key `L1.ple.dec_wpack`). Worker j's 320
  bfp8 tiles are contiguous in bank j%8, k-major, 5 tiles per k-row. So the reads are 64 packets of 5440 B per
  worker, pipelined with transaction ids (KC=8 k-rows per chunk, 4 chunks in flight).
- TRISC: 4 key accumulators in one DEST pass, then val. It then builds one fp32 partial tile with the 13 partial
  row-sums in columns 0..12 (matmul of each squared/product tile with constant E_c tiles).

**8 leaders** (workers 8g) each sum the partials of workers 8g..8g+7 and send the result to the hub.

**Hub** at (10,9):
- Reads `emb` (64 tiles) and multicasts it to all cores. It is ready at ~11 µs.
- Sums the 8 leader partials.
- Moves the K / P / Q / V columns into columns 0..3 (matmuls with selector tiles).
- Computes `sg` and `cs` per row and stream on the SFPU: rsqrt, sqrt, sigmoid, multiplies.
- Turns them into 8 column-broadcast tiles (column s → column 0) and multicasts those (32 KB).

**Worker tail.**
- While the hub works: `cp_s = w0 st0 + w1 st3 + w2 st6`.
- After the scalars arrive: `gv_s = val·sg_s`, `t_s = val·cs_s`, `cin_s = t_s·(1+wc_s)` (written to the state as
  bf16), `out_s = h_s + gv_s + silu(cp_s + t_s·(1+wc_s)·w3_s)`.
- Writes hout (4 tiles) and state row 8 (4 tiles).

**Conv state** `Qwen4State.ple_conv[1]`, [9, 1, 32, 8192] bf16 TILE, oldest row first. This is unchanged, so prefill
and decode share it.
- Shift by copy: each worker reads its 9 × 4 state tiles (`PLE_SE=1`: before the weights) and writes rows 0..7 back
  from rows 1..8 while the weights stream. Row 8 is written as cin.
- Cost: 4.7 MB read + 4.7 MB write per chip, which is 28% of the program's DRAM bytes.
- All 32 slot rows are computed and shifted, active or not, just like the GDN conv state. A slot's state must be
  (re)initialized by prefill when a request is assigned to it. Rows ≥ B never mix with active rows: every reduction
  is per row.

**CBs / L1 per worker: 922 KB.**
- Weights: 320 bfp8 tiles (348 KB), one-shot.
- emb: 64 bf16 (128 KB, shared).
- Partial receive slots: 8 + 8 fp32 (64 KB, shared).
- State: 36 bf16 (72 KB).
- The rest are small fp32 scratch tiles.

## Floor and measured results

**Floor.** Per chip, the DRAM bytes are:
- Wk + Wv: 22.3 MB.
- Conv state read + write: 9.4 MB.
- h in + out and emb: 1.6 MB.
- Total 33.3 MB, which is **65 µs at 512 GB/s**.

Splitting Wk by stream pairs across the chips (plus a tiny exchange of d) would cut 8.9 MB and lower the floor to
~48 µs. That is not done in v1.

**Measured.** B=32, chip 0 / chip 1, `PLE_SE=1` (`logs/ple/r3.log`); per-core stamps at 1.35 GHz:

| part | chip 0 | chip 1 |
|---|---|---|
| emb read + multicast | 11.9 µs | 12.1 µs |
| weight stream done (median / max) | 78 / 98 µs | 76 / 91 µs |
| partials at the hub | 112 µs | 101 µs |
| scalars multicast done (hub math ~12 µs) | 124 µs | 113 µs |
| **done, hout + state written** (worker tail ~12 µs) | **137.7 µs** | **126.4 µs** |
| vs 65 µs floor | 2.1x | 1.9x |

- Untraced wall time per launch is ~530 µs; that is dispatch overhead and goes away in a trace.
- `PLE_SE=0` (state read after the weights) gives 132.6 / 129.2 µs.
- **B=1** costs the same as B=32: the program always processes the full 32-row tile. Measured 134.5 / 130.6 µs
  (`logs/ple/b1.log`).

**Accuracy** (B=32, 3 consecutive steps, slots at golden positions 20 + 4r; B=1 at position 100):
- Output PCC 0.999998 vs the fp32 golden on the same bf16 inputs and the device's own state. Max abs error 0.002;
  vs the dump's `L1.ple_out_hyper`, PCC 0.999997.
- New state row (cin) PCC 0.99996 (bf16 storage).
- State shift is bit-exact. Both chips are bit-identical. No NaN, including the zero rows of inactive slots.
- Host n-gram ids equal the dump's `L1.ple_ngram_ids` at all 154 positions.

## Limits / next steps (in order of payoff)

1. **DRAM efficiency (~350 GB/s effective).**
   - Banks 0, 1 and 5 finish 10–15 µs after the others.
   - The state shift adds 9.4 MB. A device-side ring index would remove the copy, but it changes the state format
     that prefill shares, so v1 does not do it.
   - Splitting Wk across the chips would remove 8.9 MB.
2. **Serial tail after the last weight tile (~40 µs).**
   - Partial matmuls, leader hop, hub SFPU chain (~12 µs), scalar multicast, and the worker tail (~12 µs: ~40 tile
     ops plus writes).
   - The SFPU work runs on full 32×32 tiles although only 4 columns matter. Using face 0/2 vector modes or packing
     the 128 per-row values into fewer faces would roughly halve it.
3. **Host table gather.**
   - The 41 GB layer-1 table is read through mmap. A random row not in the page cache costs a disk read: **~70 ms
     for a 32-user step** (512 rows); it drops to ~2 ms once the rows are in the page cache.
   - `PleHost(ref, preload=True)` copies the table into RAM (41 GB, ~28 s at startup). After that a 32-user
     `emb_step` takes **0.6–0.8 ms** (ids 0.3 ms plus gather), which is within layer 0's time.
   - Serving should preload.

## API

```python
from tt.fused.gdn_layer import GdnShared
from tt.fused.ple import PleHost, PleLayer, emb_tensor, write_emb

emb = emb_tensor(md)                                    # persistent [32, 2048] bf16 TILE (replicated)
ple = PleLayer(shared, L, B, hin, hout, emb, state.ple_conv[1])   # hin/hout as GdnAttnLayer's
host = PleHost(ref, li=1, ctx=state.ple_ctx, preload=True)        # ref: Qwen4Ref (host tables)
# per step (host, while layer 0 runs):
write_emb(emb, host.emb_step({slot: new_token, ...}), md)        # ids from (token, last 2 tokens), EOS segments
ple.run()                                               # in the trace, before layer 1's attention program
```

- `PleHost.ctx[slot]` holds the last 2 tokens (EOS-padded for a fresh request; `fresh(slot)` resets it). It is the
  same dict prefill keeps in `Qwen4State.ple_ctx`.
- `emb_step` advances `ctx` for the given slots and returns zero rows for the other slots.
- `write_emb` is a host-to-device copy outside the trace. The program reads `emb` from its fixed device address.
- Env knobs, for experiments only: `PLE_KC`, `PLE_DFL`, `PLE_SE`, `PLE_FID`, `RNB`.
