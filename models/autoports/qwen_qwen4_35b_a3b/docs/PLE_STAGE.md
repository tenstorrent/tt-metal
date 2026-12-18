# PLE decode program (layer 1)

Files:
- `kernels/ple_layer.cpp`: the program (one source for NCRISC, BRISC and TRISC).
- `tt/fused/ple.py`: `PleLayer`, `PleHost`, weight packing, `golden_step`.
- `tests/test_fused_ple.py`: the device test.

It runs right before layer 1's attention program. It reads the hyper state `hin` and writes `hout`, using the same
layout as the GDN layer: [64, 8192] fp32 TILE sharded over the mesh (per chip [32, 8192], both halves identical).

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

## Design (per chip)

**64 workers.** Placement matches the LM head: 8 per DRAM bank on the bank's row (`lmhead.bank_rows`), with bank 0
read on NOC1.
- **Wk is split across the chips by stream pairs**: chip c computes key for streams 2c and 2c+1 only. Worker j owns
  hidden column tile j: Wk columns `(2c+q)*64+j` (q < 2) and Wv column j. Both chips compute val (it is needed in
  full for gv and cin on every chip).
- All of its DRAM traffic stays in bank j%8: weights, h, conv state, norm vectors, output.
- The weights are **bank-packed** at load time by `pack_ple_weights(wk, wv, c)` (cache key `L1.ple.dec_wpack_split`,
  sharded: each chip holds its own pack). Worker j's 192 bfp8 tiles are contiguous in bank j%8, k-major, 3 tiles per
  k-row. So the reads are 64 packets of 3264 B per worker, pipelined with transaction ids (KC=8 k-rows per chunk,
  4 chunks in flight).
- TRISC: 2 key accumulators + val in one DEST pass. It then builds one fp32 partial tile with its row-sums in the
  chip's columns (`sum key_s^2` in col s, `sum key_s a_s` in col 4+s, `sum h_s^2` in col 8+s for its 2 streams;
  `sum val^2` in col 12 on chip 0 only) via matmuls with constant E_c tiles. The other columns stay zero.

**8 leaders** (workers 8g) each sum the partials of workers 8g..8g+7 and send the result to the hub.

**Hub** at (10,9):
- Reads `emb` (64 tiles) and multicasts it to all cores. It is ready at ~11 µs.
- Sums the 8 leader partials into S (4 KB fp32).
- **Exchange**: NCRISC sends S to the other chip's hub over the fabric (2 fused write + atomic-inc packets of
  2 KB into a persistent L1 receive buffer, `PleLayer.rx`, parity slot `run(par)`; global semaphore reset by the
  receiver) and reads the other chip's S. The two S tiles have disjoint non-zero columns, so `S0 + S1` is exact and
  bit-identical on both chips. Measured cost ~1.5 µs (sent → received), plus any skew between the chips.
- Moves the K / P / Q / V columns into columns 0..3 (matmuls with selector tiles).
- Computes `sg` and `cs` per row and stream on the SFPU: rsqrt, sqrt, sigmoid, multiplies. Only columns 0..3
  matter, so every SFPU op runs on faces 0 and 2 (`VectorMode::C`), half a tile.
- Turns them into 8 column-broadcast tiles (column s → column 0) and multicasts those (32 KB).

**Worker tail.**
- While the hub works: `cp_s = w0 st0 + w1 st3 + w2 st6`.
- After the scalars arrive: `gv_s = val·sg_s`, `t_s = val·cs_s`, `cin_s = t_s·(1+wc_s)` (written to the state as
  bf16), `out_s = h_s + gv_s + silu(cp_s + t_s·(1+wc_s)·w3_s)`.
- **Exact fp32 residual.** h is read twice into two fp32 CBs: `cb_h` feeds the FPU (h², h·wqk: tf32 is fine for the
  norms), `cb_hd` is unpacked straight to DEST (`UnpackToDestFp32`, as are gv and cp). So `h + gv + silu(conv)` is
  summed on the SFPU in fp32 and h never passes srcA/srcB (which would round it to tf32).
- Writes hout (4 fp32 tiles) and state row 8 (4 bf16 tiles).

**Conv state** `Qwen4State.ple_conv[1]`, [9, 1, 32, 8192] bf16 TILE, oldest row first. This is unchanged, so prefill
and decode share it.
- Shift by copy: each worker reads its 9 × 4 state tiles (`PLE_SE=1`: before the weights) and writes rows 0..7 back
  from rows 1..8. Row 8 is written as cin. `PLE_WLATE=1` (default): the shift writes go after the partial send, in
  the window where DRAM idles during the hub math, not during the weight stream. B=32: 113-118 -> 104-108 µs.
- Cost: 4.7 MB read + 4.7 MB write per chip, which is 28% of the program's DRAM bytes.
- Without a mask, all 32 slot rows are computed and shifted. A slot's state must be (re)initialized by prefill when a
  request is assigned to it. Rows ≥ B never mix with active rows: every reduction is per row.

**Active-slot mask** (chunked prefill interleaved with decode).
- `active = active_tensor(md)` (tt/fused/common.py): persistent [1, 32] int32 RM, replicated, all ones at creation.
  `write_active(active, mask, md)` is a host copy, done only when batch membership changes. 1 = decode this slot.
- `PleLayer(..., active=active)`. Each worker's BRISC reads the 128 B page once and builds a 32-bit mask. Inactive
  slots keep all 9 conv-state rows bit-identical (no shift). Their hout rows are don't-care.
- All ones: the same full-tile path as without a mask. Partial mask: after the partial send (the leaders' TRISC
  frees `cb_st` only after the group sum), new row t is built in L1 slot t from old row t plus the active rows of old
  row t+1 (local NOC copies, one per face per run of consecutive active rows; ascending t, so slot t+1 is still
  old). Row 8 = old row 8 plus the active rows of cin. Then full tiles are written: inactive rows get their own old
  bytes back.
- Partial DRAM writes (32 B per face row) were tried first: correct, but +30 µs (≈140 µs). The L1 merge costs
  nothing.
- Test `MASK=1` (tests/test_fused_ple.py): random mask per step (19/32, 20/32, then 32/32). Inactive rows are
  bit-identical, active rows match the golden (out PCC 1.000000, shift exact). The perf loop runs with a 20/32 or
  30/32 mask: 106-112 µs at B=32, the same as all-active (104-108 µs). Logs: logs/ple/mask5.log.

**CBs / L1 per worker** (B=32 run prints it; was 922 KB before the split):
- Weights: 192 bfp8 tiles (209 KB), one-shot.
- emb: 64 bf16 (128 KB, shared).
- Partial receive slots: 8 + 8 fp32 (64 KB, shared).
- State: 36 bf16 (72 KB).
- The rest are small fp32 scratch tiles.

## Floor and measured results

**Floor.** Per chip, the DRAM bytes are:
- Wk half + Wv: 13.4 MB (was 22.3 MB before the split).
- Conv state read + write: 9.4 MB.
- h in + out (fp32) and emb: 2.2 MB.
- Total 25.0 MB, which is **48.9 µs at 512 GB/s**.

**Measured** (per-core stamps at 1.35 GHz, chip 0 / chip 1, B=32):

| version | log | done | vs floor |
|---|---|---|---|
| v1, bf16 h, full Wk per chip | `logs/ple/r3.log` | 137.7 / 126.4 µs | 2.1x / 1.9x (of 65 µs) |
| fp32 h, full Wk per chip | `logs/ple/fp32.log` | 140.9 / 139.0 µs | 2.2x (of 65 µs) |
| + Wk split, S exchange | `logs/ple/split.log` | 118.3 / 118.6 µs | 2.4x (of 48.9 µs) |
| + faces-only hub SFPU | `logs/ple/faces.log` | **115.5 / 118.7 µs** | 2.4x |

Breakdown of the last row (chip 0): emb multicast 12 µs; weight stream done median 66 / max 81 µs; partials at the
hub 88 µs; exchange done 90 µs; scalars multicast 99 µs (hub math ~9 µs, was ~13); done 115 µs (worker tail ~14 µs).
- B=1: 113.4 / 116.5 µs (same program; it always processes the 32-row tile).
- Untraced wall per launch ~185 µs including dispatch.

**Accuracy** (B=32, 3 consecutive steps, slots at golden positions 20 + 4r; B=1 at position 100):
- Output vs the fp32 golden (fp32 h, the device's own bf16 state): PCC 1.000000 (bound tightened to 0.99999), max
  abs error 0.0015 (B=32) / 0.0005 (B=1); vs the dump's `L1.ple_out_hyper`, PCC 1.000000.
- New state row (cin) PCC 0.99996 (bf16 storage).
- State shift is bit-exact. Both chips are bit-identical. No NaN, including the zero rows of inactive slots.
- Host n-gram ids equal the dump's `L1.ple_ngram_ids` at all 154 positions.

## Limits / next steps (in order of payoff)

1. **DRAM efficiency.** The weight stream ends at ~66 µs median / ~81 µs max for 13.4 MB + 4.7 MB state read
   (~250 GB/s); banks 0, 1 and 5 are the slow ones. The state shift is 9.4 MB of the 25 MB; a device-side ring index
   would remove the copy but changes the state format shared with prefill (kept as is, as asked).
   Read-NOC / order sweep (`logs/ple/sweep.log`, B=32, chip 0 / chip 1 done; per-bank max of "weights done"):

   | PLE_SE | RNB (banks read on NOC1) | weights done med / max | banks 0, 1, 5 vs rest | done |
   |---|---|---|---|---|
   | 1 (default) | 0 | 66 / 79 µs | 78, 79, 76 vs 66–72 | 113.2 / 111.9 µs |
   | 0 | 0 | 46 / 65 µs | 65, 63, 58 vs 49–54 | 113.3 / 109.3 µs |
   | 0 | 0, 1, 5 | 45 / 79 µs | 66, 79, 77 vs 48–54 | 116.2 / 114.8 µs |
   | 1 | 0, 1, 5 | 67 / 92 µs | 88, 86, 92 vs 64–73 | 128.5 / 127.1 µs |

   With the state read after the weights (`PLE_SE=0`) the weights alone stream at ~450 GB/s (median done 46 µs),
   but the state read then ends at ~79 µs, so the program ends at the same time: the total of 25 MB moves at
   ~310 GB/s either way, and banks 0, 1, 5 stay 10–15 µs behind. Moving banks 1 and 5 to NOC1 makes them slower. The
   defaults stay (SE=1, bank 0 on NOC1). The next things to try are other reader rows for banks 0/1/5 (as for the LM
   head's `BANKROWS`) and moving the state-shift writes (4.7 MB, overlapping the reads now) into the DRAM-idle tail.
2. **Serial tail after the last weight tile (~35 µs).** Partial matmuls (~5 µs), leader hop, exchange (~2 µs), hub
   math (~9 µs), scalar multicast, worker tail (~14 µs of full-tile FPU/SFPU ops: these are element-wise over all
   1024 values, so faces-only does not apply there).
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
# hin / hout: [64, 8192] fp32 TILE sharded (per chip [32, 8192])
ple = PleLayer(shared, L, B, hin, hout, emb, state.ple_conv[1])   # hin/hout as GdnAttnLayer's
host = PleHost(ref, li=1, ctx=state.ple_ctx, preload=True)        # ref: Qwen4Ref (host tables)
# per step (host, while layer 0 runs):
write_emb(emb, host.emb_step({slot: new_token, ...}), md)        # ids from (token, last 2 tokens), EOS segments
ple.run()                                               # in the trace, before layer 1's attention program
# run(par): exchange parity slot; 0 is enough inside the decode, alternate 0/1 for back-to-back launches
```

- `PleHost.ctx[slot]` holds the last 2 tokens (EOS-padded for a fresh request; `fresh(slot)` resets it). It is the
  same dict prefill keeps in `Qwen4State.ple_ctx`.
- `emb_step` advances `ctx` for the given slots and returns zero rows for the other slots.
- `write_emb` is a host-to-device copy outside the trace. The program reads `emb` from its fixed device address.
- Active-slot mask: `PleLayer(..., active=active_tensor(md))`, see "Active-slot mask" above.
- Env knobs, for experiments only: `PLE_KC`, `PLE_DFL`, `PLE_SE`, `PLE_WLATE`, `PLE_FID`, `RNB`.
- Reader rows (bank 0/1/5 imbalance), logs/ple/sweep2.log, with WLATE=1. Default `BANKROWS=0:2,4:5`: 105/110 µs.
  `0:8` 113/107, `1:8` 117/113, `5:8` 131. No change.
