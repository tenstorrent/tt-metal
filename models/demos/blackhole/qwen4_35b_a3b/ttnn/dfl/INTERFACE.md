# Dflash2 wide-round interface (K-0, FROZEN, IFACE_VERSION 1)

Code: `ttnn/dfl/iface.py` (pure python + numpy; import `models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl.iface as I`).
Tests: `tests/test_dfl_iface_no_device.py` (94 golden cases; mock env, host only).
Source of truth for the dataflow: `qwen4_program/DFLASH2_PLAN.md` section 2; this file freezes what the tracks may assume.
Tracks import `iface`; none edits it. A change is a request (section 9), not an edit.

## 0. Geometry
`Cfg(B, K)`: B users x W = K + 1 rows (row 0 = anchor `x` at position p, rows 1..K = drafts `d_1..d_K` at p + 1..p + K), B W <= 32, users-per-pair h = ceil(B/2), h W <= 16.
Compile targets (`compile_cfg`): `SERVED = (4,3) (4,4) (4,5) (4,7) (8,3)` i.e. K in {3, 4, 5, 7} (W = 4 | 5 | 6 | 8) at B = 4, K = 3 only at B = 8 (W = 8 at B = 8 is 64 rows: no program supports it). `QWEN4_WIDE=<W>` (W in 4, 5, 6, 8; `wide_from_env`) selects it; unset = the production MTP k = 1 path, every wide path off.
`K = 1` (today's round) is NOT a compile target of this contract; the generic helpers (`roles`, `chain_*`, `ple_*`) accept W = 2..8 and are bit-equal to `mtp_k` at W = 2..4 (tests).

## I1 Row / lane layout
- **Compact carrier [32, .]**: row r = `j B + u` (`compact_row`), live rows 0..B W - 1. **Padded rows (>= B W): `pad_compact` / `PAD_SOURCE_ROW` replicate compact row 0 in the HOST-built data only** (ids, positions, flags). The no-extra-expert guarantee does NOT come from that: a padded row has no lane, its attention output is 0 from layer 0 on, so its hidden state stops being a clone of row 0 and it would route by its own junk (extra experts on the busiest chip: the WP5 finding). It comes from the MoE front routing every padded row by compact row 0's logits (K-C, D-714, `fused/moe_front/wide.py`): `FrontOpts.live_tokens = B W` (suffix fold; B W = 32 = (4,8) and (8,4) has NO padded row, live_tokens = 32 = off), or the per-round row table (`wide.source_table`, also folds the rows of idle lanes; levers branch only), or the 0/1 fill matmul generalised from 2 B to B W (`wide.fill_matrix`). Their idx / scores are then row 0's bit for bit; under the fold their x_rows / shared outputs are junk, never read, and (y, taps) of those rows are garbage, but they must stay FINITE (the lane permutations and `RowShift` are 0/1 matmuls: 0 x Inf = NaN). K-H arms the fold for every layer incl. the draft layer; `V2Ctx.fold_dead` / `dead_fill_matrices` hard-code 2 B today and need B W.
- **QSA lanes** (pair 0 = users 0..h-1, pair 1 = the rest): lane tile row of (user i of the pair, row j) = `16 pair + W i + j` (`lane_row`); `lane_to_compact` [32] (-1 = dead lane), `lane_perm_matrix`, `lane_positions` (user u row j at `pos[u] + j`, dead 0). B = 4, W = 8 fills each pair's 16 lanes exactly; B = 8, W = 4 too.
- Verify input ids: uint32 [32] = `pack_ids(x [B], d [B, K])`; results back to [B, W] with `unpack_rows`.

## I2 Verdict + commit
- `y[u, j]` = target argmax after row j (the token for position p + j + 1). Draft i (1-based) accepted iff `y[u, i-1] == d[u, i-1]`, all earlier accepted, and `i <= num_valid[u]` (a dummy / absent draft never counts; a fresh row with `num_valid = 0` is a forced-reject round, adv 1). `a` in [0, K], **`adv = a + 1` in [1, W]** = the plugin's `accepted_counts`; the user emits `y[u, :adv]`, next anchor `x' = y[u, a]` at `p' = p + adv`; consumed tokens = `[x, d_1..d_{adv-1}]` (`consumed_tokens`: what the PLE n-gram context and the KV hold; x' is not among them). `verdict`, `accepted_drafts`.
- `check_accepted_counts`: counts in [1, W] on live lanes; if the device ADV exists it must equal the plugin's counts, else **`AdvMismatch`** (the chained-verify contract: raise, never repair).
- **GDN conv ring**: roles `[A, B, C, W1 .. W_W]` = **W + 3 pages (11 at W = 8)**; A, B, C = history rows t-3..t-1, `W_j` = conv row of round row j - 1; step j reads `seq[j..j+2]`, writes `seq[j+3]`; after the verdict the ring is `(seq[adv], seq[adv+1], seq[adv+2])` (`ring_after`); the in-place device order is `chain_ring` (A', then B', then C'), flags `commit_flags`: `ge[m] = adv >= m` (m = 2..W), `eq[m] = adv == m` (m = 1..W-1). **State**: snapshots S_1..S_{W-1}, S_W = live state; commit = S_adv (`chain_state`).
- **PLE 9-slot ring, dilation 3**: slot of position t = t % 9; row c taps positions p + c - 9, p + c - 6, p + c - 3 (`ple_tap_plan`: ring slot `(p + c + 3 i) % 9`, or `("stash", c - back)` for a same-round row: at W = 8 rows 3..7 tap one, rows 6 and 7 two). **Commit rule: write row c into slot `(p + c) % 9` iff `adv >= c + 1`** (`ple_write_slots`); the test runs random rounds on the 9-slot ring for W = 2..8 and a negative control (commit all rows) fails.

## I3 TAPS
`[5, 32, 2048]` bf16 (`taps_shape`, 655,360 B), persistent, replicated on the 4 chips, DRAM, stable address allocated before any trace capture (D-177). Tap k in `TAP_TARGET_LAYERS = (19, 23, 27, 31, 35)` = the `block` returned by `hc_read("attn")` of layer k + 1 (`TAP_READ_LAYERS = (20, 24, 28, 32, 36)`, candidate A `post_next_hc_mix`). Row r = verify row r (compact layout, `taps_user_rows` extracts [5, W, 2048] in row order); padded rows and the rows of rejected drafts are written too (never read as context). The draft's `fc` input is tap-major per row: `fc_input` [5, m, 2048] -> [m, 10240].

## I4 Draft ring
- Content: per layer (5) and kv head (2), RoPE'd K and V of the fused context `hidden_norm(fc(taps))` of the last tokens: `KV_BYTES_PER_TOKEN = 5120`, bf16. Window 2048 (row at position q sees keys with 0 <= q - k < 2048; the anchor row sees **2047** context keys + itself in-block; the anchor's own position is not in the ring).
- Layout: **RS = 2080 slots** per (layer, lane, kv head), slot = position % RS; TP4: chips (0, 1) hold kv head 0, (2, 3) kv head 1 (`kv_head_of_chip`); 21,299,200 B per chip at B = 4. `DLEN[B]` int32 = positions appended (= the next anchor position).
- **Append = write all W rows of the lane at slots `(p + j) % RS` (`ring_append_segments`: one or two contiguous writes), then `DLEN += adv`.** Rows j >= adv are garbage at positions >= DLEN: visibility is bounded by DLEN (not slot content), the next append overwrites them before DLEN reaches them. Nothing speculative is stored (the block's own K/V are per-round scratch): **no rollback exists but the counter.** `draft_ctx_range(anchor, j, dlen)` is the visible context.
- Proven minimum `ring_min_slots(W) = 2048 + W - 2` (2054 at W = 8); 2080 stands. `DraftRing` is the host model; the tests run random-adv rounds (adv = 1 worst case) at the minimum, show one slot less breaks, and run > 2 x RS tokens at every served (B, K).
- Lifecycle: `reset_state` / `reset_fast` / lane release -> DLEN = 0 (`DraftRing.reset`). **Record** (prefix-cache tail record carry) = the slot-order ring image of the lane (RS x 5120 = 10,649,600 B all heads) + DLEN; restore = one copy + `DLEN = P_r` (`snapshot` / `restore`); then decode / the resumed prefill appends.
- Draft block: ids `x` then MASK (`MASK_TOKEN_ID = 248077`) x K (`draft_block_ids`), embeddings from the target table, query position of row j = p' + j. In-block attention, the 2-tap grouped conv and the selector walk are causal, so a K-row block is the exact prefix of the 7-row block (AL(K) = 1 + sum_{i<=K} P(a >= i)). Selector: top-16 per row (ties -> lower id), rank 256, greedy walk; constants `SELECTOR_TOP_K`, `SELECTOR_RANK`.

## I5 GDN row kernel (K-A)
One launch per layer for the W rows of a user. In: `S_0` fp32 [128 x 128] per (lane, head), conv pages A, B, C. Out: per-row `o_j`, conv pages W1..W_W, **snapshots S_1..S_{W-1}** (variant V1; S_W is the live state in place; V2 deferred write-back keeps `S_0` + pending records and replays at the next prologue, chosen by G-A0b). **Snapshot slot of (lane, adv, head) = unit index `((lane (W - 1) + adv - 1) 8 + head)` x 64 KB from the layer's snapshot base (`snapshot_index`; dense, base + stride per layer so the commit table stays O(1) words per layer).** 440,401,920 B per chip at B = 4, W = 8 over 30 layers (`snapshot_bytes_per_chip`). Bit-exactness reference: the serial `gdn_step` chain on integer views.

## I6 Adapter / plugin
- Verify block `[B, W]` tokens / start_pos; live user: `start_pos[u, j] = p + j`, dead user: -1 in every row (`check_verify_block`). Plugin untouched (already generic in K).
- `accepted_counts` [B] in [1, W]; `propose_draft_tokens` returns `DraftOutput([B, K] int32, num_valid [B] in [0, K])` (`check_draft_output`).
- `spec_plan_fields(cfg)`: `effective_k = K`, `lanes_per_request = W`, `accept_modes = ("argmax_ids",)`, `drafter_state = "internal"`, `k_by_rows = ((B, K),)`, `extra_bytes_per_seq` = ring record + V1 snapshots (model-owned, allocated at build), `supports_narrow_decode = False`; `supports_async_decode` stays False.
- **D2H buffer, one int32 read per round: `X' [B] | D' [K B, compact: proposal i of user u at (i-1) B + u] | ADV [B] | Y [32]`** = 68 words at B = 4, K = 7 (`d2h_words`, `pack_d2h`, `unpack_d2h`). Its first B W words ARE the next round's verify ids (`next_ids` == `pack_ids(x', d')`): the host or K-B2 builds round n+1's ids with one copy.

## 8. Plan deltas found while freezing (DFLASH2_PLAN.md text unchanged; these supersede it)
1. Module path: `ttnn/dfl/iface.py`, not `ttnn/wide/spec.py`; `mtp_k.MAX_K` is NOT lifted (K-0 touches no existing model file). Consumers use `iface` (generic in W, bit-equal to `mtp_k` at W <= 4); K-H / K-B decide when `mtp_k` is retired.
2. Conv ring pages = W + 3 = K + 4 = **11** at K = 7 (plan: "k + 3 = 10"); production k = 1 already has 5 (A B C W1 W2).
3. Draft ring minimum is 2048 + W - 2 = 2054 at W = 8 (plan: 2056); RS = 2080 unchanged. Anchor row sees 2047 context keys.
4. GDN snapshots are dense, W - 1 slots per lane (plan: "(lane W + j)" stride); matches the 441 MB budget.
5. D2H buffer order `X' | D' | ADV | Y` (plan: Y first); same 68 words, but the prefix is the next verify ids.
6. Compile set: K in {3, 4, 5, 7}; W = 8 only at B = 4; B = 8 only K = 3.

## 9. Change requests
A track that needs a different value files a line here (what, why, number) and the K-H owner bumps `IFACE_VERSION`; receipts covering `iface.py` go stale on any edit (plan section 1).
