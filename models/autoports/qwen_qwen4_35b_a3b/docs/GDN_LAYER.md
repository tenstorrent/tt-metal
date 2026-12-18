# GDN attention half: speed (kernels/gdn_layer.cpp, kernels/gdn.hpp, tt/fused/gdn_layer.py)

Times are chip0 ticks at 1.35 GHz from tests/test_fused_gdn_layer.py (chip0 starts ~7 us after chip1, so its end
is the one that counts). "end" = HC hn written.

## Results

| config | end before | end now | worst-user state PCC |
|---|---|---|---|
| EMB0 B1 | 150.4 us | 128.7 us | 0.9999996 |
| EMB0 B32 | 729.7 us | 561.2 us | 0.999998 |
| EMB1 B1 | 194.3 us | 170.5 us | 0.9999956 |
| EMB1 B32 | 761.3 us | 597.4 us | 0.9999915 |

Whole model (B=1 CTX=4096 PROG=1 time_decoder, logs/time_dec_gdn7.log): GDN halves 142-143 us in the model (were
166), L0 185 us; step 11.80 ms, DRAM util 0.347 (was 12.74 ms, 0.32; QSA also moved 278 -> 260 us meanwhile).

## B=1: projection weight stream

Before: projection weights ready at 111k ticks (HC cores) after GO at ~29k: 17.9 MB per chip (13.4 MB wp + 4.5 MB
wo) in 61 us = ~293 GB/s, all on NCRISC's NOC1.

| variant | weights ready (ticks) | end (ticks) |
|---|---|---|
| NOC1 only, no chains | 111k | 197k |
| read chains, k = 2/3/4 streams per bank | 112-117k | 196-200k |
| 1/4 of chunks on NOC0 | 99k | 191k |
| 1/3 on NOC0 | 98k | 191k |
| 2/3 on NOC0 | 103k | 187k |
| **1/2 on NOC0 (default)** | **87-89k** | **174k** |

- Read chains (a token per bank so only k readers per bank are in flight; `read_chains`, GDN_CHAINS=k) give
  nothing: the limit is not the number of streams per bank. Kept in the code, default off.
- Splitting the chunks of every blob 1:1 over both NOCs (`rd_on/rd_den`, GDN_RD_SPLIT) is the gain: ~400 GB/s
  effective from GO. Weights now arrive at 87k = 64 us, xf at the same time; the remaining time from GO is
  17.9 MB / ~430 GB/s. Floor at 475 GB/s: ~38 us of stream after GO (GO itself at ~21 us is set by the HC mix
  weight reads, which have priority).
- Early wp read on the HC cores (before GO): not done. It would compete with the HC mix weights, which are on the
  critical path to GO, and the stream is already near the DRAM rate once it starts.
- Projection tiles off the HC cores: not needed now; HC and proj-only cores finish their weights at the same time
  (the 1:1 split balanced them).
- Per-chip bank maps: chip0 (the late chip) already uses the right map (the mesh-level query returns chip0's), so
  per-chip maps can only move chip1, which finishes ~7 us earlier anyway: no step gain. Not applied to MoE for the
  same reason.
- Proj compute (xf -> proj sent) is ~19-20k ticks for 2-3 output tiles x 64 K tiles: HiFi2 vs HiFi4 measured the
  same (unpack/issue bound, ~100 ticks per matmul_tiles call), so HiFi4 stays (GDN_MM_HIFI4=0 for HiFi2).

## B=32: per-user state update

Per user on one core (one core per v-head): 24.7k ticks before, 18.2k now (B=32 users phase 791k -> 582k ticks).
User 0 phases now (ticks): A/V 1.0k, t1/dec 2.3k, kc/gram 1.7k, M 2.4k (was 3.6k), U 2.6k, O 1.8k,
S update 5.7k (was 11.3k).

Change: dec = exp(g) is one scalar per user. The unpack thread reads it from the sc tile
(`read_tile_value`, mailbox to math/pack) and it is applied as an SFPU immediate (`mul_unary_tile`), instead of a
tile copy + column broadcast per DEST batch. That frees the DEST slot, so the S update runs in 4 batches of 4 fp32
tiles instead of 8 batches of 3. Gotcha found on the way: the SFPU init changes math address modes, so
`matmul_init` must follow it again before the next matmul (M step); without that, state PCC fell to 0.9995.

Not done, with bounds:
- Splitting a head's users over 2-3 cores: there are no free cores (110 used, the matmul cap), and the projection
  cores that idle during the S phase have ~52 KB of L1 left above the CB stack; a helper needs S/sv/sn (>= 192 KB
  single-buffered) plus the constant tiles. LayoutAlloc cannot alias CBs, so this needs a CB-lifetime redesign.
- 7-tile full-sync DEST batches: full sync is kernel-wide and would cost the other roles their pack/math overlap.
  With dec as an immediate, 4-tile half-sync batches already take most of that gain (11.3k -> 5.7k).
- S DMA overlap: S for user b+1 is already read while user b computes (cb_S holds 2 users); compute-bound.
- Next lever: the remaining ~12.5k ticks per user are many small matmuls and reconfigs per user (selection-matrix
  matmuls Q32_b/R32_b/P32_b). Batching steps 1-2 over all users would remove most of them.

### Per-user step, second pass (MoE job 8)

- dec = exp(g_b): `dec_tile()` computes exp(gb tile 0) once per layer into cb_t1. Column 0 of that tile holds
  exp(g_b) for every user row, and each user reads its element [b, 0] with `read_tile_value` as an SFPU immediate.
  This drops 2 selection matmuls, the E0 matmul, the exp and the copy per user. The sc tile 1 (beta at [1, 0]) is
  now packed directly by R32_b.gb1.
- The M, U and O steps run in fewer DST batches, with one init per op type: M and O take all 4 tiles in one batch,
  U takes 2 tiles plus the beta tile per batch. The A/V and kc transpose steps are also in one batch each (no
  measurable change).

User 0 phases (ticks): A/V 1.1k, dec 0.5k (was 2.3k), kc/gram 1.7k, M 2.3k, U 2.2k (was 2.6k), O 0.9k (was 1.8k),
S update 5.7k. B=32 user phase 582k -> 473k ticks. Layer end (AR links) at B=32: 758k -> 643k ticks; EMB=1 B=32 ->
692k. B=1 unchanged (165k). All checks PASS at B=1, 17, 32, EMB=1 and MASK=1.
Next: the S update (5.7k, 16 fp32 tiles: copy, dec scale, kc.U, pack) is now 39% of a user.

## Active-slot mask (serving)

`GdnAttnLayer(..., active=tt.fused.common.active_tensor(md))` (A_ACT = common arg 217; 0 = all active). Proj and
GDN BRISCs read the mask page once (cb_act). GDN cores: an inactive user's cb_sn is popped and not written, so S
stays as it is. Proj cores: per conv channel tile the new taps are merged in L1 (tap2' = x|T2, tap1' = T2|T1,
tap0' = T1|T0, active rows from the new value, inactive rows from the old tap), then full-tile writes as before
(as ple_layer). Hyper-state rows of inactive slots are don't-care.
Test MASK=1 (random mask, slot 0 active): inactive S and conv rows bit-identical on both chips, active rows match
the golden as before, at B=1, B=32 and EMB=1 B=32. Cost: none measurable (B=32 end 757.8k vs 758.1k ticks).

**Inactive users skip the state step (job 11, 9aea7cf681f).** Before, only the S write was skipped: the S read and
the per-user compute (~11 us per user on each v-head core) ran for all B users, so a B=32 program with 1 active slot
cost the same as with 32 (493 us in trace vs 153 us at B=1).
- Now NCRISC reads the mask page into cb_act (all ones without a mask) and reads S only for active users.
- TRISC reads the mask from cb_act (read_tile_value) and runs `user_step2` only for active users; `first` is the
  first active user.
- BRISC waits for the same page and writes and pops cb_sn only for active users.
- If no user is active, user 0 runs (its S is not written), so the out-norm still gets an O tile.
- Inactive users' O rows stay 0, so their out rows are don't-care. The test checks gdn out on active rows only.

Results:
- Unit, B=32: active rows' hout, S and conv are bit-identical to the unmasked run for MASK=1 (16 active), MASKN=1
  and MASKN=2. Inactive S and conv rows are untouched. Layer end at 1 active: 181k ticks.
- Whole model, B=32 trace (MOE_RT_STATIC=1, tests/run_res.py, logs/job18.log): ACTIVE=1 28.9 -> 18.3 ms, ACTIVE=2
  29.4 -> 19.8 ms, ACTIVE=32 unchanged (42.3 ms with STATIC=1).
  - The active rows' final hyper state and tokens are bit-identical to ACTIVE=32 after 30 traced + 300 host steps.
  - All three HOST=300 loops ran OK.
