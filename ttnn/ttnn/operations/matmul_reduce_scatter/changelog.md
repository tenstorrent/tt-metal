# Changelog: matmul_reduce_scatter

## Phase 0 — Core Implementation
- **Date**: 2026-12-09
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). One
  `ttnn.generic_op` (one MeshProgramDescriptor): 2D-multicast matmul on two 50-core halves, bidirectional Ring /
  Line reduce-scatter over the fabric through 2·L port cores, each piece sent as soon as its partial is finished,
  cross-chip adds in fp32 DEST.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], weight_dtype=[bfloat16, bfloat8_b], layout=[TILE],
  alignment=[tile_aligned], cluster_axis=[0, 1], scatter_dim=[-2, -1], topology=[Linear, Ring], num_links=[1, 2]
- **Accuracy achieved**: PCC=0.999991, max_abs_err=0.0625, mean_abs_err=0.0071, rel_rms_err=0.0051 (worst device,
  identical on 5 shapes × 2 weight dtypes incl. 8 / 22 / 32 K-block spill paths, via
  test_matmul_reduce_scatter_precision_baseline.py)
- **Golden suite at Phase 0**: 485 / 1260 cells passing (supported_pass), 769 xfail_expected, 0 supported_fail,
  0 xpass_drift, 0 xfail_wrong_mode (per `verifier_report.json`)
- **Perf at Phase 0** (eval/ccl_perf harness, LoudBox 2×4): flagged shape in its Linear G=4 stand-in 242.7 µs fastest /
  263.7 µs slowest chip, SOL 61.8 µs (3.93×); per-stage breakdown in `perf/verifier/breakdown.md`
- **Issues encountered** (verifier fixes):
  - fp32 K-block spill reloaded through SrcA (TF32 truncation per K-block, a K-dependent scale error: rel-RMS 0.054
    on 2560×8448×7168) → `cb_partial_spill` tagged `UnpackToDestFp32`
  - spill CB overrun (subblock push straddling the FIFO end when a core's extent is below nominal; found by `--dev`
    LLK asserts) → `spill_pages` sized to the lcm of subblock sizes + per-piece FIFO realignment
  - slot scratch deallocated / re-allocated inside a call (330 golden cells failed the L1 capture; trace hazard) →
    per-call slot scratch + persistent per-(mesh, grid, L) mailbox; output allocated before the plan
  - DRY (`MBOX_STRIDE` literal in the port reader), port core ranges merged, duplicate caller check removed,
    deprecated `noc_async_{read,write}_tile` migrated, stage-ablation switches added (`TT_MRS_ABLATE`)
- **Tests added**: test_matmul_reduce_scatter.py (planner), test_matmul_reduce_scatter_precision_baseline.py
  (verifier)

## Refinement 1 — Numerical configurability: bfloat8_b activations, bfloat4_b weights
- Date: 2026-12-09
- What was done: `SUPPORTED["dtype"]` += bfloat8_b, `SUPPORTED["weight_dtype"]` += bfloat4_b, natively and with no
  kernel change. The pre-existing path was already dtype-driven: `cb_act_window` / `cb_weight_window` page formats and
  sizes come from the tensors' dtypes (`ttnn.tile_size`: bf8b 1088 B, bf4b 576 B), the reader takes the per-dtype tile
  sizes as CT args, the compute's reconfigs around the in-DEST arrival add track the CB ids (SrcA/SrcB go W/A →
  landing/zero → W/A, so the format follows each CB), and `make_plan` sizes residency / kb / C from the per-dtype tile
  bytes (e.g. 640×8448×7168 re-derives kb 33 → 44 (bf8b A), 132 (bf8b A + bf4b W)). Output stays bf16; the
  landing / finished / spill CBs keep their formats (bf16 wire, fp32 spill) since they are not input-dtype pages.
  `compute_kernel_config` is now wired honestly through an exported `default_compute_kernel_config()` (HiFi2, fp32
  DEST, no approx, half sync — the prior hard-coded values): math_fidelity as given; fp32_dest_acc_en is a floor (fp32
  DEST always: the cross-chip adds accumulate in the matmul's DEST; False is accepted and runs fp32); math_approx_mode
  is passed to the descriptor (no SFPU op in the kernel: no effect); dst_full_sync_en is passed through (SB_LIMIT = 4
  fits both DEST modes). Both flags enter the program-cache hash.
- Reused: the whole dtype-driven CB / reader / plan path. Added: SUPPORTED values, config pass-through + default
  factory, test parametrization. No EXCLUSIONS needed.
- Accuracy achieved (worst device, test_matmul_reduce_scatter_precision_baseline.py, HiFi2, Linear, 2 links):
  bf8b A × {bf16, bf8b, bf4b} W: PCC=0.999995–0.999996, relative RMS=0.0030, mean got/true 1.0000–1.0001;
  bf16 A × bf4b W: PCC=0.999991, relative RMS=0.0051 — on shapes [256×512×512, 512×1024×2048, 640×2048×7168 (kb 2
  and 64), 640×8448×7168]. (Reference uses the device-quantized inputs.)
- Golden test progress: targeted slice 102/102 passing (all runnable LOOSE_CASES incl. the bf8b-activation
  deepseek_v3_o_proj / glm53_o_proj / kimi_k3_o_proj / kimi_k31_o_proj where runnable, every cell of 1×1×2560×8448 ×
  8448×7168 (STREAM regime) and 1×1×640×1536 × 1536×2048). Full suite is the harness's run.
- Perf (no-regression, stand-in 640×2048×7168 bf16 A / bf8b W, Linear G=4): fastest 242.70 → 242.68 µs, slowest
  263.74 → 263.85 µs — `eval.ccl_perf compare` verdict null (within noise). SOL 61.8 µs (3.93×, −180.9 µs), unchanged.
- Issues encountered: None.
- Tests added: test_matmul_reduce_scatter.py::test_block_float_dtypes (bf8b A × {bf16, bf8b, bf4b} W, bf16 A × bf4b
  W, two shapes, both scatter dims); precision baseline parametrized over a_dtype and bf4b weights.

## Refinement 2 — Speed up the operand DRAM → multicast path (flagged shape)
- Date: 2026-12-09
- Calculator predictions (written before measuring; `dm_estimates.json` sweeps `30a89e88`, `261b7bdf`, phase
  "Refinement 2"; the W read of the flagged shape, 15.6 MB bf8b, 10 W-line senders, at their REAL logical cells):
  - current (Uniform senders = logical column x = 0 for every W-line, batch = whole 192-tile window): **110.4 µs**,
    bound by one NoC0 link of column 0 (the planner's 53 µs row used "first 10 cores row by row", not the real
    cells); batch 24–96 on the same cells: 104–107 µs (tie: barrier spacing is not the lever here).
  - candidate L1 — **Staggered senders** (line g's sender is core g % 10 of its line: a diagonal, every sender on
    its own column / row), batch 96: **43.2 µs** (rank 1; batch 48: 48.2). Col-0 senders split over both NoCs:
    53.6 µs (rank 4, and split-NoC on part of the grid measured slower than estimated) — not built.
  - candidate L2 — pipeline read and multicast inside a window (sub-batches with a read trid ring, each
    sub-batch multicast while the next is read): not modelled by `estimate.py` (it times one family alone);
    expected to hide min(read, multicast) of each window.
  - Prediction for the `no_xfer+no_math` ablation (operand path, 152.7 µs): L1 alone → ~85 µs (−67 µs read time,
    multicast still serial); L1 + L2 → toward max(read 43, multicast) per call.
- What was done (all in the reader kernel + host plan; one dispatch, no CB size change, no SUPPORTED change):
  1. **Staggered operand-line senders** (`SENDER_PLACEMENT = "Staggered"`, `McastFixedSenderConfig(placement=
     Staggered)`): line g's sender is core g % line_len, a diagonal, so the 10 W-line senders no longer share logical
     column 0's NoC0 link. Kernels unchanged (they only ask "am I my line's sender"). `Uniform` restores the old map.
  2. **Streamed family first** (`w_first` CT arg): when A is resident (CALL/STEP) and W streams, the reader handles
     the W window before the A credit-only re-push. The A CB holds exactly the slab set, so A-first held W(i+1)'s
     read behind the matmul of item i (reader and matmul in lockstep: local work ≈ operand path + matmul).
  3. **Bank-column W addressing**: when Nt % NUM_DRAM_BANKS == 0, W column n stays on one bank. Its NoC base is
     computed once per window and stepped per k-row (step measured as get_noc_addr(banks) − get_noc_addr(0)).
     This removes the per-tile divide and two table loads: the read was issue-bound (~69 cycles per 1088 B page).
     Any other Nt keeps the TensorAccessor page path.
  4. **Async multicast** (`ASYNC_MCAST = True`): `send<SourceL1Guard::CallerManaged>` with a writes-flushed wait
     before the next send (and before the reads when the family's CB holds a single window); write barrier at
     kernel end.
  5. **Multicast rounds** knob (`MCAST_ROUND_TILES`, read trid ring of 2, a window sent in rounds): parked at 0 =
     one round per window, since rounds measured slower (below).
  6. Ablations `no_mcast` / `no_dram` (`TT_MRS_ABLATE`) split the operand path into its read and multicast halves.
- Measured (eval/ccl_perf harness, flagged-shape Linear G=4 stand-in, 5 experiments; ablations CCL_PERF_QUICK=1,
  fastest chip; raw JSON in perf/r2/):

  | Variant | full fastest / slowest | operand path (no_xfer+no_math) | local work (no_xfer) |
  |---|---|---|---|
  | Phase 0 / R1 baseline | 242.7 / 263.7 | 152.7 | 222.6 |
  | + staggered senders | 221.0 / 225.3 | 105.8 | 179.5 |
  | + async mcast, rounds = 1 | — | 108.8 | — |
  | + bank-column W addressing | 217.9 / 222.2 | 92.8 | 164.7 |
  | + streamed family first (final) | **212.6 / 217.2** | 94.1 | **110.5** |

  Final: fastest 212.6 µs = 3.44× SOL 61.8 µs (−30.1 µs vs base; measured − SOL = 150.8 µs), slowest 263.7 → 217.2.
  `eval.ccl_perf compare`: win. Not dispatch-bound.
  - Calculator vs device (W read alone): estimate for staggered senders 43.2 µs (44.3 with the real 3-bank page
    map). Measured `no_xfer+no_math+no_mcast`: 84.6 µs (page path), then 76.2 µs (bank-column), against a 9.2 µs
    scaffolding floor (`no_xfer+no_math+no_read`). The kernel loses ~25 µs that the schedule model does not show.
    The calculator got the ranking right (Uniform → Staggered: est. −67, measured −47 on the operand path).
  - Multicast alone (`no_dram`): 35.1 µs. Read + multicast ≈ operand path, so they still do not overlap.
    Async multicast is neutral on its own (94.1 vs 95.2 µs operand path, 110.5 vs 110.6 local work): it is
    correct and live, but reads and multicast seem to share NoC0 links, so nothing overlaps yet.
  - Rounds (trid ring, per-round handshake): rt 96 / 48 / 24 → operand path 120.7 / 124.0 / 132.6 µs (vs 111.8 at
    one round). Even with multicast off, rounds read slower (94.6 vs 84.6). The per-round handshake and the trid
    path cost more than the overlap saves, so the knob is parked at 0.
  - Stateful one-packet W reads (column-major, set_state once per column): 99.5 / 81.9 µs, worse, because they
    hit one bank at a time. Reverted to row-major.
  - Guard set (base → final, fastest / slowest): 640×3072×7168 HiFi3 Linear 379.7 → 262.3 / 388.9 → 270.8;
    MiMo 2048×2048×4096 sd −2 Linear 390.7 → 342.8 / 438.1 → 353.1; STREAM 2560×8448×7168 Linear 2556.5 → 1849.3 /
    2588.7 → 1956.5 µs. All wins.
- Bottleneck now: the full op (212.6) is **transport-bound**. Local work is 110.5 µs, transport alone
  (`no_math,no_read`) is 173.0 µs, so full − transport-only ≈ 40 µs is first-piece latency plus coupling. That
  is Refinement 3's scope.
- Accuracy achieved: unchanged datapath (no compute change); unit suite 115/115 incl. the precision baseline
  (PCC ≥ 0.99999, relative RMS 0.0030–0.0051 as in Refinement 1); golden slice bit-checked by the harness.
- Golden test progress: targeted slice 160/160 passing (every cell of 640×2048×7168, MiMo 2048×2048×4096 bf8b-W,
  640×1536 Ring); test_regression 6/6 (deterministic). Full suite is the harness's run.
- Issues encountered: the planner's W-read estimate (53 µs) used "first 10 cores row by row", not the real
  sender cells (logical column 0, 110 µs). Rounds and stateful reads measured slower and were not kept as defaults.
- Tests added: none (existing unit + golden coverage exercises every new path; the bank-column path runs on every
  Nt % 8 == 0 case, the page path on the others).
- Next levers (findings, not queue items): (a) the read is still ~1.7× its schedule estimate. Spread it over more
  cores, either rotating per-window senders (window w read by core (g + w) % line_len, reads of w+1 in flight
  under the multicast of w; D_stream 3) or splitting the issue across NCRISC / BRISC. (b) Put the multicast on the
  other NoC from the reads, so the async-multicast overlap can happen. (c) The L1-ledger surplus: A is read twice
  per chip when the halves cut columns (+2.6 MB). Not done here, because the full op is now transport-bound and
  further local-work cuts only reach it through first-piece latency.

## Refinement 3 — Speed up the fabric transport and its overlap (flagged shape)
- Date: 2026-12-09
- Prediction (written before measuring). TRANSPORT lever: pipelined port pull + sender batches that span cores.
  - Calculator: `estimate.py` refuses the port pull (record `a14c199a`, `l1_read`: "reads from other cores' L1 are
    not modelled"), so this is a hand calculation from the kernels.
  - Current: on the flagged shape's Linear stand-in, the port (chip 0, fwd, link l) serves 50 cores × 12 units
    = 600 packets of about 11.2 KB (3.4 MB per link). Per core, the reader waits on the mailbox, issues one 12 KB
    read, waits on its barrier, then pushes. The sender sends one packet and flushes it before taking the next page
    (npk = 1, so a batch never spans cores). So each packet is serialised: NoC read latency + 12 KB at ~64 B/cycle
    + flush. Measured transport-only is 173.0 µs, which is 0.29 µs per packet, or 39 GB/s per link.
  - Candidate: up to `PORT_READ_DEPTH` reads in flight across cores (transaction-id ring; a core is acked when its
    last read retires; in-flight reads are retired before blocking on a mailbox). The sender sends up to
    `STAGE_BATCH` packets across cores before one flush/pop. Expected per packet: max(the link at the measured
    fabric_reduce_scatter rate of ~74 GB/s, i.e. ~0.15 µs; the NoC read at ~0.14 µs). Transport-only prediction:
    173 → ~100–110 µs (600 × 0.15 = 90 µs, plus the Line chain's fill and the fence). eth term 45.9 µs.
- What was done (one dispatch, no SUPPORTED change; every lever is a live knob in the program descriptor):
  1. **Pipelined port pull** (TRANSPORT, `PORT_READ_DEPTH = 4`; 1 = old): the port reader keeps up to 4 packet
     reads in flight across cores (kernel_lib read trids, one per in-flight page). It retires the oldest read
     (barrier, push, ack its core when that page was the core's last) and drains every in-flight read before it
     blocks on a mailbox. **Sender batches across cores** (`STAGE_BATCH = 4`): up to 4 packets go out before one
     flush and pop. `PORT_READ_DEPTH + STAGE_BATCH <= D_STAGE` (checked on the host) means the reader's
     reservation can never deadlock against the sender.
  2. **Grouped arrival signal** (TRANSPORT, `ARRIVAL_FLUSH_GROUP = 8`; 1 = old). The cause: every core's packet was a
     fused write + increment with `flush = true`, and the receiving router drains its channel's writes before each
     increment (references/blackhole-fabric.md rule 4). Now the served cores form fixed groups of 8 walk
     positions. Only the group leader (the last position) gets the flushed increment, fused on its last packet,
     or header-only when its extent is empty. The other members' packets are plain writes. The leader's writer
     forwards one local NoC increment to each follower when it lands the arrival (per-core follower lists in
     runtime args; host `_arrival_groups`, kernel `mm_rt::N_FOLLOW_*`). No extra fabric packets.
  3. **Port rows** (TRANSPORT, `PORT_ROWS = "top"`; "split" = old): all 2L ports sit in strip rows [0, 2L), next to
     the Ethernet row.
  4. **Line item order** (OVERLAP, `LINE_ORDER = "arrival"`; "slot" = old). Owners are sorted by estimated arrival:
     hops plus rank in the upstream sender's farthest-first stream. Ties go to the item whose outgoing link carries
     less, then to the farthest owner. A middle chip then interleaves fwd and bwd blocks (G = 4, chip 1:
     3, 0, 2, 1 instead of 3, 2, 0, 1), so the bwd block its end neighbour waits on is no longer computed after
     every fwd block. Within a direction the order is still farthest first, with the own block last, so a
     receiver's arrival ordinals follow its sender's (checked for G = 2, 4, 8).
- Measured (eval/ccl_perf harness, flagged-shape Linear G=4 stand-in, 5 experiments, fastest / slowest chip;
  ablations CCL_PERF_QUICK=1; raw JSON in perf/r3/):

  | Variant | full | transport only (no_math,no_read) |
  |---|---|---|
  | R2 final | 212.6 / 217.2 | 173.0 |
  | + pipelined pull, cross-core send batches | 206.0 / 212.3 | 172.7 (flat) |
  | probe: flush = false on every fused packet (unsafe, not kept) | — | 128.7 |
  | probe: per-core header-only increments after one flushed one (packet-rate bound, not kept) | 237.1 | 202.2 |
  | + grouped arrival signal, K = 8 | 171.5 / 177.7 | 123.5 |
  |   K = 4 / 16 / 64 | — / 173.4 / 185.7 | 128.4 / 121.1 / 119.2 |
  | + ports in top rows | 171.0 / 177.1 | 121.8 |
  |   stage/depth/batch 12/6/6, 16/8/7, 4/2/2 | — | 122.2 / 122.6 / 122.0 (flat) |
  |   C = 4 (overlap: earlier first send) | 205.9 / 210.5 | — |
  | + Line arrival order (final) | **156.7 / 162.5** | 120.1 |

  Final: fastest **156.7 µs = 2.54× SOL 61.8 µs, measured − SOL = 94.9 µs** (R2 212.6, Phase 0 242.7);
  `eval.ccl_perf compare` vs R2 final: win (−55.9 / −54.7 µs); vs Phase 0 base: win (−86.0 / −101.3).
  Final ablations: transport only 120.1, local work (no_xfer) 110.5, matmul + transport (no_read, before the order
  change) 142.9, reads + transport (no_math, before the order change) 126.5.
  - Prediction vs device: predicted transport-only ~100–110 µs from the pipelined pull alone; measured flat
    (172.7). The per-packet pull was not what bound it; the flushed increment on every packet was (−49 µs
    once grouped). The prediction named the wrong binding stage. The link now carries 3.4 MB per link in
    ~120 µs, about 28 GB/s, against 38.5 GB/s for a bare one-link stream on FABRIC_2D at 14 KiB
    (blackhole-fabric.md; a second link runs at 80–90% of that).
  - Guard set (R2 final → R3, fastest / slowest): 640×3072×7168 HiFi3 Linear 262.3 / 270.8 → **222.3 / 228.1**;
    MiMo 2048×2048×4096 sd −2 Linear 342.8 / 353.1 → **275.6 / 293.2**; STREAM 2560×8448×7168 Linear
    1849.3 / 1956.5 → 1851.0 / 1920.5 (flat). No regression.
- Accuracy achieved: datapath unchanged (the adds still run in fp32 DEST; only the signalling and the order
  changed). Unit suite 115/115 passing, including the precision baseline (PCC ≥ 0.99999, relative RMS 0.0030–0.0051 on
  [256×512×512, 512×1024×2048, 640×2048×7168, 640×8448×7168]).
- Golden test progress: targeted slice 288/288 (every cell of 640×2048×7168, 2048×2048×4096, 640×1536×…);
  test_ring_mock.py + test_regression.py 78/78 (Ring path and bit-identical repeats). The full suite is the
  harness's run.
- Issues encountered: the first grouped variant (header-only increments for followers) was packet-rate bound and
  slower; it was replaced by local forwarding from the leader. Groups never span a unit, so no chip holds an
  increment back into the next step (in a ring that could form a cycle).
- Tests added: none (the unit suite, the ring mock and the regression suite exercise every new path; K = 1,
  "split" and "slot" restore the old behaviour).
- Bottleneck now: the Line edge link. Chip 0's fwd link carries 3 blocks: 3.4 MB/link at ~28 GB/s ≈ 120 µs, plus
  the first item's matmul (~14 µs) and the chain tail. Next levers (findings, not queue items): 14 KiB packets (a
  core's slot is 6 tiles = 12 KiB; filling the 7th tile from the next core needs a scatter-write split), FABRIC_1D
  on Line (48.5 vs 38.5 GB/s per the reference, but the caller owns the config), and finish_lag (matmul item i+1
  before waiting for arrival i). finish_lag was not built: once the order change landed, the link is the
  critical path, not the compute stalls.

## Refinement 4 — Speed up the matmul stage: subblock, tiling and the idle strip cells (flagged shape)
- Date: 2026-12-10
- Prediction (written before measuring).
  - Split levers (C / orientation / spare strip cells), opgraph `mrs_ring.py --opt strip=col --opt add_on=workers`
    on `perf/perf_focus_ring.json`: spare=idle C1 126.4, **C2 98.4** (current), C4 123.2 µs; spare=matmul C1 124.0,
    C2 98.4, C4 97.3 µs. Every candidate is a tie with (C4 + spares, −1%) or behind (C1, C4 idle: +25–28%) the
    current design. By hand on the tile grid: a 20×14 piece on a 10×5 half gives max 2×3 = 6 tiles per core; the 6
    spare strip cells (3 per half) can only take whole rows/cols of the piece, and any cut that lowers the rect's
    max to 4 leaves ≥ 80 tiles for 3 spare cells (27 each). At C = 4 (20×7) the same holds (40 tiles / 3 cells =
    14 > 4). So spare cells cannot shorten the matmul critical path on this shape; not built (the model agrees).
    Orientation M_ON_Y (5 lines on 20 rows, 10 on 14 cols) gives 4×2 = 8 tiles per core: behind. C / orientation
    stay.
  - Subblock lever (not modelled by the calculator: it costs whole tiles at the fidelity's cycles): per core
    8 pieces × 6 tiles × Kt 64 × 32 cycles (HiFi2) = 98.3k cycles = 72.8 µs at 1.35 GHz, against 83.4 µs measured
    matmul-only (87%). Half-sync fp32 DEST limits a subblock to 4 tiles, so the critical 2×3 core block runs as
    two 1×3 subblocks (A unpacked per subblock, 3-wide matmul_block calls). Full-sync DEST (8 fp32 tiles) makes it
    one 2×3 subblock. Prediction: matmul-only 83.4 → ~76–78 µs; the full op moves only by the first-piece matmul
    latency (it is transport-bound: transport-only 120.1 µs), so ≤ 2 µs.
- What was done (one dispatch, no SUPPORTED change; both levers are live knobs in the program descriptor):
  1. **Line rotation** (`LINE_ROTATE = "piece"`; `"none"` = the old split, `_PLAN_OVERRIDES["line_rotate"]`).
     Piece (owner, ch) gives line idx the strip `(idx + owner·C + ch) % lines` of the ceil split. The short
     remainder strip then moves to a different line for each piece, instead of staying on the last line for all of
     them. Only on an axis whose operand is STREAMed (a resident A slab / STEP W window must keep its rows / cols
     across items). The rotation is carried in the item word (bits 16–23: M | N << 4) and in the port unit word
     (bits 8–15), and applied by the one `mrs::line_extent` / `line_offset` (host twin `_piece_rot`). It is the
     same on every chip, so landing tiles still match their upstream core. Flagged shape: busiest core 48 → 46
     tiles.
  2. **DEST sync knob** (`DEST_SYNC`, `plan.full_sync` → `plan.sb_limit` 4 / 8, the single source for compute,
     writer and spill sizing). It is **parked at `"caller"`** (the caller's dst_full_sync_en, half sync by default:
     the same as before), because full sync regresses the K-blocked STREAM guard (see below).
- Measured (eval/ccl_perf harness, flagged-shape Linear G = 4 stand-in, 5 experiments, fastest / slowest; raw JSON in
  perf/r4/):

  | Variant | matmul only (no_xfer,no_read) | full |
  |---|---|---|
  | R3 final (base) | 83.39 / 83.67 | 156.78 / 162.43 |
  | DEST full sync (2×3 = one subblock) | 83.74 / 84.01 (flat) | 156.49 / 161.25 (flat) |
  | **line rotation (kept)** | **79.04 / 79.39** | 156.96 / 161.92 (flat; compare: +0.2 / −0.9 µs, 0.1%) |
  | rotation + C = 4 | 82.04 | 199.16 / 202.93 (worse) |
  | probe: rotation + bf16 DEST (fp32 floor off; not kept) | 79.02 (= fp32) | — |

  Full op: fastest **156.96 µs = 2.54× SOL 61.8 µs, measured − SOL = 95.2 µs** (unchanged; it is transport-bound).
  Matmul stage: 83.4 → **79.0 µs = 1.28× its SOL 61.8 µs** (−4.4 µs, −5.2%).
  - Guard set (fresh half-sync base → rotation, fastest / slowest, µs): 640×3072×7168 HiFi3 Linear
    222.2 / 228.1 → **215.7 / 220.1** (−3%); MiMo 2048×2048×4096 sd −2 275.5 / 293.2 → 275.6 / 293.2 (flat;
    W is resident in −2 so only the M axis rotates); STREAM 2560×8448×7168 1851.7 / 1940 → 1850.9 / 1970 (fastest
    flat; that shape's slowest chip has a 11–35 µs stdev across runs). DEST full sync on the same set: HiFi3 flat,
    MiMo 277.4 / 284.1 (fastest +0.7%, slowest −3%), **STREAM 1921.4 (+3.8%)**: with K-blocks every block packs
    the fp32 spill, and full sync serializes that pack with the math. So the knob stays parked.
  - Prediction vs device: the subblock prediction (83.4 → 76–78) was wrong. The matmul already runs at its
    whole-tile cycle count: 48 tiles × Kt 64 × 32 cycles = 72.8 µs, plus the ~9.2 µs scaffolding floor measured in R2
    (≈ 82 µs vs 83.4 measured). Subblock shape is not a cost here. The tiling arithmetic predicted −4.2% (48 → 46
    tiles) and the device measured −5.2%. The calculator ranked C1/C4 behind or tied (no subblock or rotation in its
    model). On device, C = 4 is worse once transport is included (smaller packets on the binding link) and also in
    the matmul alone (+3 µs per-piece overhead).
  - Not built: spare strip cells as matmul cores (calc: C2 98.4 = idle, C4 97.3 tie; on the tile grid 3 spare
    cells per half can only take whole piece rows/cols, and any cut that lowers the rectangle's max leaves ≥ 27 tiles
    per spare cell, above the 6 / 4 they would relieve). R4 adder cores: the bf16-DEST probe shows the fp32 floor
    costs 0 µs in the matmul, so the condition the refinement set for them is not met.
- Accuracy achieved: datapath unchanged (the same tiles, the same fp32 DEST adds; only which core computes which
  strip changed). Unit suite 115/115 incl. the precision baseline (PCC ≥ 0.99999, relative RMS 0.0030–0.0051 on
  [256×512×512, 512×1024×2048, 640×2048×7168, 640×8448×7168]).
- Golden test progress: targeted slice 248/248 (every test_golden cell of 640×2048×7168, 2048×2048×4096,
  640×3072×7168 + test_regression, bit-identical repeats) and test_ring_mock 72/72 (640×2048×7168, 2048×2048×4096,
  640×1536×…). The full suite is the harness's run.
- Issues encountered: the first rotation draft rotated both axes unconditionally. That would have moved a
  resident A slab's rows between items (−1, CALL A), so it was restricted to STREAMed operands before any run.
- Tests added: none (the unit suite and the ring mock run the rotated split on every STREAM-W case; "none" restores
  the old split).
- Bottleneck now: the full op is still transport-bound (transport only ≈ 120 µs, Line edge link ~28 GB/s, R3). The
  matmul stage is at its whole-tile floor: 46 tiles × 64 × 32 cycles = 69.8 µs plus ~9 µs of scaffolding. To go
  further it needs fewer tiles on the busiest core (46 vs 44.8 mean, or 42.3 with all 106 cells), i.e. sub-line
  (non-rectangular) work splits, or a smaller fixed floor (per-window credit handshakes). Neither moves the full op
  while the link binds, so the next round should work the transport (14 KiB packets, FABRIC_1D on Line).

## Perf 1 — fan-out perf tournament (round 1 of 2)
- Date: 2026-12-10. No SUPPORTED change.
- **Focus case and what was measured.** The flagged case is 640×2048×7168: A bf16, W bf8b, HiFi2, sd −1, L = 2,
  cluster_axis 1, Ring on a 1×4 FABRIC_2D_TORUS_XY mesh. That Ring cannot close on this box (LoudBox 2×4, no wrap
  links; `resolve_pinned_mesh` prunes it, so the harness's focus mode falls back to another case). The headline is
  therefore the same shape, dtypes, fidelity and links on the only G = 4 group the box has: the golden cell `test_op[…-topology=Linear…]`
  (nodeids in `perf/p1/focus_nodeids.json`), as in Refinements 1–4. The Ring path was guarded by
  `test_ring_mock.py` (correctness) and measured on the 1×8 ring mock by the transport subagent.
  SOL (`sol_ns_blackhole_quietbox2`) 61.8 µs, bound matmul. Its terms: dram 40.1, matmul 61.8, eth (Ring) 34.4, noc 7.4 µs.
- **Instrumentation (permanent).** `MaybeDeviceZoneScope` zones on every stage:
  - compute: `c_item`, `c_arr_wait` (unpack-side arrival wait, split out of the item), `c_drain_empty`
  - reader: `rd_a_reserve` / `rd_w_reserve` (back-pressure) separate from `rd_a_load` / `rd_w_load`
  - writer: `wr_zero_tile`, `wr_loop`, `wr_store`
  - ports: `pr_unit`, `ps_fence`, `ps_unit`, `ps_close`

  `perf_instrumentation.hpp` is not in this tree, so the alias lives in `matmul_reduce_scatter_common.hpp`. The zones
  compile in only with host env `TT_MRS_ZONES=1` (define `MRS_ZONES`, part of the program hash). With the profiler
  on, ~30 zones per RISC per call overflowed the profiler buffer over the harness's 2500 calls (579 of 600 programs
  recorded, so the harness asserted). One profiled call: `TT_MRS_ZONES=1 scripts/run_safe_pytest.sh --profile
  --no-py-zones <nodeid>`, then `python3 perf/p1/tools/zones.py`. Marker budget: ≤ 32 zone executions per RISC on
  the focus shape, so the zones cover the whole kernel span. A STREAM shape with many K-blocks can still exhaust the
  budget, silently.
- **Measured breakdown** (eval/ccl_perf, 5 experiments, fastest / slowest chip, µs; ablations `TT_MRS_ABLATE` +
  `CCL_PERF_QUICK=1`; raw JSON in `perf/p1/`):

  | Run | Fastest | Part alone − floor | Part SOL | Headroom |
  |---|---|---|---|---|
  | full | 156.94 / 161.83 | | 61.8 (op) | 95.1 |
  | no_xfer (local work) | 107.67 | 98.9 | | |
  | no_xfer,no_read (matmul) | 79.04 | 70.2 | 61.8 matmul | 8.4 |
  | no_xfer,no_math (operand reads + multicast) | 91.33 | 82.5 | 40.1 dram | **42.4** |
  | no_xfer,no_math,no_mcast (DRAM reads) | 71.27 | 62.5 | 40.1 dram | 22.4 |
  | no_xfer,no_math,no_dram (multicast) | 35.36 | 26.5 | — | — |
  | no_xfer,no_math,no_read (floor) | 8.82 | — | — | — |
  | no_math,no_read (transport) | 120.54 | 111.7 | ~68.8 (Linear: 3 blocks over 2 links at ~50 GB/s); Ring eth 34.4 | **~43** (Linear) |
  | no_read (matmul + transport) | 130.20 | | | |
  | no_math (reads + transport) | 125.74 | | | |

  - Overlap loss: full − transport = 36.4 µs; local − operand path = 16.4 µs.
  - Ranked bottlenecks: (1) the operand path, where read and multicast serialize (62.5 + 26.5 ≈ 82.5 + 6); (2) Linear
    transport at ~28 GB/s per link; (3) the overlap (time to first send on the end chips, ~40 µs); (4) the matmul.
  - On the real Ring target each link carries half the bytes, so the local work (107.7) is the binding stage there.
  - Per-chip zones (one call): the end chips' port senders are busy from 2 to ~159 µs (link-bound), and the
    middle chips' unpack waits 54–67 µs per core on arrivals (`c_arr_wait`).
- **Data-movement sweep** (`estimate.py sweep`, id 994fad21, phase "Perf 1"). The W read spread over more line
  members: split100 batch=24 and split50 batch=48 both 38.8 µs, against the current 10 diagonal senders at 43.7 µs
  (estimate 0db957a5). That is ~12%, at the tie band; all bound by a NoC0 link at the DRAM column. Floated as
  build-and-measure.
- **Portfolio and verdicts** (subagent dirs in `perf_experiments/`, each measured in its own copy of the op with the
  harness):

  | Idea | Kind | Verdict | Before → after (fastest, µs) | Domain / notes |
  |---|---|---|---|---|
  | `operand_mcast_noc`: operand multicast on NoC1, off the NoC0 DRAM reads | local, DM | **NULL** | best variant (k1w0: multicast NoC1, reads NoC0, writer NoC0): full 156.90 → 155.98, no_xfer 107.63 → 107.90, no_xfer,no_math 91.22 → 94.85 | Dynamic-NoC mode alone costs +5 µs. A linked NoC1 multicast with the writer on NoC1 hangs. An unlinked multicast doubles the multicast cost. |
  | `split_line_senders`: every line member reads and multicasts a k-row slice | local, DM (sweep split100) | **REGRESSION** | reads 71.27 → 64.06 (−11.5%, as estimated); multicast 35.36 → 64.75; no_xfer,no_math 91.34 → 103.57; full 156.96 → 160.09 | Per-round receiver handshakes cost ~0.45 µs each. Read and multicast stay additive even on different cores (shared NoC0 links). Splitting the A slab load across members: 157.75 (flat/worse). |
  | `transport_link_rate`: port NoC per link | TRANSPORT | **WIN** | transport 120.51 → 114.46; full 156.98 → 153.54 / 161.79 → 157.65; Ring mock 1×8 L2 154.6 → 128.8 (−16.7%) | 14 KiB packets spanning two cores (scatter write): 119.98 transport, NULL. A port under its Ethernet core: not possible with the matmul rectangle intact (12×10 grid fully used). |
  | `overlap_first_send`: Line end chips kb ≤ Kt/4 + finish=hold | OVERLAP | **WIN** | 156.98 → 150.29 / 161.67 → 160.47; end chip first item packed 40.4–41.5 → 32.1–35.1 µs | Measured carve-out: on middle chips kb=16 or hold is slower (158.70, 159.56). Ring: no-op. finish_lag not built. |

- **Graduated (both, non-conflicting: one is host port placement, the other the end chips' K-block / finish).**
  1. **Port NoC swap** (`PORT_NOC = "far"`, `_swapped_ports`):
     - Rule: a port whose link's Ethernet core is fewer hops east (NoC0, +X, wrapping) than west runs its sender on
       NoC0 and its reader on NoC1, so its fabric writes leave the shared Ethernet-row segments. Every other port is
       unchanged.
     - The subagent's graduation diff found the Ethernet cores with a one-time device probe program, i.e. a
       synchronize + readback inside the op, which is a trace hazard. **Replaced with a host-only derivation:** a
       connection's first runtime arg is its Ethernet channel c, and its router sits at translated (20 + c, 25).
       Verified against the probe on every connection of this box: the swap set is identical, 153.54 vs 153.52 µs.
       The plain SoC-list channel order gave a different swap set and 156.3 µs, so it was not used.
     - Carve-out (cannot be expressed): not Blackhole, or no NoC translation (the channel rule is unverified
       there). Every port then keeps sender NoC1.
     - Measured exception, not carved out: Linear focus at L = 1 is 247.15 → 250.31 (+1.3%) / 260.28 → 265.41
       (+2.0%). That is inside the 2–3% noise band, so the unified rule applies.
  2. **End-chip policy** (`END_POLICY = "first_send"`, `_end_policy`):
     - On Line end chips: kb_end = the largest divisor of Kt that is ≤ min(kb, Kt/4), with finish = hold.
     - Hold runs the item's whole matmul and packs fp32 to the new `cb_hold` (CB 7, `UnpackToDestFp32`). It then
       waits for the arrival, reloads into DEST and runs the same fp32 adds in the same order. Bit-identical
       repeats hold (test_regression).
     - Each chip gets its own kb, compile args, CBs and hash key.
     - Carve-outs: middle chips and Ring keep the plan (measured slower on middle chips). An end chip whose own
       footprint (smaller kb + spill + `cb_hold`) exceeds the L1 budget keeps the plan. That check was added at
       graduation: the subagent's footprint did not count the end chips' `cb_hold`.
- **Whole op after graduation** (5 experiments, fastest / slowest, µs; `eval.ccl_perf compare` vs the Perf 1 base):

  | Case | Before | After | Verdict |
  |---|---|---|---|
  | **Focus stand-in 640×2048×7168 Linear** | 156.94 / 161.83 | **147.51 / 151.65** | win (−9.4 / −10.2) |
  | 640×3072×7168 (loose) | 215.62 / 220.15 | 215.80 / 219.85 | flat (+0.09% fastest; compare flags it at its 0.05 µs noise, inside the 2–3% band) |
  | 2048×2048×4096 sd −2 | 275.61 / 293.30 | 266.39 / 271.73 | win |
  | 2560×8448×7168 STREAM | 1848.2 / 1923.1 | 1837.7 / 1897.5 | win |

  Focus: **147.51 µs = 2.39× SOL, measured − SOL = 85.7 µs** (was 156.94: 2.54×, 95.2).
- **Golden:** test_golden in 4 shape chunks, all passing (290 + 289 + 290 + 385; the whole suite in one run exceeds
  the 2 h tool limit). test_ring_mock 72/72, test_regression 6/6, test_fabric_configs 24/24. A profiled call with
  `TT_MRS_ZONES=1` passes and its zones cover the hold path.
- **Data-movement estimates vs measurement** (`estimate.py report`, sweep 994fad21): 7 evaluated, 6 shortlisted,
  1 built and measured. The predicted best (split100 batch=24) measured best among those measured (slowdown 0%):
  estimated 38.8 vs measured 55.2 µs (−30%). Current schedule 0db957a5: estimated 43.7 vs measured 62.5 µs (−30%,
  post-hoc). The ranking held, but the read part was not the lever: read and multicast add up on shared NoC0 links.
- **Bottleneck now:**
  - On the stand-in: still the end chip's links (port senders busy ~2 → 148 µs in one call) and the operand path
    (read + multicast serial, 82.5 µs vs DRAM SOL 40.1).
  - On the Ring target: the local work (~108 µs). Next levers: get the multicast off the DRAM-column NoC0 links
    without dynamic-NoC mode, e.g. multicast issued from BRISC on NoC1 with the writer's duties kept; and fewer
    multicast rounds per window.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| no helper covers this (eltwise binary / copy family, e.g. `add<>` / `eltwise_chain`) | capability | Hold's finish must reload an fp32 CB straight into a caller-owned DEST window (`copy_tile` from an `UnpackToDestFp32` CB), accumulate one or two more CBs into it (`add_tiles` with acc_to_dest against a zero tile), then pack bf16 at absolute slot offsets. `add<>` / `eltwise_chain` own their own DEST acquire/commit/release and their own CB waits/pops, so they cannot run on a window the caller fills and packs at given offsets. | — (no helper path) | 150,290 (end-chip policy with hold; same policy without hold, kb=16: 158,190) | `kernels/matmul_reduce_scatter_compute.cpp` `finish_from_hold` (~line 49) |

## Perf 2 — fan-out perf tournament (round 2 of 2)
- Date: 2026-12-10. No SUPPORTED change.
- **Focus case.** Same as Perf 1: 640×2048×7168 (A bf16, W bf8b, HiFi2, sd −1, L = 2, Ring on a 1×4 FABRIC_2D_TORUS_XY).
  That Ring cannot close on this LoudBox 2×4, so the headline is the same shape, dtypes, fidelity and links on the
  only G = 4 group the box has, the Linear golden cell (`perf/p2/focus_nodeids.json`). The Ring path is checked on the
  1×8 / 8×1 ring mock (`test_ring_mock.py` for correctness; `perf/p2/tools/mock_perf.py` for timing).
  SOL 61.8 µs, bound by the matmul.
- **Measured breakdown on the Perf 1 op** (eval/ccl_perf, 5 experiments, fastest / slowest µs; ablations
  `TT_MRS_ABLATE` + `CCL_PERF_QUICK=1`; JSON in `perf/p2/base`, `perf/p2/abl_*`; zones of one profiled call in
  `perf/p2/zones.txt`):

  | Run | Fastest / slowest | Part alone − floor | Part SOL | Headroom |
  |---|---|---|---|---|
  | full | 147.49 / 151.71 | | 61.8 (op) | 85.7 |
  | no_xfer (local work) | 107.70 / 120.65 | 98.9 | 61.8 matmul | 37.1 |
  | no_xfer,no_read (matmul) | 79.12 / 100.55 | 70.3 | 61.8 | 8.5 |
  | no_xfer,no_math (operand reads + multicast) | 92.93 / 107.50 | 84.1 | 40.1 dram | **44.0** |
  | no_xfer,no_math,no_mcast (DRAM reads) | 73.80 / 78.69 | 65.0 | 40.1 | 24.9 |
  | no_xfer,no_math,no_dram (multicast) | 35.84 / 46.22 | 27.0 | — | — |
  | no_xfer,no_math,no_read (floor) | 8.81 / 10.03 | — | — | — |
  | no_math,no_read (transport) | 114.19 / 119.86 | 105.4 | 68.8 (Linear, rated); Ring eth 34.4 | 36.6 vs rated |
  | no_read / no_math | 123.26 / 123.26 | | | |

  - **Overlap loss:** full − transport = 33.3 µs. Local work − operand path = 14.8 µs.
  - **Transport:** the end chip's east link carries 3 blocks (6.9 MB) in 105 µs. That is 32.8 GB/s per link, the
    rate the fabric examples measured for FABRIC_2D on 2 links (38.5 GB/s bare × 80–90%). So the transport sits at
    the example's rate, and its headroom against the rated link is a fabric-config matter, which the op may not
    change.
  - **Zones** (one call):
    - The end chips' first item waits for the whole CALL A slab: `rd_a_load` runs until about 29 µs. Item 0 reads
      about 7.2 MB, with A read twice, once per half.
    - The middle chips wait 57–73 µs per core on arrivals (`c_arr_wait`).
    - The W-line senders are busy for 130–150 µs (`rd_w_load`).
  - **Ranked:** (1) the operand path, where read and multicast run in series and A is read twice (44 µs); (2) the
    exposed transport, i.e. the time to the first send on the end chips (33 µs); (3) the matmul (8.5 µs, at its
    whole-tile floor, Refinement 4).
- **Paper search** (`estimate.py`, phase "Perf 2"), A slab load:
  - ce2139b3, current (20 half-column senders): read 12.8 + multicast 11.0 µs.
  - 967420a3, shared (10 full-column senders): read 6.6 + multicast 19.6 µs.
  - No paper win. It was floated anyway as the standing reuse-shared build-and-measure idea.
  - Measured on silicon: current 34.5 + 12.6 µs (the read was 63% under-estimated), shared 10.5 + 5.7 µs (the
    multicast was 243% over-estimated). **The estimate's order was wrong.** The shared multicast to 9 cores
    measured faster than the 4-core one, while the model charges it as a long path.
  - `estimate.py report`: the Perf 2 estimates are hand-written pairs, not a sweep; both candidates were built
    and measured, and the measured best was the one ranked second on paper.
  - The Perf 1 sweep 994fad21 is unchanged: predicted best = measured best, 0% slowdown.
- **Not floated:**
  - Transport packet size: a packet is already one core's piece (6 tiles, 12 KiB), and packets spanning two cores
    measured NULL in Perf 1. The link already runs at the example's FABRIC_2D rate.
  - The matmul: 8.5 µs of headroom, at its whole-tile floor.
- **Portfolio and verdicts** (subagent dirs in `perf_experiments/`; each idea measured in its own copy of the op
  with the harness):

  | Idea | Kind | Verdict | Before → after (fastest / slowest, µs) | Domain / notes |
  |---|---|---|---|---|
  | `a_shared_halves`: one A sender per full rect column (A read once, multicast to both halves) | local DM, reuse-shared | **WIN** | full 147.51 / 151.71 → 139.62 / 142.67; no_xfer 107.69 → 99.14; operand 92.89 → 85.48; DRAM alone 73.80 → 61.68; multicast alone 35.78 → 30.57; 640×3072 215.79 → 202.22; ring mock 1×8 128.81 / 134.82 → 122.19 / 126.08 | Sender placements tried: Staggered index 0 (on the W sender's cell, best), index 5 141.47, middle y = 4 141.07, y = 0 140.98. |
  | `w_mcast_brisc_noc1`: the writer (BRISC, NoC1) issues the W-line multicast of the rounds its reader (NCRISC, NoC0) read | local DM | **WIN** | full 147.54 / 151.65 → 144.21 / 148.85; operand 92.95 → 73.15 (multicast hidden behind the reads); no_xfer 107.69 → 106.08; ring mock 128.77 → 129.41 (flat); 640×3072, 2048² sd −2 win, STREAM flat | Smaller W rounds are slower (24-tile rounds 108.24 no_xfer), so it keeps one round per window. Dynamic-NoC mode is not used. |
  | `end_chip_feed`: close the end chips' link idle time | OVERLAP | the briefed levers were REGRESSIONS; a side lever WON alone and went **NULL after graduation** | gate half 1 behind half 0 153.69 / 157.06; prefetch all of item 0's A 153.40 / 156.22 (both worse than 147.55). The side lever, an uneven core split between the two links (near link 54%), 147.55 / 151.69 → 144.93 / 149.85 alone | Item 0 is bandwidth-bound (7.2 MB at ~250 GB/s ≈ 31 µs), so reordering cannot help; only fewer bytes can, which `a_shared_halves` delivered. The far link finished about 10 µs after the near one. |

- **Aggregation and graduation** (fastest / slowest µs, `eval.ccl_perf compare`, golden check on):
  1. **`a_shared_halves`** (commit 60f5a6949df), 147.49 / 151.71 → **139.61 / 142.76**: win, −7.88 / −8.95.
     - Host only: `_a_halves_match(plan, items)`. On each chip, both halves' A windows (LOAD bit, core_m, first A
       row, per item and per M line) must be identical; the A-lines are then whole rect columns (`a_group = gy`).
     - Not a guard around a measured set. Where the halves need different A rows, there is nothing to share, and
       `Mcast` cannot group rows y and y + 5 into one line:
       - sd −1 chunks that cut rows (e.g. 2048×2048×4096 sd −1);
       - M_ON_Y plans (sd −2), whose A-lines are rows;
       - A STREAM on Ring with per-piece rotation.

       In those cases the half-column lines stay (inexpressible).
  2. **`w_mcast_brisc_noc1`** stacked on (1): 139.61 / 142.76 → **134.62 / 138.81** with the experiment switch,
     and **135.02 / 138.87** as the unified path: win, −4.59 / −3.89. That is more than its −3.3 alone, because
     the A-shared senders now sit on the W senders' cells.
     - Graduated as the ONE path: the `MRS_WMC` env switch, the `#if` branches and the reader's NCRISC
       W-multicast path were deleted.
     - The W `Mcast` is on NoC1, attached to reader and writer. A reader → writer round ring (CB 10) and two
       semaphores (ready / freed) connect them.
     - The writer's polling loop gained a non-blocking multicast cursor.
     - New zone `rd_w_freed`.
     - Fix at graduation: under the `no_mcast` ablation the reader waited on frees that never come (hang).
       The wait is now skipped when nothing is posted (commit 2b78cb4e0b3).
  3. **Link split (`end_chip_feed`, near link 54%): not graduated.** On top of (1) and (2) the near-link share
     sweep gave:

     | Near-link share | Fastest / slowest (µs) | Verdict |
     |---|---|---|
     | 0.54 | 134.65 / 138.73 | null, within noise |
     | 0.53 | 136.59 / 140.32 | regression |
     | 0.52 | 137.24 / 141.55 | regression |
     | 0.56 | 145.50 / 148.60 | regression |

     The idle near link it fixed was mostly the slower item 0, which (1) removed. A null on a cliff is not worth a
     knob. The diff is kept in `perf_experiments/end_chip_feed/graduate.diff`.
- **Whole op after Perf 2** (5 experiments, `compare` against the Perf 1 final, `perf/p1/combo` → `perf/p2/guard_after`):

  | Case | Before | After | Verdict |
  |---|---|---|---|
  | **Focus stand-in 640×2048×7168 Linear** | 147.51 / 151.65 | **135.01 / 138.88** | win (−12.5 / −12.8, −8.5%) |
  | 640×3072×7168 (loose) | 215.80 / 219.85 | 198.71 / 200.92 | win (−7.9%) |
  | 2048×2048×4096 sd −2 (M_ON_Y: A sharing falls back, W hand-off applies) | 266.39 / 271.73 | 264.60 / 269.20 | win |
  | 2560×8448×7168 STREAM | 1837.66 / 1897.46 | 1835.94 / 1925.23 | fastest flat; slowest +1.5% inside its 43.6 µs noise (this chip's stdev is 11–35 µs run to run, Perf 1) |
  | Ring mock 1×8 / 8×1, focus shape, Ring L2 (the real target's path) | 128.81 / 134.82 | **119.58 / 124.84**, 119.57 / 124.79 | −7.2% |

  Focus: **135.0 µs = 2.18× SOL, measured − SOL = 73.2 µs** (was 147.5: 2.39×, 85.7).
- **Breakdown after** (fastest / slowest, `perf/p2/after_abl_*`):

  | Run | Fastest / slowest (µs) | Note |
  |---|---|---|
  | local work | 96.56 / 108.65 | |
  | matmul | 79.13 | |
  | operand path | 64.03 / 74.86 | 55.2 above floor vs DRAM SOL 40.1 |
  | DRAM reads | 61.70 / 67.51 | |
  | multicast | 33.81 | |
  | transport | 114.08 / 119.98 | unchanged |

  Overlap loss: full − transport is now 20.9 µs (was 33.3).
- **Golden:**
  - test_golden in 4 shape chunks, all passing: 290 + 289 + 290 + 289 = all 1158 cells.
  - test_ring_mock 72/72, test_regression 6/6 (bit-identical repeats), test_fabric_configs 24/24.
  - A profiled call with `TT_MRS_ZONES=1` passes, and its zones cover the new path (`rd_w_freed`).
- **Bottleneck now:**
  - On the Linear stand-in: the end chip's link (transport alone 114 µs, at the FABRIC_2D example rate) plus about
    21 µs to the first send.
  - On the Ring target: the local work (96.6 µs) over the matmul (79.1). The operand path (64.0) is now below the
    matmul, so what is left locally is their overlap (17.4 µs), i.e. W windows in flight against the matmul.

  Next levers: deeper W windows (D_stream) now that the multicast is off NCRISC, and the end chip's item 0 bytes
  (W first piece).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `McastArgs` sender pipe (`kernel_lib/mcast`) | capability | The pipe's `send()` blocks on the consumer-ready semaphore, and there is no non-blocking `ready()` / `try_send()`. A writer whose polling loop also lands arrivals and hands off pieces (which other chips wait on) cannot use it without stalling those duties, so the kernel peeks the positional CONSUMER_READY semaphore itself. There is also no "source released" query for a `CallerManaged` send, so a raw `ncrisc_noc_nonposted_writes_sent()` frees a slot. And the pipe has no split-sender form (one RISC reads and fills the source, another RISC multicasts it): the host must present the reader as a NoC1 kernel during `attach`, and the reader → writer round ring is hand-written. | 139,610 (reader-side read + blocking multicast) | 135,020 | `kernels/matmul_reduce_scatter_writer.cpp` W multicast cursor (~line 177); `kernels/matmul_reduce_scatter_reader.cpp` `read_window_post` (~line 129) |

The Perf 1 row (the hold finish, `finish_from_hold`) still stands.
