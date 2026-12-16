# Whole-row serving estimate

Run from the repository root with standard Python. The [graph](graph.md)
pins DJ at `554541d6bae`. The inputs specify equal, fully occupied segments.
Pass the already trimmed prefill length after reserving the decode tail.

```python
from models.demos.deepseek_v3_d_p.analysis.dsv41.reference import reference, stage_ns

layers = reference(5120, prefix=131072)
print(layers[8]["history_old"], stage_ns(layers[8:10]), stage_ns(layers))
print({gap for layer in layers for work in layer.values() for gap in work.missing})
```

Each operation carries [work, unknowns and untimed counts](ops.py).
Serial layer costs add to the chunk. For dependent chunks, add the first
chunk's tokens to the next prefix and sum the chunk costs. A wholly cached
replay still reads the current range as `history_new` but omits compressor
writes and L20 compute. Partial replay, padding, mixed lanes, host latency,
decode execution and inter-chunk pipelining remain outside this estimate.

## Placement and schedule

- Model the last contiguous query shard of one lane, which has the most visible
  keys. Balance assignments over all experts and approximate the remote
  fraction by uniform destinations. This gives one chip's demand. Two links
  in one direction serve the modeled cut per call. Hot routes, relays and
  skew could change the critical chip. The default is DJ's mixed 8×4 layout.
  `devices=16` projects it to 4×4 for slicing. No kernel fit is implied.
- The FFN residual is billed to the next mHC where fused. Before Engram
  and at replay exit, bill a separate update. A cut before a fused consumer
  needs the branch result too, or a changed fusion boundary. Charge the
  40 acknowledgements as counts only, including 20 at the final boundary.
- Charge one host piece of 24 BFP8 blocks of 272 bytes per local token per
  Engram layer and exchange the other three pieces (DJ `tt/engram.py`).
  Window traffic represents the preceding 127 rows and a local snapshot
  write of up to 128 rows. Carry packing and actual snapshot placement
  need a trace. Cache and key traffic use valid rows, ignoring period slack.
- L2/8/14 each build one selection and history table for six layers.
  Packed four-lane cases use DJ `tt/owned_keys.py` placement, gathering a
  segment's keys before scoring. The two-level crossover is 196608 packed
  or 262144 single keys (DJ `tt/indexer.py`, assuming supported capacity).
  The packed history term assumes balanced ingress within each lane.
  The engine's actual split, padding and grouped transfer calls remain open.
- Serial time sums per-call resource maxima. `overlap=True` tests an
  interruptible old-history gather from L1, or stage entry for a later
  slice with early metadata. Allow a separate destination while the prior
  table is live. During each Q or output projection and SDPA, move only
  the fraction fitting both unused DRAM and link bandwidth. Drain before
  the first source SDPA. Keep key gather, cache writes, current rows and
  conflicting phases serial. Assume instantaneous pause and resume. No
  measured overlap, host wait credit or buffer fit is implied.

| Tokens | Prefix | Serial, 120 cores (ms) | Serial, 110 cores (ms) | Prefetch, 110 cores (ms) |
|---:|---:|---:|---:|---:|
| 5120 | 0 | 28.210 | 28.264 | 28.264 |
| 5120 | 131072 | 30.036 | 30.090 | 29.930 |
| 5120 | 1024000 | 41.568 | 41.622 | 41.463 |
| 8192 | 917504 | 49.208 | 49.700 | 49.407 |

These are partial device scenarios. At 120 cores every eligible phase
exhausts its modeled DRAM budget. At 110 cores (RA.1 matmul cap applied
uniformly as sensitivity) spare bandwidth appears. Only the last row meets
DJ's single-request engine thresholds. The 5120 prefetch cases are hypothetical.

## Historical check

From a checkout containing the DJ revision, run

```sh
git show 554541d6bae:models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/RA.1_rows_wd4.json |
  python -m models.demos.deepseek_v3_d_p.analysis.dsv41.wd4
```

[WD.4 provenance and extraction](reuse.md#reconciliation-checks) cover
`aae21931bb4`, four packed 2048-token segments. Compare ordinary steady
keys only. Each cell sums device milliseconds across **all** layers of that
role, pairing 131072 / 1024000 prior tokens per segment. Match projections
by operand, the four MoE programs, SDPA and ring score by name. Verify one
call per expected layer and operation. No coefficients were fitted.

| Role | WD.4 matched | Model matched | Unexplained difference | Other WD.4 | Retired WD.4 |
|---|---:|---:|---:|---:|---:|
| L0 | 2.490 / 2.331 | 1.563 / 1.563 | 0.927 / 0.769 | 1.035 / 2.625 | 0 / 0 |
| L1 | 2.632 / 2.530 | 1.563 / 1.563 | 1.069 / 0.967 | 2.325 / 5.197 | 0 / 0 |
| L2,8 | 7.209 / 16.287 | 3.644 / 6.466 | 3.565 / 9.821 | 4.100 / 3.308 | 0 / 1.280 |
| L14 | 3.564 / 7.711 | 1.822 / 3.233 | 1.742 / 4.478 | 2.988 / 2.632 | 0 / 0.692 |
| 15 readers | 41.842 / 39.447 | 23.459 / 23.459 | 18.383 / 15.988 | 10.477 / 9.730 | 0 / 0 |
| L20 | 0.038 / 0.038 | 0.019 / 0.019 | 0.019 / 0.019 | 0.524 / 0.518 | 0 / 0 |
| Outside layers | 0 / 0 | 0 / 0 | 0 / 0 | 0.321 / 0.253 | 0 / 0 |

Other includes small calls, transfers and fused boundaries without direct
matches. Retired includes both historical top-k calls and the long block
selection chain. The model's full serial column in the script includes
today's selection. Historical medians cannot identify launch gaps or
overlap. The reader residual dominates in aggregate and the source gap grows
with history. Scheduled score extent, routing and actual core use need
matched traces before attributing these differences or predicting latency.
