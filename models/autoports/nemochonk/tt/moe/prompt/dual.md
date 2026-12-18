# Split routed weights in prompt MoE

Only `--dual` in `tt.moe.prompt.check` selects this layout locally. The
model-wide switch is `MoE.dual`. It implies the original 32-input MXFP4
groups, M32 routed tiles, a transposed second matmul input, and separate
high and low streams. Keep the usual packed BFP8_B path as the control.

## Estimate before implementation

Each chip processes the same selected rows and owns one quarter of the
channels. An M32 group reads 96 tiles on each of eight banks in **each**
of W1 and W2. The complete expert set shrinks by
`28 × 512 × 2 × 8 × 96 × (1088 - 896) = 4,227,858,432` bytes per chip
(3.9375 GiB), before allocator overhead.

Per group at 512 GB/s the weight floor falls from 3.264 to 2.688 µs. Three
workers per bank handle each stage. With distinct W1 and W2 workers and
full overlap, the HiFi4 math floor at 1.35 GHz goes from
`96 × 64 / (3 × 1350) = 1.517` to 3.034 µs. These bounds cover routed
weights and products only. Projection, dispatch, activation, output and
cross-chip reductions also contribute to the full elapsed time.

Counts below use the 4096 genuine teacher rows in `reference/_local/fp4096`,
summing the ceiling of each expert count divided by 32. The actual TT
routes can differ at top-10 ties. The check prints their group count.

| Layer | Groups | BFP8 weight ms | Split weight ms | Split math ms, even lanes | Split math ms, busiest lane |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 1515 | 4.945 | 4.072 | 4.597 | 5.170 |
| 27 | 1542 | 5.033 | 4.145 | 4.678 | 5.261 |

The production assignment at 4096 rows gives lane zero 6 of every 16
groups (568 and 578 here). Job 1797602934 took 10.20–10.69 ms for
the full 4096-row program across the shared-expert variants. Estimated
split time is 10–12 ms. The shorter DRAM transfers can overlap the second
dot, though source reconfiguration and unpack cost are uncertain. The
small dot in 1797604258 took 47.07 µs with two operands vs 53.10 µs with
one. Its 1,587 BF16 differences illustrate that lossless weight recovery
does not guarantee identical accumulation.

## Storage and checks

The two weight buffers take exactly the existing 208,896 bytes per
worker. During BF16 projection CB26 covers the first 72 tiles and CB3
holds the final 24 followed by six unused tiles. The projection consumes
four ordered 24-tile stripes in one FP32 destination. Once routing
finishes, CB1 holds two 128-tile BFP4_B slots, each with 96 live tiles.
CB2 holds two 96-tile BFP2_B slots. No padding crosses the DRAM link.
The high and low products accumulate into the same FP32 registers before
the existing nonlinear activation or output packing. The kernel supports
the production four-stripe projection, ordinary packet reads and HiFi4.
Other experimental pipeline variants have guards.

CPU validation covered descriptor sizes and a host simulation of the
reader source with both projection roles, 34- and 48-word record strides,
all banks, all three lanes and 1,542 groups. Packet offsets, alignment,
bounds and both ring wraps passed. Cached streams for layers 5 and 27,
both matrices, experts 0, 63, 64 and 511, reconstructed exactly across
four chips against the original MXFP4 checkpoint.

Run through the device job wrapper, using the same command without
`--dual` for the BFP8 control.

```sh
python -m models.autoports.nemochonk.tt.audit tt.moe.prompt.check \
  "$M/reference/_local/fp4096" --cache "$M/.work/cache" \
  --rows 128 512 1024 2048 4096 --layers 5 27 --profile --dual
```

The standard FP32 comparisons, router checks, rank equality and
eager/traced equality stay enabled. End-to-end KL and served-path
checks are still needed before using this mode by default.

Estimated 0.20–0.30 agent hours. Implementation, static checks and CPU
validation took 0.15 agent hours, excluding queued device validation.

## Source-only format switch

The prompt check accepts `--dual --fast-dual 0 1` for a paired
comparison. Mode zero retains both format updates and matmul init calls.
Mode one only refreshes the transposed weights on srcA. Blackhole
`llk_unpack_reconfig_data_format_srca` obtains the new FIFO page size
from the CB. Both operands map four full 16×16 faces to the same
exponent family with no transition to integer data. W1 retains its
post-activation matmul initialization. W2 only changes the source.

A reduction of 200 cycles per format transition would save at most
0.171 ms across the busiest lane over 578 groups before overlap.
The CPU compute mock checked 513 groups and 128 projection panels
per role in both modes, including accumulation order and activation
placement. CLI checks covered default, paired and invalid options.
Estimated 0.05 agent h, actual 0.03 through CPU checks.
