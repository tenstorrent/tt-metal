# Which WD.4 calls drive the gap?

Routed experts with combine and SDPA explain **17.90 of 25.71 ms** of the short-history RA.1 matched residual. At long history, three score calls alone contribute **10.83 of 32.04 ms**. Repeating the experiment reproduces aggregate costs more closely than moving between histories. A single multiplier across histories obscures this difference.

## Reproduce

From a checkout with DJ's survey snapshot, using the local Python environment, run

```bash
r=models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results
git show 554541d6bae:$r/RA.1_rows_wd4.json |
  python -m models.demos.deepseek_v3_d_p.analysis.dsv41.residuals \
    <(git show 554541d6bae:$r/RA.3_rows_wd4.json)
```

The same directory holds `RA.1_report.md`, `RA.3_report.md` and `RA.1_extract_wd4.py`. Blackhole Galaxy 8×4, node bh-glx-110-c10u02, four packed 2048-token requests, ordinary steady keys. RA.1 uses WD.4 at `aae21931bb4`, RA.3 repeats it at `20bac00bffe`. Per run the extractor selects the chip with the largest sum of real-time profiler intervals across the ladder. It sums that chip's intervals by call range and row, then takes each row's median over four runs. Rows alone do not establish warm-up count, completeness, overlap, dispatch waits or wall latency.

[Matching rules and remaining time](reference.md) apply. Use `wd4` for unmatched and retired rows, including the old long selection chain. The 197 one-call rows cover 57.77 / 68.34 ms of about 79.2 / 94.3 ms in RA.1. Layer plus recorded name or projection weight shape gives a correspondence to modeled work, without proving equal placement, execution order or physical traffic. The model uses a late query chip and [reference assumptions](ops.py). Counts and times below sum across the packed chunk. Roles and operations each partition matched rows, with MoE a subset.

## Sensitivity and held-out error

`residuals.factors(records, prefix=131072)` takes parsed RA.1 JSON. For each matched reference key it divides summed measured ms by summed `work.bounds().ideal_ns` converted to ms. Multiply the corresponding call's model time by this factor for a sensitivity scenario. Leave uncovered work separately identified. Fit once on RA.1 short (S = 131072 prior tokens per lane), then apply unchanged to long (L = 1024000) and the independent repeat. The final row fits RA.1 long separately to isolate repeatability. No transfer to other shapes, distributions, implementations or routes has been validated.

Each pair below gives signed error (prediction minus measurement) and sum of absolute **individual call** errors, in device ms. Fitting by operation forces the signed training total to zero. Even the matched-history repeat has appreciable variation across layers.

| Fit → test | Matched measured | Matched errors | MoE measured | MoE errors |
|---|---:|---:|---:|---:|
| S → RA.1 L | 68.344 | +5.983 / 8.202 | 31.805 | +2.015 / 3.001 |
| S → RA.3 S | 58.012 | −0.238 / 3.899 | 33.836 | −0.017 / 2.430 |
| S → RA.3 L | 67.858 | +6.469 / 8.230 | 31.869 | +1.950 / 2.782 |
| L → RA.3 L | 67.858 | +0.486 / 4.738 | 31.869 | −0.065 / 2.221 |

The CLI prints every key and role. Here residual means measured minus unscaled model in RA.1. The final column tests short factors on RA.3 long.

| Operation | Calls | S factor | Residual S / L (ms) | Signed / absolute (ms) |
|---|---:|---:|---:|---:|
| Routed experts + combine | 20 | 1.907 | 9.095 / 7.885 | +1.087 / 1.439 |
| SDPA | 20 | 7.497 | 8.806 / 8.145 | +0.855 / 1.564 |
| Ring score | 3 | 3.910 | 1.835 / 10.831 | +3.571 / 3.571 |
| Q B projection | 20 | 1.760 | 1.832 / 1.795 | +0.119 / 0.206 |
| Dispatch | 20 | 1.207 | 1.263 / 0.535 | +0.796 / 0.976 |
| MoE tail | 20 | 2.201 | 0.944 / 0.958 | +0.033 / 0.104 |
| MoE head | 20 | 0.891 | −0.688 / −0.778 | +0.034 / 0.263 |

In RA.1 long, readers contribute 15.99 ms residual across 15 layers, versus 14.30 ms across just three sources including L14. Score accounts for most of the source residual. Even with matched-history factors the two window layers together overpredict RA.3 long by 0.38 ms. Both share one SDPA factor with the 18 sparse layers.

## Physical checks

The CLI prints summed resource times from `Work.bounds()`. Divide each by measured time for modeled demand as a fraction of assumed peak over that interval. These partial ratios omit SFPU work and cannot identify actual bottlenecks.

* **Routed experts + combine.** At 1536 balanced assignments per chip, 12 active experts and one weight read, the RA.1 short 19.127 ms includes modeled demands of 10.032 ms DRAM (52%), 6.114 ms fabric (32%) and 3.277 ms FPU (17%). They can overlap. BFP4 weights alone require 12 × 3 × 5120 × 2304 × 576/1024 bytes per layer. Capture per-chip expert loads, padded rows and link traffic before attributing the remaining gap to imbalance or contention.
* **SDPA.** The default assumes maximum history reuse. Reading all 512 picks anew for each of 256 queries costs an extra (256 − 1) × 512 × 320 bytes per sparse layer, about 1.47 ms across 18 layers at 512 GB/s. This alone cannot explain 8.81 ms. Measure gather locality, conversion and softmax costs separately.
* **Score.** The valid-pair FPU term grows from 0.631 to 4.864 ms while measured time grows from 2.465 to 15.695 ms. Both histories show a 524288 × 128 key operand. Allocated shape alone cannot establish scheduled tiles. Collect executed tile counts and grid assignments before fitting a fixed overhead.
* **Head.** The model charges gather and reduce-scatter together on a single directed cut at 50 GB/s. Its 6.291 ms exceeds even the measured 5.603 ms. RA.1's `RA.1_roofline.py` uses both ring directions at 100 GB/s in aggregate for the same TP4 volume, halving that term. DJ's `ttnn/ttnn/bringup/ds41/moe_block/moe_head/README.md` describes per-direction port senders. Verify direction balance and actual critical traffic before treating this as a bound. The sub-unit factor flags incompatible assumptions.
