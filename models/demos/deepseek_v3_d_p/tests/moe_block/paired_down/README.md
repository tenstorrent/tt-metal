# Paired down projection on Blackhole

For GLM 5.3 at 2,560 tokens the shared expert now exchanges narrow hidden slices and returns finished output halves. The down projection runs in the existing MoE head launch, overlapping weight reads and routing. The [standalone experiment](https://github.com/tenstorrent/tt-metal/tree/0e3cd57a857ced00e6a2da8643e4c9c5782d435c/models/demos/deepseek_v3_d_p/tests/moe_block/paired_down) is preserved at the previous commit.

## What changed

The TP4 ring previously multiplied each chip's 512 hidden features into 6,144 partial outputs, then reduced across chips. Now even ranks compute columns 0–3,071 and odd ranks compute 3,072–6,143. Each rank reads all four 512-feature input slices for its half. It computes five 32-token rows for itself, two for its next neighbor and three for its previous neighbor. The overlapping rows between neighbors tell each port which five hidden strips to relay a second hop.

* **Traffic** falls from 2,880 to 960 BF16 tile hops per chip after gate/up. Half carry hidden slices and half carry outputs. One tile hop moves 2,048 bytes across one link. The calculation excludes packet headers, the input gather and router traffic.
* **Arithmetic** stays at ten half-width rows per chip. Each leader multicasts a slice when both links finish. The matrix cores accumulate in FP32 and reproduce the previous ring's intermediate BF16 rounding and addition order. Tile 90 is the original reduction direction boundary.
* **Memory** grows by 6.375 MiB per chip per eligible layer. The weight cache spans chunk sizes, so this WIP appends paired panels to the existing bank layout. This cost also applies to longer calls that share the packing. Replacing the original down layout everywhere would reduce the incremental cost to 3.1875 MiB. Model-wide memory fit remains unverified.
* **Selection** is limited to the GLM dimensions on a 4×4 Ring×Ring mesh, SP4, TP4, two links per direction, BF8 weights and one full 640-token SP shard. The builder checks the grid, K step, packet size and L1 regions. The ordinary reduce-scatter path handles other shapes, including Kimi's latent projection.

## Measured impact

The table shows medians over 35 traced full-block replays on a 4×4 Blackhole Ring×Ring carve, with layer 6 checkpoint weights and captured GLM 5.3 activations. Each replay uses the slowest chip for the head. The block span runs from head start to tail completion on each chip and then takes the maximum. It includes dispatch and routed experts plus combine.

| 2,560 tokens | Head µs | Full block µs |
| --- | ---: | ---: |
| Existing schedule | 161.25 | 1,225.67 |
| Paired, early router prefix, prototype | 154.79 | 1,218.38 |
| Paired, all router scores early, prototype | 155.32 | 1,220.59 |
| Paired, early router prefix, integrated | 154.91 | 1,217.92 |

The integrated result met the 155.65 µs head target. The improvement is about 4% on the head and 0.6% on this block. The first three rows share an A/B run. The last row used a separate release build with native weight packing. The full output and route words matched the saved reference exactly. The 130 checks of valid per-chip data and block outputs also passed. Timing variation in the other operations contributes to the block difference.

A separate six-case run measured 154.72 µs for the same head. **155.65 µs is the original latency target.** With fewer tile hops the Ethernet floor itself changes. At 25 GB/s on each of four lanes, the new schedule's modeled 8,519,680 bytes of per-chip traffic, including the gather and logits, take at least 85.20 µs. That is about 55% utilization at 154.72 µs. The original schedule's 124.52 µs floor no longer describes the traffic.

Reprepare the weights after changing builds. The extra panels change the cached tensor layout.

## Run the repository check

With the 4×4 Blackhole Ring×Ring carve active, run from the repository root. This test uses synthetic data and the model's accuracy threshold. The checkpoint trace and the captured activations used for the measurements are external.

```sh
./build_metal.sh --release
scripts/run_safe_pytest.sh models/demos/deepseek_v3_d_p/tests/moe_block/test_moe_block_models.py::test_moe_block_accuracy -k glm53-xy4-2560 -vs --tb=short
```
