# Paired down projection on Blackhole

For GLM 5.3 at 2,560 tokens the shared expert now exchanges narrow hidden slices and returns finished output halves. The down projection runs in the existing MoE head launch, overlapping weight reads and routing. The [standalone experiment](https://github.com/tenstorrent/tt-metal/tree/0e3cd57a857ced00e6a2da8643e4c9c5782d435c/models/demos/deepseek_v3_d_p/tests/moe_block/paired_down) is on the original development branch.

## What changed

The TP4 ring previously multiplied each chip's 512 hidden features into 6,144 partial outputs, then reduced across chips. Now even ranks compute columns 0–3,071 and odd ranks compute 3,072–6,143. Each rank reads all four 512-feature input slices for its half. It computes five 32-token rows for itself, two for its next neighbor and three for its previous neighbor. The overlapping rows between neighbors tell each port which five hidden strips to relay a second hop.

* **Traffic** falls from 2,880 to 960 BF16 tile hops per chip after gate/up. Half carry hidden slices and half carry outputs. One tile hop moves 2,048 bytes across one link. The calculation excludes packet headers, the input gather and router traffic.
* **Arithmetic** stays at ten half-width rows per chip. Each leader multicasts a slice when both links finish. The matrix cores accumulate in FP32 and reproduce the previous ring's intermediate BF16 rounding and addition order. Tile 90 is the original reduction direction boundary.
* **Memory** grows by 2.46 MiB per chip per eligible layer over the original implementation. Both projection schedules share one cached tensor across input lengths.
* **Selection** is limited to the GLM dimensions on a 4×4 Ring×Ring mesh, SP4, TP4, two links per direction, BF8 weights and one full 640-token SP shard. The builder checks the grid, K step, packet size and L1 regions. The ordinary reduce-scatter path handles other shapes, including Kimi's latent projection.

## Weight storage

Each DRAM bank stores consecutive streams for the matrix cores it serves. Each stream reserves the maximum it needs across TP ranks, so rotations of the down projection fit. Previously every stream reserved the grid-wide maximum. Bank ownership, read sizes, L1 buffers and math are unchanged. The paired panels start after the longest bank's ordinary streams.

| Shared weights per chip and layer | Original | With paired panels | After packing |
| --- | ---: | ---: | ---: |
| GLM 5.3 | 13.95 MiB | 20.32 MiB | 16.40 MiB |
| Kimi K3.1 | 45.55 MiB | N/A | 41.85 MiB |

On GLM the ordinary streams shrink from 1,680 to 1,208 tiles per bank. The paired panels add 768 tiles per bank. Each BF8 tile occupies 1,088 bytes and the device has eight banks. Kimi uses 5,042 tiles per bank, down from 5,488. The figures exclude router and routed expert weights. Full-model memory fit remains unverified.

**Regenerate prepared head weights after changing builds.** The new offsets apply to ordinary and paired layouts. In both directions between 2,560 and 10,240 tokens, GLM reused the same device weight address and matched the saved output and route words.

## Development measurements

The runs below used the same experimental lossless dispatch on both sides. They isolate the paired projection during development. The head works with the standard BF16 dispatch on main and has no dependency on the transport optimization.

The table shows medians over 35 traced full-block replays on a 4×4 Blackhole Ring×Ring carve, with layer 6 checkpoint weights and captured GLM 5.3 activations. Each replay uses the slowest chip for the head. The block span runs from head start to tail completion on each chip and then takes the maximum. It includes dispatch and routed experts plus combine.

| 2,560 tokens | Head µs | Full block µs |
| --- | ---: | ---: |
| Existing schedule | 161.25 | 1,225.67 |
| Paired, early router prefix, prototype | 154.79 | 1,218.38 |
| Paired, all router scores early, prototype | 155.32 | 1,220.59 |
| Paired, early router prefix, integrated | 154.91 | 1,217.92 |
| Paired, compact weight storage | 154.84 | 1,219.32 |

The integrated result met the 155.65 µs head target. The improvement is about 4% on the head and 0.6% on this block. The first three rows share an A/B run. The last two rows used separate release builds with native weight packing. The full output and route words matched the saved reference exactly. The 130 checks of valid per-chip data and block outputs also passed. Timing variation in the other operations contributes to the block difference.

**155.65 µs is the original latency target.** With fewer tile hops the Ethernet floor itself changes. At 25 GB/s on each of four lanes, the new schedule's modeled 8,519,680 bytes of per-chip traffic, including the gather and logits, take at least 85.20 µs. That is about 55% utilization at 154.84 µs. The original schedule's 124.52 µs floor no longer describes the traffic.

In a separate six-case comparison, compact packing changed median head times by less than 0.2% at 2,560, 5,120 and 10,240 tokens on both models. Its demonstrated benefit is lower memory use.

The compact layout also passed synthetic accuracy checks on 8×4 Ring×Ring for GLM at 10,240 tokens and DeepSeek V4.1 Flash at 5,120. On 4×4 Ring×Ring, padded inputs passed with 1,600 valid GLM tokens and 1,500 valid Kimi tokens out of 2,560.

## Run the repository check

With the 4×4 Blackhole Ring×Ring carve active, run from the repository root. This test uses synthetic data and the model's accuracy threshold. The checkpoint trace and the captured activations used for the measurements are external.

```sh
./build_metal.sh --release
scripts/run_safe_pytest.sh models/demos/deepseek_v3_d_p/tests/moe_block/test_moe_block_models.py::test_moe_block_accuracy -k glm53-xy4-2560 -vs --tb=short
```
