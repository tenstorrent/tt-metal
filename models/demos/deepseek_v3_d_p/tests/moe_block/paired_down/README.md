# GLM 5.3 paired down projection

This is an opt-in Blackhole experiment for a 4×4 Ring×Ring mesh with SP4, TP4 and 2,560 tokens. It runs as a standalone TTNN generic op. The model still calls the existing MoE head.

## Why change ownership?

The current head multiplies each rank's 512 hidden features into 6,144 partial outputs and reduces them over the ring. Here, adjacent ranks first exchange the 512-feature slices. Even ranks compute output columns 0–3,071 and odd ranks compute 3,072–6,143. Each rank uses all four hidden slices and sends finished output halves back to the token owner.

Each rank owns five 32-token rows. It also computes two rows for its next neighbor and three for its previous neighbor. Neighboring sets overlap on five rows, so a rank forwards those five hidden slices one more hop. Each rank computes ten rows at half width. The useful matrix work stays the same.

| Average per chip | Current | Paired |
| --- | ---: | ---: |
| Hidden BF16 tile hops | 0 | 480 |
| Output BF16 tile hops | 2,880 | 480 |
| Total after gate/up | 2,880 | 960 |
| Down weights | 3.1875 MiB | 6.375 MiB |

One tile hop moves 2,048 bytes across one link. Counts exclude packet headers, the input gather and router traffic. The paired layout needs a second copy of the weights across TP. Its additional 3.1875 MiB per layer assumes replacement of the existing layout. Model-wide memory fit is still open.

## Reproduce

Use a release checkout with a 4×4 Blackhole torus carve active. From the repository root run

```sh
./build_metal.sh --release
scripts/run_safe_pytest.sh models/demos/deepseek_v3_d_p/tests/moe_block/paired_down/benchmark.py -vs --tb=short
```

The test uses seeded synthetic weights and activations. It instruments a temporary copy of the reference head to read the intermediate hidden tiles and saves the reference output. This capture depends on the single-chunk 2,560-token layout. Only the local hidden slice is provided to each chip for the timed run. The device performs both exchanges. Each of ten blocking trace replays starts with poisoned output and checks all 15,728,640 BF16 values against the reference.

The reported interval includes hidden and weight reads, communication, matrix work, reduction, port teardown and output writes. It uses the longest chip-local interval per replay, then takes the median across replays. The chip clocks are independent. This excludes input capture, host packing, gate/up, router, launch overhead and validation. Full-head latency and in-block speedup require an integrated run.

## WIP measurements

On a 4×4 Blackhole Ring×Ring carve the seeded benchmark measured **70.16 µs** median over ten traced runs (68.62–74.57 µs). A separate layer-6 checkpoint harness using captured GLM inputs measured **73.68 µs** (71.07–78.31 µs). Both matched the reference on every replay. The checkpoint run used the same device schedule with a separate input loader. The checkpoint and captures are external to this branch.

For the checkpoint case, waiting for all hidden slices and returning a whole 48-tile output segment at once took 80.26 µs. Streaming hidden slices through the matrix cores and draining the output in 12-tile groups saved 6.58 µs together. The planning budget of 67.41 µs assumes the last hidden row is ready at 88.24 µs and the whole head must finish by 155.65 µs. We still need to overlap 6.27 µs or shorten the stage before allowing for contention with the router.
