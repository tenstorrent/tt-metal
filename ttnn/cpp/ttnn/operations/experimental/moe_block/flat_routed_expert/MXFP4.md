# Experiment: MXFP4 expert weights, converted on the fly

Not meant to merge. It lets the flat routed expert read weights in the format the models are released in (MXFP4) and
turn them into bfp8 on the compute cores while the matmul runs, instead of converting them to bfp4 beforehand.

**Why.** An MXFP4 weight is one of 0, 0.5, 1, 1.5, 2, 3, 4, 6 and a sign, times a power-of-two scale shared by 32
elements along K (the matmul's reduction axis). bfp4 cannot hold that: it shares an exponent over 16 elements along N,
and 3 magnitude bits do not cover 0.5 next to 4. bfp8 holds it exactly but reads almost twice the bytes from DRAM.

## Results

Experts alone, one Blackhole chip (QuietBox), uniform routing, LoFi, real weights (four experts a model), us (device
profiler, `FLAT_LAB_ACT=1` everywhere):

| case | bfp4 | MXFP4 | bfp8 |
|---|---|---|---|
| Kimi K3.1 4x4 2.5K | 2185 | 2212 | 4030 |
| Kimi K3.1 4x4 10K | 2494 | 2511 | 4393 |
| Kimi K3.1 8x4 5K | 1163 | 1182 | 2096 |
| DeepSeek V4.1 Flash 4x4 2.5K | 1022 | 1036 | 1871 |
| DeepSeek V4.1 Flash 4x4 10K | 1263 | 1273 | 2211 |
| DeepSeek V4.1 Flash 8x4 5K | 567 | 583 | 991 |
| DeepSeek V4.1 Flash 8x4 10K | 649 | 674 | 1130 |

- The MXFP4 outputs are bit-identical to bfp8's in every row. Error against torch with the exact weights (random x):
  1.9-2.0%, against 19-21% with bfp4. What is left is bfp8 activations and LoFi.
- DeepSeek V4.1 Flash end to end (8x4 Galaxy, 5K chunks, 56,320 tokens; PR #70775 plus this op): 42.9K tok/s against
  45.4K with bfp4, KV cache error against a GPU reference 0.200 against 0.208 (mean relative L2; the reference is
  another revision of the model). About 200 us a layer of that slowdown is not explained yet.

## How it works

1. **Host, at load time** (`mxfp4_pack.py`, in the test directory): a lossless repack. Codes are renumbered so that a
   few shifts, ANDs and adds give the bfp8 mantissa; -0 becomes 0 (the decoder cannot take it); each scale becomes the
   exponent of the two 16-element bfp8 rows it covers; tiles are stored transposed, [N, K], so that those rows run along
   K. Eight tiles make a unit: 4096 B of codes, two tiles interleaved by nibble, then 512 B of exponents. That is
   576 B a tile, as bfp4.
2. **Unpack**: the raw units go straight to DEST as 32-bit words, between the matmul's own unpacks.
3. **Decode** (`kernels/mx_decode.hpp`): the PACK thread runs the SFPU in its half of DEST, 17 operations for 8 codes a
   lane, about 97-100 cycles a tile with the packing, while MATH runs the matmul in the other half. Three areas rotate:
   one unit lands, one decodes, one is packed.
4. **Matmul**: reads the decoded bfp8 ring with in1 transposed. `kernels/mx_stream.hpp` keeps the threads in step.

The decoded ring takes L1 from the other buffers, and the decode competes with the activation for the PACK thread, so
there is also a cheaper activation (`FLAT_LAB_ACT=1`, `kernels/glu_faces.hpp`).

## Running it

    pytest tests/ttnn/unit_tests/operations/experimental/moe_block/flat_routed_expert/test_flat_routed_expert_mxfp4.py

Random MXFP4 weights by default; `MXFP4_WEIGHTS=<safetensors file or checkpoint directory>` (and `MXFP4_LAYER=<n>`) for
real ones. It checks that MXFP4 and bfp8 outputs are identical and logs time and error for MXFP4, bfp8 and bfp4 (time:
only where the real-time profiler gives records; it gave none on the QuietBox).

Everything is switched by environment variables, read when the program is built. They are not part of the program cache's
key: clear that cache after changing one in a running process.

| variable | meaning |
|---|---|
| `FLAT_LAB_MX`, `FLAT_LAB_MXD` | decoded ring in tiles, gate/up and down cores; `FLAT_LAB_MX` turns MXFP4 on |
| `FLAT_LAB_RING`, `FLAT_LAB_DRING` | raw ring: experts (gate/up), percent of a load (down) |
| `FLAT_LAB_XR`, `FLAT_LAB_MT` | x ring in blocks, row tiles a sub-block |
| `FLAT_LAB_ACT` | 1: the cheaper activation |
| `FLAT_LAB_MXPROF`, `FLAT_LAB_MXABL`, `FLAT_LAB_MXABLD`, `FLAT_LAB_HS` | profiling and timing-only ablations |

## Limits

- The settings are tuned by hand for each model; nothing chooses them. Not supported or not tested: the down projection
  K split, column passes, pinning.
- Models whose experts fill L1 (MiniMax-M4, Mistral Large 4) have no room for a decoded expert.
- `llk_pack_untilize.h` loses two static asserts (a narrower last block is fine here).
