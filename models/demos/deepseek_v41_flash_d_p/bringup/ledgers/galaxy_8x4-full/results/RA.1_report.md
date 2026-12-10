# RA.1 (per-layer roofline assessment): every unique layer type, 8192-token chunk, 131,072 and 1,024,000

Measurement and analysis only: no model, test or op change. Recompute: `python3 RA.1_roofline.py RA.1_rows_wd4.json`
(serving path) and `RA.1_rows_dec.json` (decoder layers); the rows come from `RA.1_extract_wd4.py` /
`RA.1_extract_profiles.py`.

## What was measured (facts)

- **Serving path (layers 0-19 + layer 20's KV head): reused WD.4** (code aae21931bb4; the model, its forks and
  ttnn / tt_metal are byte-identical to today's head 74928377197: `git diff` of those paths is empty). 4x2k steady,
  harness entry, real-time profiler, every call's device ms on the ladder's slowest chip, median of 4 profiled runs.
  Raw: /scratch/dnijemcevic/wd4/wd4.json.gz.
- **Decoder layers (20-39; they run only with the decoder skip off): new, today, head 74928377197.** The framework
  profile (tests/test_profile.py, real-time profiler, per-op rows of all 40 layers, slowest chip per call), one 8192
  request at 131072 and 1024000, `DS41_DECODER_SKIP=off DS41_PACKED=off`, 3 runs a position, one model load on the
  resident runner, 0 program builds. The packed 4x2k path cannot run the decoder (it asserts the serving skip), so
  these rows are the single-request path; layer 3 of the same runs is given as the reference (3.58 ms vs 3.43 packed
  at 131k). Device ms a chunk, 40 layers: 171.2-171.9 (131k), 274.7-278.9 (1M). Raw:
  /scratch/dnijemcevic/ra1/profiles/. No wall from these runs is used anywhere.
- Per-layer ms below are per layer (a type's layers averaged). "Ratio" = measured / roofline of the modelled ops
  (unmodelled small ops excluded from the ratio). Times are a chunk, per chip (every chip does the same work).

## Assumptions (each with its source)

| quantity | value | source |
|---|---|---|
| clock | 1.35 GHz | the device-reported AICLK in the WD.4 record (1.3509); under load the stamps give 1.31 (WD.4): rooflines ~3 % low |
| FPU, HiFi2 | 2048 FLOP/cycle a core (a 32x32x32 tile MAC = 32 cycles) | owner |
| FPU, LoFi | 4096 FLOP/cycle a core (one pass instead of two) | inference; tech_reports/GEMM_FLOPS |
| matmul cores | the op's own core count, at most 110 | WD.4 record; Galaxy core rule |
| DRAM | 512 GB/s a chip (8 GDDR6 channels x 64 GB/s) | tech_reports/CCLs/CCL_bandwidth.md (a per-bank measurement agrees) |
| Ethernet | 25 GB/s a link a direction (BH Galaxy links at half the 50 GB/s rate) | CCL_bandwidth.md, Blackhole Galaxy section |
| links | 2 a neighbour a direction, torus on both axes (8-ring, 4-ring); 100 GB/s out a chip an axis | spec fabric FABRIC_2D_TORUS_XY; DS41-315 |
| traffic | uniform destinations: mean 2.0 hops on the 8-ring, 1.0 on the 4-ring | inference |
| PCIe | Gen5 **x1** (3.94 GB/s) on 28 chips, Gen5 x8 (31.5 GB/s) on 4 | this node's sysfs (current_link_speed / width) |
| formats | bfp8 1.0625 B, bfp4 0.5625 B, bf16 2 B an element | tile formats |
| precision | attention / q_a / engram matmuls HiFi2; routed experts and shared expert LoFi; indexer score exact LoFi | settings.py, moe_block_v2_adapter.py |
| MoE load | uniform: 1536 token-picks a chip a layer (8192 x 6 / 32); 12 experts a chip | inference (no census used) |
| sparse SDPA | 512 top-k + 128 window keys a query row, MQA 64 heads x 512; the picked rows read once per query row (no reuse) | config.json; inference |

Every op's roofline is max(FPU time, DRAM bytes / 512 GB/s, link bytes / link rate), i.e. assuming the op overlaps its
own compute, memory and links perfectly. Bytes = weights + inputs + outputs at their formats. A ratio below 1 means
the op beats the assumption (e.g. the dispatch at 1M: rows bound for one chip sent once, or links above 25 GB/s).
"none (latency)" = no modelled byte or FLOP count makes it the bound: fixed cost per call.

## Per unique layer type
### Serving path (layers 0-19 + layer 20's KV head; 4x2k steady; WD.4 record)

#### window (L0): 3.53 / 4.96 ms a layer (131k / 1M)

| module | measured ms 131k / 1M | bound | roofline ms 131k / 1M | ratio 131k / 1M |
|---|---|---|---|---|
| MoE experts + combine | 0.948 / 0.808 | DRAM | 0.528 / 0.528 | 1.8x / 1.5x |
| history decode / pack (per chunk) | 0.000 / 1.325 | DRAM | 0.000 / 0.126 | - / 10.5x |
| attention: wq_b / wo_a / wo_b | 0.554 / 0.562 | DRAM | 0.308 / 0.308 | 1.8x / 1.8x |
| MoE dispatch (CCL) | 0.362 / 0.275 | link | 0.305 / 0.305 | 1.2x / 0.9x |
| MoE head: router + shared expert | 0.267 / 0.305 | link | 0.157 / 0.157 | 1.7x / 1.9x |
| mHC pre | 0.248 / 0.249 | DRAM | 0.061 / 0.061 | 4.0x / 4.0x |
| attention: sparse SDPA | 0.220 / 0.252 | DRAM | 0.068 / 0.068 | 3.2x / 3.7x |
| attention: RoPE | 0.194 / 0.206 | DRAM | 0.131 / 0.131 | 1.5x / 1.6x |
| mHC post (attention) | 0.182 / 0.214 | DRAM | 0.051 / 0.051 | 3.6x / 4.2x |
| engram upload (device side of the host copy) | 0.008 / 0.368 | none (latency) | 0.000 / 0.000 | - / - |
| mHC post (FFN) + window carry | 0.100 / 0.101 | DRAM | 0.055 / 0.055 | 1.8x / 1.8x |
| q_a projection | 0.090 / 0.090 | DRAM | 0.024 / 0.024 | 2.1x / 2.1x |
| MoE tail | 0.088 / 0.079 | link | 0.020 / 0.020 | 4.5x / 4.0x |
| history sends (CCL) | 0.145 / 0.002 | link | 0.006 / 0.000 | 22.8x / - |
| window carry (CCL) | 0.069 / 0.072 | link | 0.005 / 0.005 | 6.4x / 7.0x |
| norms | 0.048 / 0.048 | DRAM | 0.001 / 0.001 | 7.1x / 7.1x |

#### window + engram (L1): 4.96 / 7.73 ms a layer (131k / 1M)

| module | measured ms 131k / 1M | bound | roofline ms 131k / 1M | ratio 131k / 1M |
|---|---|---|---|---|
| history decode / pack (per chunk) | 0.076 / 3.473 | DRAM | 0.005 / 0.146 | 14.1x / 23.7x |
| engram | 1.444 / 1.000 | DRAM | 0.538 / 0.531 | 2.6x / 1.9x |
| MoE experts + combine | 0.916 / 0.948 | DRAM | 0.528 / 0.528 | 1.7x / 1.8x |
| attention: wq_b / wo_a / wo_b | 0.564 / 0.548 | DRAM | 0.308 / 0.308 | 1.8x / 1.8x |
| MoE dispatch (CCL) | 0.312 / 0.349 | link | 0.305 / 0.305 | 1.0x / 1.1x |
| attention: sparse SDPA | 0.399 / 0.225 | DRAM | 0.068 / 0.068 | 5.8x / 3.3x |
| MoE head: router + shared expert | 0.289 / 0.319 | link | 0.157 / 0.157 | 1.8x / 2.0x |
| mHC post (attention) | 0.201 / 0.217 | DRAM | 0.051 / 0.051 | 3.9x / 4.2x |
| attention: RoPE | 0.209 / 0.193 | DRAM | 0.131 / 0.131 | 1.6x / 1.5x |
| mHC post (FFN) + window carry | 0.171 / 0.164 | DRAM | 0.055 / 0.055 | 3.1x / 3.0x |
| MoE tail | 0.101 / 0.090 | link | 0.020 / 0.020 | 5.1x / 4.6x |
| q_a projection | 0.089 / 0.090 | DRAM | 0.024 / 0.024 | 2.1x / 2.1x |
| window carry (CCL) | 0.054 / 0.070 | link | 0.005 / 0.005 | 6.4x / 9.6x |
| history sends (CCL) | 0.113 / 0.007 | link | 0.006 / 0.000 | 17.9x / - |
| norms | 0.018 / 0.018 | DRAM | 0.001 / 0.001 | 7.1x / 7.1x |

#### compressed-KV source (L2, L8): 5.65 / 10.44 ms a layer (131k / 1M)

| module | measured ms 131k / 1M | bound | roofline ms 131k / 1M | ratio 131k / 1M |
|---|---|---|---|---|
| indexer | 1.048 / 5.597 | FPU | 0.280 / 1.862 | 3.5x / 3.0x |
| MoE experts + combine | 0.871 / 0.897 | DRAM | 0.528 / 0.528 | 1.7x / 1.7x |
| compressor | 0.605 / 0.598 | link | 0.112 / 0.149 | 1.9x / 1.4x |
| attention: sparse SDPA | 0.543 / 0.539 | DRAM | 0.150 / 0.150 | 3.6x / 3.6x |
| indexer top-k | 0.441 / 0.640 | DRAM | 0.033 / 0.074 | 13.5x / 8.2x |
| attention: wq_b / wo_a / wo_b | 0.490 / 0.505 | DRAM | 0.308 / 0.308 | 1.6x / 1.6x |
| MoE dispatch (CCL) | 0.364 / 0.320 | link | 0.305 / 0.305 | 1.2x / 1.0x |
| MoE head: router + shared expert | 0.280 / 0.268 | link | 0.157 / 0.157 | 1.8x / 1.7x |
| mHC post (attention) | 0.204 / 0.179 | DRAM | 0.051 / 0.051 | 4.0x / 3.5x |
| attention: RoPE | 0.170 / 0.183 | DRAM | 0.131 / 0.131 | 1.3x / 1.4x |
| mHC post (FFN) + window carry | 0.170 / 0.167 | DRAM | 0.055 / 0.055 | 3.1x / 3.0x |
| attention index table | 0.143 / 0.144 | none (latency) | 0.000 / 0.000 | - / - |
| history sends (CCL) | 0.121 / 0.112 | link | 0.006 / 0.000 | 19.1x / - |
| window carry (CCL) | 0.079 / 0.147 | link | 0.005 / 0.005 | 11.1x / 24.2x |
| MoE tail | 0.082 / 0.094 | link | 0.020 / 0.020 | 4.2x / 4.8x |
| index-key sends (CCL) | 0.039 / 0.041 | link | 0.003 / 0.003 | 14.6x / 15.3x |

#### source + engram (L14): 6.55 / 11.04 ms a layer (131k / 1M)

| module | measured ms 131k / 1M | bound | roofline ms 131k / 1M | ratio 131k / 1M |
|---|---|---|---|---|
| indexer | 1.031 / 5.178 | FPU | 0.280 / 1.862 | 3.4x / 2.7x |
| engram | 0.998 / 0.992 | FPU | 0.531 / 0.531 | 1.8x / 1.8x |
| MoE experts + combine | 0.903 / 0.874 | DRAM | 0.528 / 0.528 | 1.7x / 1.7x |
| compressor | 0.581 / 0.580 | link | 0.112 / 0.149 | 1.9x / 1.4x |
| indexer top-k | 0.441 / 0.692 | DRAM | 0.033 / 0.074 | 13.4x / 8.9x |
| attention: wq_b / wo_a / wo_b | 0.490 / 0.487 | DRAM | 0.308 / 0.308 | 1.6x / 1.6x |
| attention: sparse SDPA | 0.495 / 0.455 | DRAM | 0.150 / 0.150 | 3.3x / 3.0x |
| MoE dispatch (CCL) | 0.347 / 0.346 | link | 0.305 / 0.305 | 1.1x / 1.1x |
| MoE head: router + shared expert | 0.291 / 0.277 | link | 0.157 / 0.157 | 1.8x / 1.8x |
| mHC post (attention) | 0.185 / 0.182 | DRAM | 0.051 / 0.051 | 3.6x / 3.5x |
| mHC post (FFN) + window carry | 0.175 / 0.176 | DRAM | 0.055 / 0.055 | 3.2x / 3.2x |
| attention: RoPE | 0.171 / 0.170 | DRAM | 0.131 / 0.131 | 1.3x / 1.3x |
| attention index table | 0.143 / 0.143 | none (latency) | 0.000 / 0.000 | - / - |
| window carry (CCL) | 0.062 / 0.197 | link | 0.005 / 0.005 | 7.9x / 33.7x |
| MoE tail | 0.076 / 0.162 | link | 0.020 / 0.020 | 3.9x / 8.3x |
| history sends (CCL) | 0.122 / 0.081 | link | 0.006 / 0.000 | 19.2x / - |
| index-key sends (CCL) | 0.039 / 0.041 | link | 0.003 / 0.003 | 14.4x / 15.2x |

#### reuse (L3-7, 9-13, 15-19): 3.49 / 3.28 ms a layer (131k / 1M)

| module | measured ms 131k / 1M | bound | roofline ms 131k / 1M | ratio 131k / 1M |
|---|---|---|---|---|
| MoE experts + combine | 0.974 / 0.900 | DRAM | 0.528 / 0.528 | 1.8x / 1.7x |
| attention: sparse SDPA | 0.531 / 0.499 | DRAM | 0.150 / 0.150 | 3.5x / 3.3x |
| attention: wq_b / wo_a / wo_b | 0.494 / 0.493 | DRAM | 0.308 / 0.308 | 1.6x / 1.6x |
| MoE dispatch (CCL) | 0.374 / 0.335 | link | 0.305 / 0.305 | 1.2x / 1.1x |
| MoE head: router + shared expert | 0.280 / 0.272 | link | 0.157 / 0.157 | 1.8x / 1.7x |
| mHC post (attention) | 0.195 / 0.184 | DRAM | 0.051 / 0.051 | 3.8x / 3.6x |
| attention: RoPE | 0.173 / 0.172 | DRAM | 0.131 / 0.131 | 1.3x / 1.3x |
| mHC post (FFN) + window carry | 0.171 / 0.167 | DRAM | 0.055 / 0.055 | 3.1x / 3.0x |
| q_a projection | 0.089 / 0.089 | DRAM | 0.024 / 0.024 | 2.1x / 2.1x |
| MoE tail | 0.087 / 0.082 | link | 0.020 / 0.020 | 4.4x / 4.2x |
| window carry (CCL) | 0.054 / 0.054 | link | 0.005 / 0.005 | 6.4x / 6.5x |
| norms | 0.018 / 0.018 | DRAM | 0.001 / 0.001 | 7.3x / 7.2x |
| index-key sends (CCL) | 0.029 / 0.000 | link | 0.000 / 0.000 | 80.8x / - |

#### L20 KV head only (serving): 0.56 / 0.56 ms a layer (131k / 1M)

| module | measured ms 131k / 1M | bound | roofline ms 131k / 1M | ratio 131k / 1M |
|---|---|---|---|---|
| compressor | 0.561 / 0.556 | link | 0.113 / 0.113 | 1.6x / 1.6x |

### Decoder layers (run only with the decoder skip off; single 8192 request; RA.1 profiles)

#### reuse L3 (same run, reference): 3.58 / 4.27 ms a layer (131k / 1M)

| module | measured ms 131k / 1M | bound | roofline ms 131k / 1M | ratio 131k / 1M |
|---|---|---|---|---|
| MoE experts + combine | 0.927 / 0.870 | DRAM | 0.528 / 0.528 | 1.8x / 1.6x |
| attention: sparse SDPA | 0.566 / 0.826 | DRAM | 0.150 / 0.150 | 3.8x / 5.5x |
| attention: wq_b / wo_a / wo_b | 0.501 / 0.662 | DRAM | 0.308 / 0.308 | 1.6x / 2.1x |
| MoE head: router + shared expert | 0.385 / 0.369 | link | 0.157 / 0.157 | 2.4x / 2.3x |
| MoE dispatch (CCL) | 0.361 / 0.360 | link | 0.305 / 0.305 | 1.2x / 1.2x |
| mHC post (attention) | 0.229 / 0.393 | DRAM | 0.051 / 0.051 | 4.5x / 7.7x |
| attention: RoPE | 0.172 / 0.349 | DRAM | 0.131 / 0.131 | 1.3x / 2.7x |
| mHC post (FFN) + window carry | 0.178 / 0.151 | DRAM | 0.055 / 0.055 | 3.2x / 2.7x |
| q_a projection | 0.091 / 0.092 | DRAM | 0.024 / 0.024 | 2.1x / 2.1x |
| attention: other | 0.076 / 0.106 | link | 0.003 / 0.003 | 22.6x / 34.1x |
| MoE: to_layout | 0.071 / 0.071 | none (latency) | 0.000 / 0.000 | - / - |
| norms | 0.019 / 0.019 | DRAM | 0.001 / 0.001 | 7.6x / 7.6x |

#### decoder candidate (L20, full): 8.12 / 27.34 ms a layer (131k / 1M)

| module | measured ms 131k / 1M | bound | roofline ms 131k / 1M | ratio 131k / 1M |
|---|---|---|---|---|
| indexer | 2.439 / 15.872 | FPU | 0.706 / 3.794 | 3.4x / 3.8x |
| indexer top-k | 0.858 / 6.233 | DRAM | 0.139 / 1.032 | 6.2x / 6.0x |
| MoE experts + combine | 1.273 / 1.021 | DRAM | 0.528 / 0.528 | 2.4x / 1.9x |
| attention: sparse SDPA | 0.535 / 0.545 | DRAM | 0.150 / 0.150 | 3.6x / 3.6x |
| attention: wq_b / wo_a / wo_b | 0.501 / 0.502 | DRAM | 0.308 / 0.308 | 1.6x / 1.6x |
| attention: other | 0.321 / 0.669 | link | 0.003 / 0.003 | 27.4x / 159.3x |
| MoE dispatch (CCL) | 0.459 / 0.459 | link | 0.305 / 0.305 | 1.5x / 1.5x |
| compressor | 0.393 / 0.394 | link | 0.113 / 0.113 | 1.7x / 1.8x |
| MoE head: router + shared expert | 0.374 / 0.385 | link | 0.157 / 0.157 | 2.4x / 2.5x |
| engram | 0.151 / 0.475 | link | 0.051 / 0.051 | 3.0x / 9.4x |
| mHC post (attention) | 0.234 / 0.240 | DRAM | 0.051 / 0.051 | 4.6x / 4.7x |
| mHC post (FFN) + window carry | 0.227 / 0.174 | DRAM | 0.055 / 0.055 | 4.1x / 3.2x |
| attention: RoPE | 0.173 / 0.173 | DRAM | 0.131 / 0.131 | 1.3x / 1.3x |
| q_a projection | 0.097 / 0.097 | DRAM | 0.024 / 0.024 | 2.1x / 2.1x |
| MoE: to_layout | 0.071 / 0.071 | none (latency) | 0.000 / 0.000 | - / - |
| norms | 0.019 / 0.018 | DRAM | 0.001 / 0.001 | 7.7x / 7.6x |

#### decoder re-index (L24, 28, 32, 36): 6.85 / 23.39 ms a layer (131k / 1M)

| module | measured ms 131k / 1M | bound | roofline ms 131k / 1M | ratio 131k / 1M |
|---|---|---|---|---|
| indexer | 2.038 / 12.130 | FPU | 0.573 / 3.582 | 3.5x / 3.1x |
| indexer top-k | 0.856 / 6.256 | DRAM | 0.139 / 1.032 | 6.1x / 6.1x |
| MoE experts + combine | 1.005 / 1.061 | DRAM | 0.528 / 0.528 | 1.9x / 2.0x |
| attention: sparse SDPA | 0.554 / 0.556 | DRAM | 0.150 / 0.150 | 3.7x / 3.7x |
| MoE head: router + shared expert | 0.382 / 0.705 | link | 0.157 / 0.157 | 2.4x / 4.5x |
| attention: wq_b / wo_a / wo_b | 0.500 / 0.499 | DRAM | 0.308 / 0.308 | 1.6x / 1.6x |
| MoE dispatch (CCL) | 0.430 / 0.461 | link | 0.305 / 0.305 | 1.4x / 1.5x |
| attention: other | 0.277 / 0.560 | link | 0.003 / 0.003 | 41.2x / 149.0x |
| mHC post (attention) | 0.224 / 0.583 | DRAM | 0.051 / 0.051 | 4.4x / 11.4x |
| mHC post (FFN) + window carry | 0.228 / 0.222 | DRAM | 0.055 / 0.055 | 4.1x / 4.0x |
| attention: RoPE | 0.173 / 0.173 | DRAM | 0.131 / 0.131 | 1.3x / 1.3x |
| q_a projection | 0.097 / 0.097 | DRAM | 0.024 / 0.024 | 2.1x / 2.1x |
| MoE: to_layout | 0.071 / 0.071 | none (latency) | 0.000 / 0.000 | - / - |
| norms | 0.019 / 0.019 | DRAM | 0.001 / 0.001 | 7.6x / 7.6x |

#### decoder reuse (L21-23, 25-27, ...): 3.79 / 3.86 ms a layer (131k / 1M)

| module | measured ms 131k / 1M | bound | roofline ms 131k / 1M | ratio 131k / 1M |
|---|---|---|---|---|
| MoE experts + combine | 1.062 / 1.037 | DRAM | 0.528 / 0.528 | 2.0x / 2.0x |
| attention: sparse SDPA | 0.549 / 0.550 | DRAM | 0.150 / 0.150 | 3.7x / 3.7x |
| attention: wq_b / wo_a / wo_b | 0.499 / 0.498 | DRAM | 0.308 / 0.308 | 1.6x / 1.6x |
| MoE dispatch (CCL) | 0.409 / 0.434 | link | 0.305 / 0.305 | 1.3x / 1.4x |
| MoE head: router + shared expert | 0.378 / 0.407 | link | 0.157 / 0.157 | 2.4x / 2.6x |
| mHC post (attention) | 0.242 / 0.245 | DRAM | 0.051 / 0.051 | 4.7x / 4.8x |
| mHC post (FFN) + window carry | 0.224 / 0.254 | DRAM | 0.055 / 0.055 | 4.1x / 4.6x |
| attention: RoPE | 0.172 / 0.172 | DRAM | 0.131 / 0.131 | 1.3x / 1.3x |
| q_a projection | 0.091 / 0.091 | DRAM | 0.024 / 0.024 | 2.1x / 2.1x |
| attention: other | 0.078 / 0.083 | link | 0.003 / 0.003 | 23.1x / 25.4x |
| MoE: to_layout | 0.071 / 0.071 | none (latency) | 0.000 / 0.000 | - / - |
| norms | 0.019 / 0.019 | DRAM | 0.001 / 0.001 | 7.6x / 7.6x |

Notes on the tables:
- "history decode / pack (per chunk)" is the index-key history decode (unpack_fp8_rows_targets, 3 calls) and the
  owned compressed-KV packs (ckv_bfp4_rows_targets): per chunk, filed under the layer interval they run in (L0 / L1).
- The MoE's inner parts are fused: router + shared expert are one program (moe_head), the routed experts + combine
  another. Their split is not measurable without kernel zones inside those programs (an op change): the rooflines
  of the parts are inference. moe_head: shared expert 18.1 GFLOP (0.03 ms LoFi) but bound by its TP ring traffic
  (x all-gather + down reduce-scatter, 15.7 MB, 0.16 ms). Experts + combine: expert weights 239 MB a chip a layer
  (0.47 ms DRAM) + activations; the combine's return sends (0.31 ms of links) overlap in the bound; done one after
  the other the floor would be 0.83 ms.

## Whole chunk, serving path (all layers summed; ms a chunk)

| module | 131k measured / roofline / gap | 1M measured / roofline / gap | bound |
|---|---|---|---|
| MoE experts + combine | 19.1 / 10.6 / **8.6** | 17.9 / 10.6 / **7.4** | DRAM (expert weights) |
| indexer score (L2, L8, L14) | 3.1 / 0.8 / 2.3 | 16.4 / 5.6 / **10.8** | FPU |
| attention: sparse SDPA | 10.2 / 2.8 / **7.3** | 9.5 / 2.8 / **6.7** | DRAM (KV rows) |
| mHC post (both residuals) | 7.2 / 2.1 / **5.1** | 7.0 / 2.1 / **4.9** | DRAM |
| attention: wq_b / wo_a / wo_b | 10.0 / 6.2 / 3.8 | 10.0 / 6.2 / 3.8 | DRAM (weights) |
| history decode / pack | ~0 | 4.8 / 0.3 / 4.5 | DRAM |
| MoE head (router + shared expert) | 5.6 / 3.2 / 2.5 | 5.5 / 3.2 / 2.4 | links (TP ring) |
| compressor | 2.4 / 0.5 / 1.9 | 2.3 / 0.6 / 1.8 | many small ops |
| indexer top-k | 1.3 / 0.1 / 1.2 | 2.0 / 0.2 / 1.8 | DRAM |
| MoE tail | 1.7 / 0.4 / 1.3 | 1.7 / 0.4 / 1.4 | latency |
| window carry, history and key sends (CCL) | 2.5 / 0.2 / 2.3 | 1.9 / 0.1 / 1.8 | latency |
| MoE dispatch | 7.4 / 6.1 / 1.3 | 6.6 / 6.1 / 0.5 | links (at the bound) |
| **device total** | **79.5 / ~41 (modelled 37.2 + 3.9 unmodelled)** | **94.6 / ~47** | |

The wall adds the host's exposed time: 8.4 ms (131k) / 9.6 ms (1M) above the device (WD.4 section 1; not an op).
Host transfers: the engram rows upload is a host job of 1.4-2.1 ms a chunk (WD.4) for 0.84 MB a chip, whose PCIe
floor is 0.21 ms at Gen5 x1 (7-10x); it is hidden (layer 1's wait 0.01-0.02 ms). The token-ids read-back is 0.72 ms
of host latency (bytes negligible).

Decoder layers (off the serving path, decoder skip off), whole chunk layers 20-39: 92.4 ms measured vs 38.1 roofline
at 131k; 178.8 vs 57.7 at 1M, where the candidate / re-index indexer score (64.4 vs 18.1 FPU) and its top-k (31.3 vs
5.2 DRAM) are 72 ms of the 121 ms gap.

## Top gaps (serving path, ms a chunk)

1. **Routed experts + combine: 7.4-8.6 ms over the DRAM floor (1.7-1.8x).** Every layer reads 239 MB of expert
   weights a chip; at 512 GB/s that is 0.47 ms, measured 0.8-0.95 ms. Either the weight stream reaches only ~55 %
   of DRAM bandwidth or the combine's sends do not overlap it (serial floor 0.83 ms matches the measurement).
2. **Indexer score at 1M: 10.8 ms over the FPU floor (2.9x; 2.3 ms at 131k, 3.5x).** 3 source layers, each 1.07 TFLOP (32 heads x 256 rows x 512k keys x 128) at
   LoFi on 110 cores = 1.8 ms a call, measured 5.2 ms.
3. **Sparse SDPA: 6.7-7.3 ms (3.3-3.6x).** 0.15 ms floor a layer (KV rows read once per query row; 0.07 ms of FPU),
   measured 0.50-0.57 ms. The floor with KV reuse between query rows would be lower still.
4. **mHC post (both residuals): ~5 ms (3-3.8x).** 26 MB a call should take 0.05 ms; measured 0.13 ms (FFN side) and
   0.18-0.23 ms (attention side).
5. **Attention projections wq_b / wo_a / wo_b: 3.8 ms (1.6x)** of weight streaming (124 MB a layer, 0.31 ms vs
   0.49 ms). At 1M the history decode / pack (4.5 ms, 18x its DRAM floor) is larger than this one.

What is at its bound: the MoE dispatch (1.0-1.2x of the links) and RoPE (1.3x).
