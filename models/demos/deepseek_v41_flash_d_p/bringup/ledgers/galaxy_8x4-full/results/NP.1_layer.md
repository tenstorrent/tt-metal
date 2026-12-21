# NP.1 layer check: the fused KV compressor op as a native C++ op vs its Python generic route

Written by `models/demos/deepseek_v41_flash_d_p/tests/kvc/test_kvc_native_layer.py` (op level on the held 8x4 mesh, no model load; fixed-seed data of the model's per-chip shapes, every chip its own data). The model does not call the op yet (KC.1 integrates it): the per-chunk saving is the estimate at 4 calls a chunk (one a KV source).

| case | call | valid | mismatch | repeat | cache growth (C++) | host us generic (before) | host us native (after) | host us native_direct | device us generic | device us native | calls a chunk | host ms a chunk saved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r2_640_full | p [640, 1024] fp32 -> latent [320, 512] bf16 + records [320, 320] u8 | 320 / 320 (then 317) | 0.0 | 0.0 | 0 | 1467.5 | 32.0 | 30.3 | 17.79 | 17.7 | 4 | 5.742 |
| r2_640_partial | p [640, 1024] fp32 -> latent [320, 512] bf16 + records [320, 320] u8 | 283 / 320 (then 320) | 0.0 | 0.0 | 0 | 1452.8 | 31.6 | 30.4 | 17.63 | 17.63 | 4 | 5.685 |
| r1_640_full | p [640, 512] fp32 -> latent [640, 512] bf16 + records [640, 320] u8 | 640 / 640 (then 637) | 0.0 | 0.0 | 0 | 1511.7 | 31.8 | 30.8 | 13.99 | 13.99 | 4 | 5.920 |
| r1_640_partial | p [640, 512] fp32 -> latent [640, 512] bf16 + records [640, 320] u8 | 579 / 640 (then 640) | 0.0 | 0.0 | 0 | 1476.9 | 31.9 | 30.7 | 14.01 | 13.99 | 4 | 5.780 |
| r2_1024_full | p [1024, 1024] fp32 -> latent [512, 512] bf16 + records [512, 320] u8 | 512 / 512 (then 509) | 0.0 | 0.0 | 0 | 2184.6 | 32.1 | 30.7 | 30.31 | 30.37 | 4 | 8.610 |
| r2_1024_partial | p [1024, 1024] fp32 -> latent [512, 512] bf16 + records [512, 320] u8 | 507 / 512 (then 512) | 0.0 | 0.0 | 0 | 2146.8 | 32.4 | 30.7 | 30.29 | 30.22 | 4 | 8.458 |
| r1_1024_full | p [1024, 512] fp32 -> latent [1024, 512] bf16 + records [1024, 320] u8 | 1024 / 1024 (then 1021) | 0.0 | 0.0 | 0 | 2136.6 | 32.3 | 30.6 | 22.94 | 22.94 | 4 | 8.417 |
| r1_1024_partial | p [1024, 512] fp32 -> latent [1024, 512] bf16 + records [1024, 320] u8 | 724 / 1024 (then 1024) | 0.0 | 0.0 | 0 | 2233.2 | 32.5 | 30.8 | 22.95 | 22.91 | 4 | 8.803 |

mismatch / repeat: latent max abs diff + records bytes that differ, summed over every chip (0 = identical bytes). Host us: a warm call (both outputs allocated by the call, as the op does), perf_counter over 40 calls, the median of 5 rounds alternating the routes. native = ttnn.operations.ds41_kv_compressor.ds41_kv_compressor = ttnn.ds41_kv_compressor (the model's entry, the C++ op), native_direct = its nanobind function (no FastOperation wrapper), generic = the pre-port Python route (ProgramDescriptor built in Python + ttnn.generic_op). Device us: real-time profiler, slowest chip, 20 calls a section.
