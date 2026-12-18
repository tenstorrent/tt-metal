# Device job ledger

304 completed jobs through 2026-12-18 23:02:42 UTC. Total 6.8394 device hours.

Each line measures command start through exit, including JIT, setup, checks, and any triage. Queue time, snapshot setup and post-exit board resets are outside the interval. A zero exit code records completion only. See [REPORT.md](REPORT.md) for estimates, kernel timings, failures, accuracy and decisions.

The shape column lists selected numeric or boolean CLI options. Build references index the explicit command-line kernel options below. Module defaults and flags internal to a probe are defined in its recorded commit. The command arguments themselves remain private.

| Job | UTC | Revision | Module | Shape or checks | Build | Exit | Seconds | Hours |
|---:|---|---|---|---|---:|---:|---:|---:|
| 1 | 12-18 15:27:04 | 6dcd52de3bb | standalone |  | – | 1 | 13.5 | 0.00375 |
| 2 | 12-18 15:29:00 | 0fb2cfafbb3 | standalone |  | – | 0 | 10.8 | 0.00299 |
| 3 | 12-18 15:29:26 | 9ce8141f889 | serving.verify | context 4096 pool 65536 | – | 1 | 7.3 | 0.00201 |
| 4 | 12-18 15:29:59 | 9c0042dbe62 | serving.verify | context 4096 pool 65536 | – | 1 | 49.8 | 0.01383 |
| 5 | 12-18 15:31:03 | 9c0042dbe62 | serving.verify | context 4096 pool 65536 | – | 1 | 43.0 | 0.01195 |
| 6 | 12-18 15:33:55 | fa0fd6f4dc9 | tests.projection |  | – | 0 | 8.3 | 0.00229 |
| 7 | 12-18 15:35:22 | 8842326375f | tests.vector |  | – | 1 | 8.3 | 0.00229 |
| 8 | 12-18 15:35:49 | 0c249a7a218 | tests.vector |  | – | 0 | 8.0 | 0.00222 |
| 9 | 12-18 15:37:37 | 2553aed9c71 | tt.fabric_probe |  | – | 1 | 7.8 | 0.00216 |
| 10 | 12-18 15:37:54 | 2553aed9c71 | standalone |  | – | 0 | 7.5 | 0.00209 |
| 11 | 12-18 15:38:34 | 5de658b006f | tests.mix |  | – | 1 | 9.8 | 0.00271 |
| 12 | 12-18 15:40:28 | 811fdd4ab71 | tests.mix |  | – | -9 | 130.0 | 0.03612 |
| 13 | 12-18 15:44:21 | f2a002088f8 | tt.fabric_probe |  | – | 1 | 9.5 | 0.00264 |
| 14 | 12-18 15:46:14 | 6e45bf17926 | tt.attention.probe |  | – | 1 | 8.8 | 0.00243 |
| 15 | 12-18 15:46:23 | 6e45bf17926 | tt.moe.probe | visits 0 | – | 1 | 12.8 | 0.00354 |
| 16 | 12-18 15:46:36 | 6e45bf17926 | tests.mix |  | – | 0 | 8.5 | 0.00236 |
| 17 | 12-18 15:46:45 | 6e45bf17926 | tests.front |  | – | -9 | 59.3 | 0.01646 |
| 18 | 12-18 15:49:27 | e30da49c7da | tt.fabric_probe |  | – | 0 | 6.5 | 0.00181 |
| 19 | 12-18 15:49:34 | e30da49c7da | tt.moe.probe | visits 0 | – | 1 | 7.5 | 0.00209 |
| 20 | 12-18 15:49:42 | e30da49c7da | tt.attention.probe |  | – | 1 | 8.8 | 0.00243 |
| 21 | 12-18 15:49:51 | e30da49c7da | tests.front |  | – | 0 | 11.3 | 0.00313 |
| 22 | 12-18 15:50:34 | a2761c89d43 | tt.moe.probe | visits 0 | – | 1 | 13.5 | 0.00375 |
| 23 | 12-18 15:50:59 | 10ae8c917cc | tt.attention.probe |  | – | 0 | 7.8 | 0.00215 |
| 24 | 12-18 15:52:23 | 8f3296e606b | tt.moe.probe | visits 0 | – | 0 | 13.8 | 0.00382 |
| 25 | 12-18 15:52:40 | 8f3296e606b | tt.moe.probe | visits 0 5 18 23 47 rows 1 3 16 32 | – | 0 | 33.3 | 0.00924 |
| 26 | 12-18 15:53:14 | bda7d6fb1c7 | tt.attention.probe | timing | – | 0 | 20.0 | 0.00556 |
| 27 | 12-18 15:53:34 | bda7d6fb1c7 | tt.controller.probe |  | – | 0 | 10.8 | 0.00299 |
| 28 | 12-18 15:54:10 | bc83c84cfaa | tt.attention.probe |  | – | 0 | 7.8 | 0.00215 |
| 29 | 12-18 15:56:19 | 4c3c376c20a | tt.tail.probe |  | – | -9 | 127.5 | 0.03541 |
| 30 | 12-18 16:00:10 | 5e37418c7cf | tt.conv.probe |  | – | 1 | 9.3 | 0.00257 |
| 31 | 12-18 16:00:19 | e5bea54a3df | tt.moe.prefill.probe | visits 0 | – | 1 | 17.0 | 0.00473 |
| 32 | 12-18 16:02:20 | 3e5639a6656 | tt.tail.probe |  | – | 1 | 11.0 | 0.00306 |
| 33 | 12-18 16:04:14 | 150bd0480ce | tt.attention.check_prefill |  | – | 0 | 19.8 | 0.00549 |
| 34 | 12-18 16:04:34 | 150bd0480ce | tt.conv.probe |  | – | 0 | 9.5 | 0.00264 |
| 35 | 12-18 16:04:44 | 150bd0480ce | tt.moe.prefill.probe | visits 0 | – | 0 | 15.8 | 0.00438 |
| 36 | 12-18 16:05:00 | 150bd0480ce | tt.tail.probe |  | – | 0 | 11.5 | 0.00320 |
| 37 | 12-18 16:05:12 | 150bd0480ce | tt.decoder.probe |  | – | 1 | 14.5 | 0.00403 |
| 38 | 12-18 16:07:10 | a54ef04881e | tt.moe.prefill.probe | visits 5 18 23 47 rows 32 128 512 579 2048 | – | 1 | 22.3 | 0.00619 |
| 39 | 12-18 16:07:32 | 578947ccdbc | tt.attention.probe | timing | – | 0 | 19.0 | 0.00528 |
| 40 | 12-18 16:07:52 | 578947ccdbc | tt.tail.probe |  | – | 1 | 12.3 | 0.00341 |
| 41 | 12-18 16:08:04 | 578947ccdbc | tt.decoder.probe |  | – | 0 | 36.1 | 0.01002 |
| 42 | 12-18 16:09:11 | bd49b57c475 | tt.tail.probe |  | – | 0 | 12.5 | 0.00348 |
| 43 | 12-18 16:09:33 | 2f6db9947ba | tt.moe.prefill.probe | visits 0 5 18 | – | 1 | 30.0 | 0.00834 |
| 44 | 12-18 16:10:03 | 1c86ba4e7d7 | tt.decoder.check_graph |  | – | 0 | 174.0 | 0.04835 |
| 45 | 12-18 16:12:58 | 1f5c9e068cd | tt.attention.probe |  | – | 0 | 25.8 | 0.00717 |
| 46 | 12-18 16:13:24 | 1f5c9e068cd | tt.moe.prefill.probe | visits 0 5 23 47 rows 32 128 512 579 2048 | – | 1 | 30.3 | 0.00841 |
| 47 | 12-18 16:14:13 | cbcb08edfa8 | tt.decoder.bench |  | – | -9 | 123.6 | 0.03433 |
| 48 | 12-18 16:18:01 | e036736cf19 | tt.attention.check_prefill |  | – | 1 | 9.5 | 0.00264 |
| 49 | 12-18 16:18:11 | d59018a5e17 | tt.wide_reduce.probe | rows 128 512 1024 2048 stress | – | 0 | 11.8 | 0.00327 |
| 50 | 12-18 16:18:23 | d59018a5e17 | tt.decoder.bench |  | – | 1 | 61.3 | 0.01703 |
| 51 | 12-18 16:19:24 | 31fee0bef95 | tt.sampler.probe |  | – | 1 | 9.0 | 0.00250 |
| 52 | 12-18 16:19:34 | d59018a5e17 | tt.moe.prefill.probe | visits 18 23 47 0 5 rows 32 128 512 579 2048 | – | 1 | 44.5 | 0.01237 |
| 53 | 12-18 16:20:18 | 31fee0bef95 | serving.verify | context 65536 pool 131072 speed | – | 1 | 1121.3 | 0.31146 |
| 54 | 12-18 16:39:00 | 6d25cf86a51 | tt.decoder.bench |  | – | 0 | 69.8 | 0.01940 |
| 55 | 12-18 16:40:10 | 6d25cf86a51 | tests.accuracy | resume | – | 1 | 73.3 | 0.02037 |
| 56 | 12-18 16:41:24 | 2d5f1ec3bac | tt.sampler.probe |  | – | 1 | 8.5 | 0.00236 |
| 57 | 12-18 16:41:33 | cb4872ea63f | tt.wide_reduce.probe | rows 32 128 512 608 1024 2048 stress | – | 0 | 12.8 | 0.00354 |
| 58 | 12-18 16:41:46 | 95556b160f4 | tt.attention.check_prefill |  | – | 0 | 20.8 | 0.00577 |
| 59 | 12-18 16:42:07 | 790c6958674 | tt.stripe.probe |  | – | 0 | 9.3 | 0.00257 |
| 60 | 12-18 16:42:16 | bf42b9d305d | tt.stripe.probe |  | – | 0 | 12.0 | 0.00334 |
| 61 | 12-18 16:42:29 | af1422bd6bf | tt.wide_reduce.conv_probe |  | – | 1 | 8.8 | 0.00243 |
| 62 | 12-18 16:42:38 | f11be068b10 | tt.wide.check_output |  | – | 0 | 9.3 | 0.00257 |
| 63 | 12-18 16:42:48 | f17b9e8d9b9 | tt.sampler.probe |  | – | 0 | 17.8 | 0.00494 |
| 64 | 12-18 16:43:06 | 8b8e978196a | tt.decoder.probe |  | 1 | 0 | 20.3 | 0.00563 |
| 65 | 12-18 16:43:26 | e403f518757 | tt.wide.probe |  | – | 0 | 24.3 | 0.00674 |
| 66 | 12-18 16:43:51 | 4af7e29c8d4 | tt.wide_reduce.conv_probe |  | – | 1 | 8.8 | 0.00243 |
| 67 | 12-18 16:44:00 | 8b8e978196a | tt.decoder.bench | contexts 32768 128 | 1 | 0 | 65.3 | 0.01815 |
| 68 | 12-18 16:45:06 | eb14fa03f7f | tt.wide_reduce.conv_probe |  | – | 0 | 11.0 | 0.00306 |
| 69 | 12-18 16:45:17 | 359f3d108b7 | tt.attention.probe |  | – | 0 | 74.3 | 0.02064 |
| 70 | 12-18 16:46:32 | dc33f62869f | tests.divergence |  | – | 1 | 81.6 | 0.02266 |
| 71 | 12-18 16:47:54 | f02957a74d6 | tt.attention.check_prefill | profile compare | – | 0 | 50.0 | 0.01390 |
| 72 | 12-18 16:48:44 | f02957a74d6 | tt.moe.probe | visits 0 5 rows 1 16 | – | 0 | 24.0 | 0.00667 |
| 73 | 12-18 16:49:08 | e7c0abf8fbe | tt.decoder.probe |  | 2 | 0 | 19.0 | 0.00528 |
| 74 | 12-18 16:49:28 | 34c9a0ef97e | tt.sampler.integration_probe |  | – | 1 | 11.3 | 0.00313 |
| 75 | 12-18 16:49:39 | 74f0d55414a | tt.wide_reduce.conv_probe |  | – | 0 | 13.8 | 0.00382 |
| 76 | 12-18 16:49:54 | 678c4a907d8 | tt.wide.check_output |  | – | 0 | 9.3 | 0.00257 |
| 77 | 12-18 16:50:03 | a0bbd34910d | tt.attention.check_prefill | profile | – | 0 | 37.8 | 0.01049 |
| 78 | 12-18 16:50:41 | a0bbd34910d | tt.moe.prefill.probe | visits 18 23 47 0 5 rows 32 128 512 579 2048 | – | 1 | 44.0 | 0.01223 |
| 79 | 12-18 16:51:26 | e7c0abf8fbe | tests.divergence |  | 2 | 0 | 84.4 | 0.02343 |
| 80 | 12-18 16:52:50 | e7c0abf8fbe | tt.decoder.bench |  | 2 | 0 | 82.1 | 0.02281 |
| 81 | 12-18 16:54:13 | d797892d76b | tt.wide.validate |  | – | 0 | 102.4 | 0.02843 |
| 82 | 12-18 16:55:56 | 678c4a907d8 | tt.wide.probe | rows 128 512 2048 | – | 0 | 28.8 | 0.00799 |
| 83 | 12-18 16:56:25 | e7f1786b048 | tt.sampler.integration_probe |  | – | 0 | 13.3 | 0.00368 |
| 84 | 12-18 16:56:38 | 53a75058ebf | tt.attention.check_prefill |  | – | 0 | 83.6 | 0.02322 |
| 85 | 12-18 16:58:02 | 076a3f21922 | tt.moe.prefill.probe | visits 0 5 18 23 47 rows 32 128 512 579 2048 | – | 1 | 49.3 | 0.01370 |
| 86 | 12-18 16:58:52 | 8695013240e | tt.sampler.probe |  | – | 0 | 16.0 | 0.00445 |
| 87 | 12-18 16:59:09 | 7d503b4ddd0 | tt.moe.probe | visits 0 5 18 23 47 rows 1 3 16 | – | 0 | 48.1 | 0.01335 |
| 88 | 12-18 16:59:57 | 187fa1bb039 | tt.attention.probe |  | – | 0 | 98.6 | 0.02739 |
| 89 | 12-18 17:01:36 | bfbd6e8c18b | tt.wide_reduce.conv_probe |  | – | 0 | 14.8 | 0.00410 |
| 90 | 12-18 17:01:51 | c80afc8a636 | serving.verify | context 65536 pool 131072 speed | – | 1 | 137.7 | 0.03824 |
| 91 | 12-18 17:04:09 | 18770b69b54 | tt.wide.validate |  | – | 0 | 115.4 | 0.03205 |
| 92 | 12-18 17:06:05 | 18770b69b54 | tt.sampler.integration_probe |  | – | 0 | 13.5 | 0.00375 |
| 93 | 12-18 17:06:19 | c6218324ecc | tt.attention.check_prefill | dynamic | – | 0 | 49.5 | 0.01376 |
| 94 | 12-18 17:07:09 | dbc1cd8afc8 | tt.stripe.probe |  | – | 0 | 13.0 | 0.00362 |
| 95 | 12-18 17:07:22 | 965f4e14116 | tt.wide.equal |  | – | 1 | 88.9 | 0.02468 |
| 96 | 12-18 17:08:51 | 6bceaf5bd59 | tt.attention.probe |  | – | 0 | 87.3 | 0.02426 |
| 97 | 12-18 17:10:19 | 92ba17f7f31 | tt.moe.precision_probe | visits 0 5 18 23 47 | – | 0 | 57.1 | 0.01586 |
| 98 | 12-18 17:11:17 | 0eac198c057 | tt.stripe.probe |  | – | 0 | 16.0 | 0.00445 |
| 99 | 12-18 17:11:33 | a767dbbaff3 | serving.verify | context 65536 pool 131072 speed | – | 0 | 787.6 | 0.21878 |
| 100 | 12-18 17:24:41 | 6bceaf5bd59 | tt.attention.check_prefill | profile | – | 0 | 40.3 | 0.01119 |
| 101 | 12-18 17:25:22 | aa6341459e8 | tt.moe.probe | visits 0 5 18 23 47 rows 1 3 16 | – | 0 | 36.0 | 0.01001 |
| 102 | 12-18 17:25:58 | 59f72534bd1 | tt.decoder.probe |  | 3 | 0 | 19.5 | 0.00542 |
| 103 | 12-18 17:26:18 | 0ba1092695b | tt.wide.equal |  | – | 0 | 75.1 | 0.02085 |
| 104 | 12-18 17:27:34 | f0480e816eb | tt.attention.probe |  | – | 0 | 75.1 | 0.02085 |
| 105 | 12-18 17:28:49 | e7910ff757e | tt.decoder.probe |  | 4 | 0 | 19.5 | 0.00542 |
| 106 | 12-18 17:29:09 | 83141bfadea | tt.moe.prefill.scaled_probe |  | – | 0 | 37.3 | 0.01036 |
| 107 | 12-18 17:29:47 | c3776a00ca5 | tests.divergence |  | 4 | 0 | 92.6 | 0.02572 |
| 108 | 12-18 17:31:20 | 61146f346af | tt.attention.check_prefill | dynamic | – | 0 | 14.3 | 0.00396 |
| 109 | 12-18 17:31:35 | 5af85a4b8eb | tt.wide.validate | rows 128 2048 | 5 | 0 | 135.9 | 0.03774 |
| 110 | 12-18 17:33:51 | 8a0e8569d2f | tests.check_hybrid |  | – | 0 | 105.6 | 0.02933 |
| 111 | 12-18 17:35:37 | 9fe8ad892e8 | tt.decoder.probe | batches 1 2 4 8 16 | 4 | 0 | 26.0 | 0.00723 |
| 112 | 12-18 17:36:03 | b248ff36a1a | tt.sampler.probe | rows 1 2 4 8 16 | – | -9 | 63.4 | 0.01760 |
| 113 | 12-18 17:38:50 | 43ae5d6b067 | tt.decoder.upload |  | – | 0 | 29.3 | 0.00813 |
| 114 | 12-18 17:39:20 | 61146f346af | tt.attention.probe | timing | – | 0 | 22.0 | 0.00612 |
| 115 | 12-18 17:39:42 | 52fa920d47e | tt.moe.prefill.scaled_probe | visits 0 5 18 23 47 | – | 0 | 54.3 | 0.01509 |
| 116 | 12-18 17:40:37 | 485a14c355c | tt.wide.equal |  | 6 | 0 | 84.9 | 0.02357 |
| 117 | 12-18 17:42:02 | a49929ad841 | tt.wide.probe | visits 0 5 18 23 rows 128 2048 | – | 1 | 14.5 | 0.00403 |
| 118 | 12-18 17:42:17 | c0545647df2 | tests.divergence |  | 7 | 0 | 89.1 | 0.02475 |
| 119 | 12-18 17:43:46 | cf298274388 | tt.moe.prefill.scaled_probe | visits 0 5 rows 128 512 2048 | – | 0 | 30.3 | 0.00841 |
| 120 | 12-18 17:44:17 | 086aa7a06df | tt.decoder.probe | compare batches 1 2 4 8 16 | 8 | 0 | 32.8 | 0.00911 |
| 121 | 12-18 17:44:50 | 6d8bbd7f48f | tests.divergence | contexts 32768 128 | 9 | -9 | 199.8 | 0.05551 |
| 122 | 12-18 17:49:53 | f60579606c5 | tt.moe.prefill.scaled_probe | visits 0 5 rows 128 512 2048 | – | 1 | 17.3 | 0.00480 |
| 123 | 12-18 17:50:11 | ae95e75ea9a | tt.attention.probe |  | – | 0 | 17.8 | 0.00493 |
| 124 | 12-18 17:50:29 | b245b224947 | tt.sampler.probe | rows 1 2 4 8 16 | – | 0 | 25.3 | 0.00702 |
| 125 | 12-18 17:50:55 | e3d8a59a782 | tt.wide.audit |  | – | 0 | 77.1 | 0.02141 |
| 126 | 12-18 17:52:12 | b91f9748707 | tt.attention.check_prefill | dynamic | – | 0 | 38.8 | 0.01077 |
| 127 | 12-18 17:52:52 | 65826cbdb2a | tests.hybrid_size |  | – | 0 | 70.8 | 0.01967 |
| 128 | 12-18 17:54:03 | 9e3f2af4917 | tt.moe.prefill.scaled_probe | visits 0 rows 128 2048 | – | 1 | 27.0 | 0.00751 |
| 129 | 12-18 17:54:30 | 507ef48ec7a | tt.wide.sweep |  | 10 | 0 | 88.3 | 0.02454 |
| 130 | 12-18 17:55:59 | d320fefc1bd | tt.attention.probe |  | – | 0 | 80.8 | 0.02245 |
| 131 | 12-18 17:57:20 | 75ecc9653bf | tt.wide.probe | visits 0 5 18 23 rows 128 2048 | – | 0 | 28.5 | 0.00792 |
| 132 | 12-18 17:57:49 | 87ec43e484f | tt.wide.equal |  | 11 | 0 | 49.0 | 0.01362 |
| 133 | 12-18 17:58:39 | 49f5ff27fe2 | tt.decoder.probe | compare batches 1 16 | 12 | 0 | 22.5 | 0.00626 |
| 134 | 12-18 17:59:01 | b245b224947 | tt.sampler.integration_probe |  | – | 0 | 15.3 | 0.00424 |
| 135 | 12-18 17:59:17 | ffe2cf50acc | tt.moe.prefill.scaled_probe | visits 0 rows 128 2048 | – | 0 | 39.5 | 0.01098 |
| 136 | 12-18 17:59:57 | 3b29b0bb11f | tt.decoder.probe | compare batches 1 2 4 8 16 visits 18 23 29 30 41 | 13 | 0 | 32.8 | 0.00911 |
| 137 | 12-18 18:00:30 | e96d974349d | tt.moe.prefill.scaled_probe | visits 0 5 rows 128 2048 | – | 0 | 28.8 | 0.00800 |
| 138 | 12-18 18:00:59 | 5841ad1ad75 | tt.attention.check_prefill | dynamic | – | 0 | 45.3 | 0.01258 |
| 139 | 12-18 18:01:45 | 5841ad1ad75 | tt.attention.probe |  | – | 0 | 18.3 | 0.00507 |
| 140 | 12-18 18:02:04 | 87ec43e484f | tests.fidelity |  | 14 | 0 | 130.9 | 0.03636 |
| 141 | 12-18 18:04:15 | 989088c185f | tt.attention.half_probe |  | – | 1 | 8.5 | 0.00236 |
| 142 | 12-18 18:04:24 | a4c0e5bba30 | tt.moe.prefill.scaled_probe | visits 0 5 rows 128 512 2048 | – | 0 | 26.0 | 0.00723 |
| 143 | 12-18 18:04:50 | 3aa27256d62 | tests.hybrid_wide |  | – | 0 | 75.9 | 0.02107 |
| 144 | 12-18 18:06:06 | 93034de1063 | tt.moe.prefill.scaled_probe | visits 0 5 rows 32 64 128 256 512 1024 2048 | – | 0 | 65.8 | 0.01829 |
| 145 | 12-18 18:07:13 | 46e8df25910 | tt.decoder.probe | compare batches 1 2 4 8 16 visits 0 5 18 23 41 | 15 | 0 | 35.8 | 0.00994 |
| 146 | 12-18 18:07:49 | 53bd63a9bd9 | tests.fidelity |  | 16 | 0 | 127.9 | 0.03554 |
| 147 | 12-18 18:09:57 | 53bd63a9bd9 | tt.wide.sweep |  | 17 | 0 | 94.6 | 0.02629 |
| 148 | 12-18 18:11:32 | c72e0815158 | tt.moe.prefill.scaled_probe | visits 0 5 rows 128 512 1024 2048 | – | 0 | 32.3 | 0.00897 |
| 149 | 12-18 18:12:05 | c72e0815158 | tt.moe.prefill.scaled_probe | visits 0 5 rows 128 512 1024 2048 | – | 0 | 33.5 | 0.00932 |
| 150 | 12-18 18:12:39 | 68327922216 | tt.decoder.probe | compare batches 1 2 4 8 16 visits 0 5 18 23 41 | 18 | 0 | 36.8 | 0.01022 |
| 151 | 12-18 18:13:16 | 58a807007ef | tt.moe.prefill.scaled_probe | visits 0 5 rows 128 512 1024 2048 | – | 0 | 30.3 | 0.00841 |
| 152 | 12-18 18:13:47 | 655c4939468 | tt.attention.half_probe |  | – | 1 | 7.8 | 0.00216 |
| 153 | 12-18 18:13:55 | 655c4939468 | tt.attention.probe |  | – | 0 | 20.3 | 0.00563 |
| 154 | 12-18 18:14:16 | 655c4939468 | tt.attention.check_prefill | dynamic | – | 0 | 38.0 | 0.01056 |
| 155 | 12-18 18:14:54 | 90c335cb69f | tests.real_history |  | 17 | 0 | 77.8 | 0.02162 |
| 156 | 12-18 18:16:12 | 6c2e306f67d | tests.fidelity |  | 16 | 0 | 57.8 | 0.01606 |
| 157 | 12-18 18:17:10 | 9e1cfefca6b | tt.moe.prefill.scaled_probe | visits 0 5 rows 512 1024 2048 | – | 0 | 24.0 | 0.00668 |
| 158 | 12-18 18:17:35 | 29c63647d06 | tt.wide.sweep |  | 19 | 0 | 93.8 | 0.02607 |
| 159 | 12-18 18:19:09 | ae4f341485e | tt.sampler.screen | rows 1 2 4 8 16 | – | 0 | 17.5 | 0.00486 |
| 160 | 12-18 18:19:27 | f101f252744 | tt.moe.prefill.scaled_probe | visits 0 5 rows 32 64 128 256 512 1024 2048 | – | 0 | 64.1 | 0.01780 |
| 161 | 12-18 18:20:31 | dd8fba1e7b8 | tt.decoder.probe | compare batches 1 2 4 8 16 visits 0 5 18 23 41 | 20 | 0 | 34.3 | 0.00953 |
| 162 | 12-18 18:21:06 | 655c4939468 | tt.attention.probe |  | – | 0 | 95.8 | 0.02662 |
| 163 | 12-18 18:22:42 | 655c4939468 | tt.attention.check_prefill | dynamic | – | 0 | 11.5 | 0.00320 |
| 164 | 12-18 18:22:54 | 7a86141f3e4 | tests.fidelity |  | 21 | 0 | 113.4 | 0.03150 |
| 165 | 12-18 18:24:48 | 68397bf4ca6 | tt.moe.prefill.scaled_probe | visits 0 5 rows 32 64 128 256 512 1024 | – | 0 | 37.3 | 0.01036 |
| 166 | 12-18 18:25:25 | 18bf2a02791 | tt.moe.prefill.scaled_probe | visits 0 5 rows 128 512 1024 | – | 1 | 15.3 | 0.00424 |
| 167 | 12-18 18:25:41 | e5b796d5f44 | tt.moe.prefill.scaled_probe | visits 0 5 rows 128 512 1024 | – | 1 | 15.3 | 0.00424 |
| 168 | 12-18 18:25:57 | b808f171748 | tests.fidelity |  | 22 | 0 | 67.3 | 0.01870 |
| 169 | 12-18 18:27:04 | c0f0d2332cb | tt.wide.sweep |  | 23 | 0 | 86.1 | 0.02391 |
| 170 | 12-18 18:28:31 | cee66e543a7 | tt.wide.sweep |  | 24 | 0 | 88.1 | 0.02447 |
| 171 | 12-18 18:29:59 | 5977558c095 | tt.attention.check_prefill | profile dynamic | – | 0 | 35.8 | 0.00994 |
| 172 | 12-18 18:30:35 | 6eb81381f06 | tt.moe.prefill.scaled_probe | visits 0 5 rows 32 64 128 256 512 1024 2048 | – | 0 | 93.7 | 0.02603 |
| 173 | 12-18 18:32:10 | 78a9c8d9c17 | tt.wide.sweep |  | 25 | 0 | 106.4 | 0.02957 |
| 174 | 12-18 18:33:57 | 78a9c8d9c17 | tt.decoder.probe | compare batches 1 16 visits 0 5 18 23 41 | 26 | 0 | 33.8 | 0.00939 |
| 175 | 12-18 18:34:31 | 827b8f57a9b | tt.attention.check_prefill | profile dynamic | – | 0 | 61.9 | 0.01719 |
| 176 | 12-18 18:35:33 | 313ec892ff8 | tests.fidelity |  | 27 | 0 | 99.9 | 0.02776 |
| 177 | 12-18 18:37:14 | f1f159c9948 | tests.continuation |  | 28 | 0 | 131.8 | 0.03660 |
| 178 | 12-18 18:39:26 | a373a2f6a0f | tt.decoder.probe | compare batches 1 2 4 8 16 visits 0 5 18 23 41 | 29 | 0 | 47.4 | 0.01316 |
| 179 | 12-18 18:40:14 | 6b2e9b058ab | tests.real_history |  | 30 | 0 | 106.5 | 0.02959 |
| 180 | 12-18 18:42:01 | e316d0c9203 | tt.moe.precision_probe | compare | – | 0 | 58.4 | 0.01621 |
| 181 | 12-18 18:43:00 | 1acfe261a4d | tt.attention.check_prefill | profile dynamic | – | 0 | 54.9 | 0.01524 |
| 182 | 12-18 18:43:55 | 4def4a1d25f | tests.accuracy | hybrid context 1048576 pool 1181696 resume controls profile | – | 0 | 157.4 | 0.04373 |
| 183 | 12-18 18:46:33 | 2bcbb066f66 | tt.decoder.bench | scheduled contexts 32768 4096 128 batches 1 16 compare compare | 31 | 0 | 71.3 | 0.01981 |
| 184 | 12-18 18:47:45 | 4def4a1d25f | serving.verify | context 1048576 pool 1048576 speed cold-lengths controls evaluation | – | 1 | 41.3 | 0.01147 |
| 185 | 12-18 18:49:42 | 4b7a2a12817 | serving.verify | context 1048576 pool 1048576 speed cold-lengths controls evaluation | – | 0 | 2395.6 | 0.66544 |
| 186 | 12-18 19:29:38 | 32a3c87bc37 | tests.fidelity |  | 32 | 0 | 48.5 | 0.01349 |
| 187 | 12-18 19:30:27 | 88fd6d97c11 | tt.moe.precision_probe | compare | – | 1 | 19.3 | 0.00535 |
| 188 | 12-18 19:30:47 | 10fe7a902e7 | tt.attention.check_prefill | profile dynamic | – | 0 | 45.8 | 0.01272 |
| 189 | 12-18 19:31:33 | 32a3c87bc37 | tests.continuation |  | 33 | 0 | 103.4 | 0.02871 |
| 190 | 12-18 19:33:17 | aa4ffc3bc4c | tt.distributed.probe | visits 18 0 5 23 47 rows 512 128 1024 2048 | – | 0 | 42.8 | 0.01189 |
| 191 | 12-18 19:34:00 | 4becb24b9b2 | tt.moe.precision_probe | compare | – | 0 | 48.8 | 0.01356 |
| 192 | 12-18 19:34:49 | 711fbfcd81b | tt.attention.check_prefill | dynamic | – | 1 | 9.8 | 0.00271 |
| 193 | 12-18 19:34:59 | 32a3c87bc37 | tt.wide.probe | rows 128 2048 visits 0 5 18 23 profile compare compare compare | 34 | 0 | 55.1 | 0.01529 |
| 194 | 12-18 19:35:55 | 46834662622 | tt.decoder.probe | compare batches 1 2 4 8 16 visits 0 5 18 23 41 | 35 | 0 | 34.3 | 0.00952 |
| 195 | 12-18 19:36:29 | 0f5e99558cc | tt.decoder.probe | compare batches 1 2 4 8 16 visits 0 5 18 23 41 | 36 | 0 | 33.8 | 0.00938 |
| 196 | 12-18 19:37:03 | 0e88ac4ee6e | tests.fidelity |  | 37 | 0 | 58.1 | 0.01613 |
| 197 | 12-18 19:38:02 | 64a9d833f36 | tt.moe.precision_probe | compare | – | 0 | 49.8 | 0.01383 |
| 198 | 12-18 19:38:52 | 711fbfcd81b | tt.attention.probe |  | – | 0 | 28.3 | 0.00785 |
| 199 | 12-18 19:39:21 | ba360544e92 | tests.continuation |  | 38 | 0 | 110.9 | 0.03080 |
| 200 | 12-18 19:41:12 | ac317cf13d6 | tt.decoder.probe | compare batches 1 2 4 8 16 visits 0 5 18 23 41 47 | 39 | 0 | 45.8 | 0.01273 |
| 201 | 12-18 19:41:58 | 4becb24b9b2 | tt.fabric_probe | compare stress rows 1 16 32 | – | 0 | 18.8 | 0.00521 |
| 202 | 12-18 19:42:17 | 701bd7cad49 | tt.moe.prefill.scaled_probe | visits 0 5 rows 17 128 579 1024 2048 | – | 0 | 29.8 | 0.00827 |
| 203 | 12-18 19:42:47 | 6a4f0cc23a3 | tt.distributed.probe | visits 18 0 5 23 47 rows 512 128 1024 2048 | 40 | 0 | 44.0 | 0.01223 |
| 204 | 12-18 19:43:32 | 701bd7cad49 | tt.attention.check_prefill | dynamic | – | 0 | 45.3 | 0.01258 |
| 205 | 12-18 19:44:18 | 6a4f0cc23a3 | tests.real_history |  | 41 | 1 | 68.6 | 0.01905 |
| 206 | 12-18 19:45:26 | 6ab2e8aa291 | tt.decoder.probe | compare batches 1 16 visits 18 23 41 0 47 | 42 | 1 | 18.8 | 0.00521 |
| 207 | 12-18 19:45:46 | 6ab2e8aa291 | tt.decoder.bench | scheduled contexts 32768 4096 384 256 128 batches 1 16 compare compare | 43 | 0 | 85.1 | 0.02364 |
| 208 | 12-18 19:47:11 | c2b3edeb509 | tests.fidelity |  | 44 | 1 | 30.0 | 0.00834 |
| 209 | 12-18 19:49:25 | 0a0129c2f2b | tests.products |  | – | 0 | 15.8 | 0.00438 |
| 210 | 12-18 19:49:41 | 2643dc0ba64 | tests.real_history |  | 41 | 0 | 87.6 | 0.02434 |
| 211 | 12-18 19:51:09 | 6801132df88 | tests.fidelity |  | 44 | 0 | 56.3 | 0.01564 |
| 212 | 12-18 19:52:05 | 6801132df88 | tests.continuation |  | 45 | 0 | 109.4 | 0.03039 |
| 213 | 12-18 19:53:55 | 6801132df88 | tests.real_history |  | 46 | 0 | 100.7 | 0.02796 |
| 214 | 12-18 19:55:36 | 32a3c87bc37 | tests.http_replay |  | – | 1 | 151.7 | 0.04215 |
| 215 | 12-18 19:58:28 | 32a3c87bc37 | tests.http_replay |  | – | 1 | 736.1 | 0.20448 |
| 216 | 12-18 20:10:45 | e384a88e3e5 | tt.decoder.probe | compare compare compare compare compare compare batches 1 16 visits 18 23 41 0 47 | 47 | 0 | 89.9 | 0.02497 |
| 217 | 12-18 20:12:15 | 1d8ca2bc80e | tt.attention.check_prefill | profile dynamic | – | 1 | 20.3 | 0.00563 |
| 218 | 12-18 20:12:36 | 865325bf318 | tt.moe.prefill.scaled_probe | visits 0 5 rows 128 1024 2048 | – | 0 | 55.4 | 0.01538 |
| 219 | 12-18 20:13:32 | 13d244f37ab | tests.formats |  | – | 0 | 85.2 | 0.02366 |
| 220 | 12-18 20:14:58 | e384a88e3e5 | tt.decoder.probe | compare batches 1 2 4 8 16 visits 18 23 41 0 5 47 | 48 | 0 | 52.6 | 0.01461 |
| 221 | 12-18 20:15:51 | cee31193e94 | tests.substitution | context 33792 scheduled | 46 | 0 | 162.3 | 0.04508 |
| 222 | 12-18 20:18:33 | 1d8ca2bc80e | tt.attention.probe |  | – | 1 | 28.8 | 0.00800 |
| 223 | 12-18 20:19:03 | 8a98e57bd17 | tt.moe.prefill.scaled_probe | visits 0 5 rows 17 128 579 1024 2048 | – | 0 | 51.1 | 0.01419 |
| 224 | 12-18 20:19:54 | 76ebb30abae | tt.decoder.bench | scheduled contexts 32768 4096 128 batches 1 16 compare | 49 | 0 | 78.1 | 0.02171 |
| 225 | 12-18 20:21:13 | 0531c68f956 | tt.distributed.probe |  | 50 | 0 | 51.6 | 0.01433 |
| 226 | 12-18 20:22:05 | 1ca14b01af7 | tests.fidelity | route-planes 8 | 51 | 0 | 59.1 | 0.01642 |
| 227 | 12-18 20:23:05 | 17e95aa29d1 | tt.decoder.probe | compare compare batches 1 visits 18 23 41 29 30 | 52 | 0 | 43.1 | 0.01197 |
| 228 | 12-18 20:23:48 | b98140b7419 | tt.attention.stages |  | – | 0 | 39.6 | 0.01099 |
| 229 | 12-18 20:24:28 | d2d89cb3239 | tt.moe.prefill.scaled_probe | visits 0 5 rows 128 1024 2048 | – | 0 | 42.8 | 0.01190 |
| 230 | 12-18 20:25:11 | 76ebb30abae | tests.real_history |  | 49 | 0 | 107.2 | 0.02977 |
| 231 | 12-18 20:26:59 | 1ca14b01af7 | tt.wide.sweep | route-planes 8 context 33792 scheduled | 46 | 0 | 111.5 | 0.03097 |
| 232 | 12-18 20:28:51 | 42d30a1583f | tt.wide_reduce.conv_probe | groups 0 8 16 4 | – | 0 | 44.3 | 0.01231 |
| 233 | 12-18 20:29:36 | cee31193e94 | tt.wide.validate | rows 128 2048 | 53 | 0 | 125.9 | 0.03498 |
| 234 | 12-18 20:31:42 | 17e95aa29d1 | tests.real_history |  | 54 | 0 | 107.2 | 0.02978 |
| 235 | 12-18 20:33:30 | b98140b7419 | tt.attention.probe |  | – | 1 | 45.6 | 0.01266 |
| 236 | 12-18 20:34:16 | b1cc009daea | tests.real_history | length 4096 last-row | 54 | 0 | 84.9 | 0.02358 |
| 237 | 12-18 20:35:41 | d2d89cb3239 | tt.moe.prefill.scaled_probe | visits 0 5 rows 128 256 512 1024 2048 | – | 0 | 68.1 | 0.01893 |
| 238 | 12-18 20:36:50 | 788b61c1b85 | tt.decoder.probe | compare compare compare batches 16 visits 18 23 41 0 5 47 | 55 | 0 | 60.4 | 0.01677 |
| 239 | 12-18 20:37:51 | 0531c68f956 | tt.distributed.probe |  | 56 | 0 | 48.6 | 0.01350 |
| 240 | 12-18 20:38:40 | 0531c68f956 | tt.distributed.probe |  | 57 | 0 | 50.1 | 0.01391 |
| 241 | 12-18 20:39:30 | 0531c68f956 | tt.distributed.probe |  | 58 | 0 | 55.6 | 0.01545 |
| 242 | 12-18 20:40:26 | b6aaf234010 | tests.fidelity | qkv-planes 8 | 51 | 0 | 75.9 | 0.02109 |
| 243 | 12-18 20:41:43 | 65fc4748e51 | tt.wide_reduce.probe | coalesce groups 4 8 16 rows 32 128 512 608 1024 2048 stress | – | 0 | 31.1 | 0.00863 |
| 244 | 12-18 20:42:14 | 306095c5d15 | tt.decoder.probe | compare compare compare batches 16 visits 18 23 41 0 5 47 | 59 | 0 | 58.1 | 0.01615 |
| 245 | 12-18 20:43:13 | b98136ade14 | tt.attention.check_prefill | profile dynamic | – | 0 | 96.1 | 0.02671 |
| 246 | 12-18 20:44:49 | b1cc009daea | tests.real_history | length 32768 last-row | 54 | 0 | 113.7 | 0.03159 |
| 247 | 12-18 20:46:44 | 353e91d77b3 | tt.wide_reduce.projection_probe | group 4 | – | 1 | 11.0 | 0.00306 |
| 248 | 12-18 20:46:55 | 04fbf8f5b00 | tests.fidelity |  | 60 | 0 | 63.4 | 0.01761 |
| 249 | 12-18 20:47:59 | 8a98e57bd17 | tests.http_replay |  | – | 0 | 2882.1 | 0.80059 |
| 250 | 12-18 21:36:02 | b6aaf234010 | tt.wide.sweep | qkv-planes 8 context 33792 scheduled | 46 | 0 | 129.3 | 0.03591 |
| 251 | 12-18 21:38:12 | 65fc4748e51 | tt.wide_reduce.conv_probe | coalesce groups 4 8 16 | – | 0 | 33.8 | 0.00939 |
| 252 | 12-18 21:38:46 | d79d0c75031 | tt.decoder.bench | scheduled contexts 32768 4096 128 compare | 61 | 1 | 81.9 | 0.02275 |
| 253 | 12-18 21:40:08 | d79d0c75031 | tt.distributed.probe |  | 62 | 0 | 55.6 | 0.01544 |
| 254 | 12-18 21:41:04 | 17e95aa29d1 | tests.fidelity |  | 51 | 0 | 70.1 | 0.01948 |
| 255 | 12-18 21:42:15 | c85d5ca9d4f | tt.fabric_probe | stress | – | 1 | 9.5 | 0.00264 |
| 256 | 12-18 21:42:25 | 04fbf8f5b00 | tt.wide.sweep | context 33792 scheduled | 63 | 0 | 119.5 | 0.03319 |
| 257 | 12-18 21:44:25 | aab428c3280 | tt.wide_reduce.projection_probe | group 4 coalesce | – | 1 | 13.3 | 0.00369 |
| 258 | 12-18 21:44:39 | 858892ece65 | tt.distributed.probe | profile visits 18 23 5 47 rows 128 512 2048 | 58 | 0 | 50.1 | 0.01392 |
| 259 | 12-18 21:45:29 | f27dc2edda2 | tt.wide.probe | rows 128 512 2048 visits 0 5 18 23 47 compare | 64 | 0 | 41.3 | 0.01148 |
| 260 | 12-18 21:46:11 | ed3931ed4ec | tt.wide.validate | dynamic rows 128 2048 | 65 | 0 | 130.5 | 0.03625 |
| 261 | 12-18 21:48:22 | 58a49a49c88 | tt.distributed.probe | visits 18 23 0 5 47 rows 128 512 2048 | 66 | 0 | 51.1 | 0.01419 |
| 262 | 12-18 21:49:14 | 58a49a49c88 | tt.distributed.probe | visits 18 23 0 5 47 rows 128 512 2048 | 67 | 0 | 55.6 | 0.01545 |
| 263 | 12-18 21:50:10 | 2c8aaec2bcf | tt.decoder.bench | scheduled contexts 32768 128 compare | 68 | 0 | 82.9 | 0.02303 |
| 264 | 12-18 21:51:33 | 6e137bead04 | tests.visit_intervention | context 33792 scheduled | 46 | 0 | 225.2 | 0.06255 |
| 265 | 12-18 21:55:19 | aff50acd3c5 | tests.real_history | chunk-trace length 4096 last-row | 69 | 1 | 69.7 | 0.01935 |
| 266 | 12-18 21:58:13 | 28fe2e04665 | tt.distributed.probe | visits 18 23 0 5 47 rows 128 512 2048 | 70 | 0 | 43.3 | 0.01203 |
| 267 | 12-18 21:58:57 | 76c122ccd66 | tests.accuracy | hybrid context 1048576 pool 1181696 resume | – | 0 | 509.4 | 0.14149 |
| 268 | 12-18 22:07:26 | 291e6041a6e | tt.wide.probe | rows 128 512 2048 visits 0 5 18 23 47 compare compare compare | 71 | 0 | 56.3 | 0.01565 |
| 269 | 12-18 22:08:23 | db6db974623 | tests.history_extent | context 33792 scheduled | 46 | 0 | 346.9 | 0.09636 |
| 270 | 12-18 22:14:11 | 601ca0035c2 | tests.packed_prompt |  | 72 | 1 | 74.6 | 0.02073 |
| 271 | 12-18 22:15:26 | 21783316837 | tt.moe.precision_probe | compare | – | 0 | 54.8 | 0.01523 |
| 272 | 12-18 22:16:21 | 817b92a24a4 | tt.decoder.probe | compare compare compare compare compare compare compare batches 16 visits 18 23 41 0 5 47 | 73 | 1 | 26.8 | 0.00744 |
| 273 | 12-18 22:16:48 | cf0381d4da4 | tt.attention.rounding |  | – | 0 | 9.8 | 0.00271 |
| 274 | 12-18 22:16:58 | 4abcee60f26 | tt.wide_reduce.conv_probe | coalesce groups 4 8 | – | 0 | 36.6 | 0.01016 |
| 275 | 12-18 22:17:35 | d79d0c75031 | tt.decoder.probe | batches 16 visits 0 5 18 23 47 compare | 74 | 1 | 21.0 | 0.00584 |
| 276 | 12-18 22:17:57 | 73faaf61a39 | tt.fabric_probe | stress | – | -9 | 140.9 | 0.03913 |
| 277 | 12-18 22:22:02 | a693c35a228 | tt.wide_reduce.projection_probe | group 4 coalesce | – | 0 | 18.3 | 0.00508 |
| 278 | 12-18 22:22:20 | 7c272f2dfbd | tt.distributed.probe | profile visits 18 23 5 47 rows 128 512 2048 | 75 | 0 | 46.3 | 0.01286 |
| 279 | 12-18 22:23:07 | f5c32f61989 | tests.real_history | chunk-trace length 4096 last-row | 69 | 0 | 103.0 | 0.02860 |
| 280 | 12-18 22:24:51 | caad3ffe173 | tt.decoder.bench | scheduled contexts 32768 128 compare | 76 | 0 | 83.7 | 0.02324 |
| 281 | 12-18 22:26:15 | 48988a146d1 | tt.fabric_probe | rows 1 16 2 4 8 32 stress | – | 0 | 49.3 | 0.01371 |
| 282 | 12-18 22:27:05 | ff35663b585 | tests.agent_drift |  | – | 0 | 223.2 | 0.06200 |
| 283 | 12-18 22:30:49 | 5c0e6236d8c | tt.distributed.probe | visits 18 23 0 5 47 rows 128 512 1024 2048 | 77 | 0 | 54.6 | 0.01517 |
| 284 | 12-18 22:31:44 | 0e9229e39b7 | tt.moe.prefill.scaled_probe | visits 0 5 rows 17 128 256 | – | 0 | 56.9 | 0.01580 |
| 285 | 12-18 22:32:41 | 58136e992e1 | tests.packed_prompt |  | 72 | 1 | 132.5 | 0.03679 |
| 286 | 12-18 22:34:54 | cf0381d4da4 | tt.attention.rounding |  | – | 1 | 10.0 | 0.00278 |
| 287 | 12-18 22:35:05 | 18ecf1a5448 | tt.wide.probe | profile compare compare compare compare compare compare compare compare rows 2048 128 visits 18 23 0 5 | 78 | 0 | 134.2 | 0.03729 |
| 288 | 12-18 22:37:19 | 1cedec01849 | tt.decoder.bench | scheduled batches 16 8 4 2 contexts 32768 128 compare | 79 | 0 | 115.5 | 0.03208 |
| 289 | 12-18 22:39:16 | 813473a7206 | tt.fabric_probe | rows 1 16 2 4 8 32 stress | – | 0 | 81.4 | 0.02262 |
| 290 | 12-18 22:40:38 | a693c35a228 | tt.wide_reduce.projection_probe | group 4 coalesce | – | 0 | 24.3 | 0.00675 |
| 291 | 12-18 22:41:02 | 6849cf90c25 | tests.agent_drift | qkv-planes 8 route-planes 8 | 80 | 0 | 309.0 | 0.08582 |
| 292 | 12-18 22:46:12 | a92f48f87c6 | tests.real_history | chunk-trace length 32768 last-row | 81 | 0 | 141.8 | 0.03939 |
| 293 | 12-18 22:48:34 | a92f48f87c6 | tt.moe.prefill.scaled_probe | route-planes 8 visits 0 5 rows 1 17 128 512 1024 2048 | – | 1 | 19.8 | 0.00549 |
| 294 | 12-18 22:50:37 | 7c6557bab65 | tests.local_planes |  | – | 1 | 11.0 | 0.00306 |
| 295 | 12-18 22:50:49 | 7c6557bab65 | tests.agent_drift | qkv-planes 8 route-planes 8 | 82 | 0 | 174.1 | 0.04836 |
| 296 | 12-18 22:53:43 | a4228656915 | tt.attention.precision |  | – | 1 | 27.5 | 0.00765 |
| 297 | 12-18 22:54:11 | e41aad9ecf3 | tests.packed_prompt |  | 83 | 0 | 109.4 | 0.03038 |
| 298 | 12-18 22:56:01 | 7a51c055251 | tt.controller.plane_probe | qkv-planes 8 rows 128 visits 18 23 0 47 | 84 | 0 | 40.3 | 0.01120 |
| 299 | 12-18 22:56:42 | a693c35a228 | tt.wide_reduce.projection_probe | group 4 coalesce | – | 0 | 15.8 | 0.00438 |
| 300 | 12-18 22:56:58 | e4d7090b4e7 | tt.decoder.bench | scheduled contexts 32768 128 compare compare | 85 | 0 | 77.3 | 0.02148 |
| 301 | 12-18 22:58:16 | 941d323f8f0 | tests.path_precision | qkv-planes 8 route-planes 8 | 82 | 1 | 69.6 | 0.01933 |
| 302 | 12-18 23:01:09 | f7b2cd68287 | tt.moe.prefill.scaled_probe | route-planes 8 visits 0 5 rows 1 17 128 512 1024 2048 | – | 0 | 69.6 | 0.01932 |
| 303 | 12-18 23:02:19 | 62e24eef764 | tests.local_planes |  | – | 0 | 13.5 | 0.00375 |
| 304 | 12-18 23:02:33 | ce7f0611bd7 | tt.attention.half_probe |  | – | 0 | 9.8 | 0.00271 |

## Explicit kernel options

In argument order, including comparison variants.

1. `INK_STRIPE INK_MULTICAST`
2. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS`
3. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE`
4. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_MOE_LOW_X INK_MOE_LOW_A INK_STRIPE_VECTOR INK_STRIPE_RATIONAL`
5. `INK_STRIPE_VECTOR INK_STRIPE_RATIONAL`
6. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_MOE_LOW_X INK_MOE_LOW_A INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_POLY_EXP`
7. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY`
8. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INK_TP_CONV INK_LOCAL_SYNC`
9. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_MOE_LOW_X INK_MOE_LOW_A INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INK_LOW_QKV`
10. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV`
11. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_MOE_LOW_X INK_MOE_LOW_A INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_POLY_EXP INK_LOW_QKV INKLING_LOW_WO`
12. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INK_FAST_RELEASE`
13. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INK_TILED_PAIR`
14. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC`
15. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INK_STRIPE_REUSE`
16. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_TILED_PAIR`
17. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_TILED_PAIR INKLING_LOW_WO INK_WIDE_FAST INK_STRIPE_REUSE`
18. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INK_TILED_PAIR INK_STRIPE_REUSE INK_FACECAST INK_FAST_RELEASE`
19. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INK_WIDE_FAST INK_STRIPE_REUSE`
20. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INK_TILED_PAIR INK_STRIPE_REUSE INK_KEEP_STRIPES INK_SHARED_COEFF`
21. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_TILED_PAIR INKLING_FP16_KV`
22. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_TILED_PAIR INKLING_FP16_KV INK_PRECISE_HISTORY`
23. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INK_WIDE_PARALLEL INK_STRIPE_REUSE INKLING_FP16_KV INK_KEEP_STRIPES INK_SHARED_COEFF`
24. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_WIDE_PARALLEL INK_STRIPE_REUSE INKLING_FP16_KV INK_KEEP_STRIPES INK_SHARED_COEFF`
25. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INK_WIDE_PARALLEL INK_STRIPE_REUSE INKLING_FP16_KV INK_KEEP_STRIPES INK_SHARED_COEFF INK_PRECISE_HISTORY`
26. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_LOW_QKV INKLING_LOW_GATE INKLING_LOW_WO INKLING_FP16_KV INK_PULL_STRIPES INK_FAST_RELEASE`
27. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_TILED_PAIR INKLING_FP16_KV INK_PRECISE_HISTORY INK_STRIPE_REUSE INK_KEEP_STRIPES INK_SHARED_COEFF`
28. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INK_WIDE_PARALLEL INK_STRIPE_REUSE INKLING_FP16_KV INK_KEEP_STRIPES INK_SHARED_COEFF INK_PRECISE_HISTORY INK_CORRECT_CTRL`
29. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_LOW_QKV INKLING_LOW_GATE INKLING_LOW_WO INKLING_FP16_KV INK_TILED_PAIR INK_STRIPE_REUSE INK_SHARED_COEFF INK_MOE_LOW_X INK_MOE_LOW_A INK_PRECISE_HISTORY INK_CORRECT_CTRL INK_RNE_PACK`
30. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES`
31. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_NEW_PARTIAL INK_EARLY_PAD INK_NEW_PARTIAL INK_EARLY_PAD INK_HEAD_WORKERS`
32. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU`
33. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP`
34. `INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INK_STRIPE_REUSE INK_TILED_PAIR INK_LOW_QKV INK_MOE_LOW_X INK_SHARED_COEFF INK_CORRECT_CTRL INK_RNE_PACK INK_WIDE_PIPE INK_DUAL_COEFF INK_DUAL_COEFF INK_CTRL_SFPU INK_DUAL_COEFF INK_CTRL_SFPU INK_CTRL_STREAM`
35. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_LOW_QKV INKLING_LOW_GATE INKLING_LOW_WO INKLING_FP16_KV INK_TILED_PAIR INK_STRIPE_REUSE INK_SHARED_COEFF INK_MOE_LOW_X INK_MOE_LOW_A INK_PRECISE_HISTORY INK_CORRECT_CTRL INK_RNE_PACK INK_CTRL_SFPU`
36. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_LOW_QKV INKLING_LOW_GATE INKLING_LOW_WO INKLING_FP16_KV INK_TILED_PAIR INK_STRIPE_REUSE INK_SHARED_COEFF INK_MOE_LOW_X INK_MOE_LOW_A INK_PRECISE_HISTORY INK_CORRECT_CTRL INK_RNE_PACK INK_DUAL_COEFF`
37. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_DENSE_PAGES INK_RNE_PACK INK_PAIR_TWO INK_LOW_REL INK_MOE_SITU`
38. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_PAIR_TWO INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_DISTRIBUTE_ROWS INK_DUAL_COEFF INK_CTRL_SFPU INK_CTRL_STREAM`
39. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_LOW_QKV INKLING_LOW_GATE INKLING_LOW_WO INKLING_FP16_KV INK_TILED_PAIR INK_STRIPE_REUSE INK_SHARED_COEFF INK_MOE_LOW_X INK_MOE_LOW_A INK_PRECISE_HISTORY INK_CORRECT_CTRL INK_RNE_PACK INK_KEEP_STRIPES INK_DUAL_COEFF INK_CTRL_SFPU INK_CTRL_STREAM INK_LOW_REL INK_MOE_SITU INK_STRIPE_ROWS`
40. `INK_DUAL_COEFF INK_CTRL_SFPU INK_CTRL_STREAM INK_ROW_CAST`
41. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK`
42. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_LOW_QKV INKLING_LOW_GATE INKLING_LOW_WO INKLING_FP16_KV INK_TILED_PAIR INK_STRIPE_REUSE INK_SHARED_COEFF INK_MOE_LOW_X INK_MOE_LOW_A INK_PRECISE_HISTORY INK_CORRECT_CTRL INK_RNE_PACK INK_KEEP_STRIPES INK_DUAL_COEFF INK_LOW_REL INK_MOE_SITU INK_MOE_NORM INK_PULL_STRIPES INK_FAST_RELEASE INK_STRIPE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL`
43. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE`
44. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_DENSE_PAGES INK_RNE_PACK INK_PAIR_TWO INK_FLOAT_RING INK_LOW_REL INK_MOE_SITU`
45. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_PAIR_TWO INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_DISTRIBUTE_ROWS INK_DUAL_COEFF INK_CTRL_SFPU INK_CTRL_STREAM INK_FLOAT_RING`
46. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT`
47. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_LOW_QKV INKLING_LOW_GATE INKLING_LOW_WO INKLING_FP16_KV INK_TILED_PAIR INK_STRIPE_REUSE INK_SHARED_COEFF INK_MOE_LOW_X INK_MOE_LOW_A INK_PRECISE_HISTORY INK_CORRECT_CTRL INK_RNE_PACK INK_KEEP_STRIPES INK_DUAL_COEFF INK_LOW_REL INK_MOE_SITU INK_MOE_NORM INK_PULL_STRIPES INK_FAST_RELEASE INK_CTRL_SFPU INK_CTRL_STREAM INK_CTRL_SHORT INK_CTRL_SFPU INK_CTRL_STREAM INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_CTRL_SFPU INK_CTRL_STREAM INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_ROWS INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_CTRL_SFPU INK_CTRL_STREAM INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_ROWS INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_SFPU INK_CTRL_STREAM INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_ROWS INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_STRIPE_LINEAR INK_CTRL_SFPU INK_CTRL_STREAM INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_ROWS INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_STRIPE_LINEAR INK_CTRL_TINY`
48. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_LOW_QKV INKLING_LOW_GATE INKLING_LOW_WO INKLING_FP16_KV INK_TILED_PAIR INK_STRIPE_REUSE INK_SHARED_COEFF INK_MOE_LOW_X INK_MOE_LOW_A INK_PRECISE_HISTORY INK_CORRECT_CTRL INK_RNE_PACK INK_KEEP_STRIPES INK_DUAL_COEFF INK_LOW_REL INK_MOE_SITU INK_MOE_NORM INK_CTRL_SFPU INK_CTRL_STREAM INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_ROWS INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_CTRL_TINY`
49. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_STRIPE_LINEAR INK_CTRL_TINY`
50. `INK_CTRL_SFPU INK_CTRL_STREAM INK_ROW_PULL INK_ROW_STREAM`
51. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_MOE_NORM`
52. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_LOW_QKV INKLING_LOW_GATE INKLING_LOW_WO INKLING_FP16_KV INK_TILED_PAIR INK_STRIPE_REUSE INK_SHARED_COEFF INK_MOE_LOW_X INK_MOE_LOW_A INK_PRECISE_HISTORY INK_CORRECT_CTRL INK_RNE_PACK INK_KEEP_STRIPES INK_DUAL_COEFF INK_LOW_REL INK_MOE_SITU INK_MOE_NORM INK_PULL_STRIPES INK_FAST_RELEASE INK_CTRL_SFPU INK_CTRL_STREAM INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_ROWS INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_STRIPE_LINEAR INK_CTRL_TINY INK_CTRL_BALANCE INK_CTRL_PRIORITY`
53. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT`
54. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_STRIPE_LINEAR INK_CTRL_TINY INK_CTRL_PRIORITY`
55. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_LOW_QKV INKLING_LOW_GATE INKLING_LOW_WO INKLING_FP16_KV INK_TILED_PAIR INK_STRIPE_REUSE INK_SHARED_COEFF INK_MOE_LOW_X INK_MOE_LOW_A INK_PRECISE_HISTORY INK_CORRECT_CTRL INK_RNE_PACK INK_KEEP_STRIPES INK_DUAL_COEFF INK_LOW_REL INK_MOE_SITU INK_MOE_NORM INK_CTRL_SFPU INK_CTRL_STREAM INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_ROWS INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_STRIPE_ROTATE INK_STRIPE_ROTATE INK_STRIPE_REVERSE INK_STRIPE_ROTATE INK_STRIPE_SPLIT_READS`
56. `INK_CTRL_SFPU INK_CTRL_STREAM`
57. `INK_CTRL_SFPU INK_CTRL_STREAM INK_ROW_PULL`
58. `INK_CTRL_SFPU INK_CTRL_STREAM INK_ROW_STREAM`
59. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_LOW_QKV INKLING_LOW_GATE INKLING_LOW_WO INKLING_FP16_KV INK_TILED_PAIR INK_STRIPE_REUSE INK_SHARED_COEFF INK_MOE_LOW_X INK_MOE_LOW_A INK_PRECISE_HISTORY INK_CORRECT_CTRL INK_RNE_PACK INK_KEEP_STRIPES INK_DUAL_COEFF INK_LOW_REL INK_MOE_SITU INK_MOE_NORM INK_CTRL_SFPU INK_CTRL_STREAM INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_ROWS INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_STRIPE_COLUMNS INK_STRIPE_COLUMNS INK_STRIPE_COLUMN_CAST INK_STRIPE_COLUMNS INK_STRIPE_COLUMN_CAST INK_STRIPE_COLUMN_FAN`
60. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_MOE_NORM INK_PAIR_ALL INK_FLOAT_RING`
61. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_STRIPE_LINEAR INK_CTRL_TINY INK_CTRL_PRIORITY INK_DECODE_BLOCK_K`
62. `INK_CTRL_SFPU INK_CTRL_STREAM INK_ROW_STREAM INK_ROW_ACK INK_ROW_BLOCK`
63. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_PAIR_ALL INK_FLOAT_RING`
64. `INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INK_STRIPE_REUSE INK_TILED_PAIR INK_LOW_QKV INK_MOE_LOW_X INK_SHARED_COEFF INK_CORRECT_CTRL INK_RNE_PACK INK_WIDE_PIPE INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_BLOCK_K`
65. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_ROW_PLAIN INK_ROW_STREAM INK_WIDE_TEAM INK_WIDE_SFACCUM INK_WIDE_SFMASK INK_RESIDENT_ATTN INK_SHARED_PAGES INK_SUM_EIGHT INK_SUM_ACK`
66. `INK_CTRL_SFPU INK_CTRL_STREAM INK_ROW_STREAM INK_ROW_OWNER`
67. `INK_CTRL_SFPU INK_CTRL_STREAM INK_ROW_STREAM INK_ROW_OWNER INK_ROW_PREFETCH`
68. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_STRIPE_LINEAR INK_CTRL_TINY INK_CTRL_PRIORITY INK_TP_CLOCK INK_TP_FANOUT INK_TP_ACK`
69. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_STRIPE_LINEAR INK_CTRL_TINY INK_CTRL_PRIORITY INK_ROW_PLAIN INK_ROW_STREAM INK_WIDE_TEAM INK_WIDE_SFACCUM INK_WIDE_SFMASK INK_RESIDENT_ATTN INK_SHARED_PAGES INK_SUM_EIGHT INK_SUM_ACK`
70. `INK_CTRL_SFPU INK_CTRL_STREAM INK_ROW_STREAM INK_ROW_ACK INK_ROW_SQUARE INK_ROW_PAIRS`
71. `INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INK_STRIPE_REUSE INK_TILED_PAIR INK_LOW_QKV INK_MOE_LOW_X INK_SHARED_COEFF INK_CORRECT_CTRL INK_RNE_PACK INK_WIDE_PIPE INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SHARE_W INK_WIDE_HIDE_W INK_WIDE_SHARE_W INK_WIDE_HIDE_W`
72. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_PACK_PROMPTS`
73. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_LOW_QKV INKLING_LOW_GATE INKLING_LOW_WO INKLING_FP16_KV INK_TILED_PAIR INK_STRIPE_REUSE INK_SHARED_COEFF INK_MOE_LOW_X INK_MOE_LOW_A INK_PRECISE_HISTORY INK_CORRECT_CTRL INK_RNE_PACK INK_KEEP_STRIPES INK_DUAL_COEFF INK_LOW_REL INK_MOE_SITU INK_MOE_NORM INK_CTRL_SFPU INK_CTRL_STREAM INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_ROWS INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_STRIPE_COLUMNS INK_STRIPE_CLOCK INK_STRIPE_PRODUCT_ROWS INK_STRIPE_FETCH_ROWS INK_STRIPE_PRODUCT_ROWS INK_STRIPE_FETCH_ROWS INK_STRIPE_PRODUCT_ROWS INK_STRIPE_QUERY_CAST INK_STRIPE_FETCH_ROWS INK_STRIPE_PRODUCT_ROWS INK_STRIPE_QUERY_CAST INK_STRIPE_QUERY_ROWS INK_STRIPE_FETCH_ROWS INK_STRIPE_PRODUCT_ROWS INK_STRIPE_QUERY_CAST INK_STRIPE_QUERY_ROWS INK_STRIPE_KV_SEND INK_STRIPE_FETCH_ROWS INK_STRIPE_PRODUCT_ROWS INK_STRIPE_WIDE_RNE INK_STRIPE_FETCH_ROWS INK_STRIPE_PRODUCT_ROWS INK_STRIPE_WIDE_RNE INK_STRIPE_WIDE_SUM`
74. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_PRIORITY INK_DECODE_BLOCK_K`
75. `INK_CTRL_SFPU INK_CTRL_STREAM INK_ROW_STREAM INK_ROW_PULL INK_ROW_SPLIT INK_ROW_BLOCK INK_ROW_ACK`
76. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_STRIPE_LINEAR INK_CTRL_TINY INK_CTRL_PRIORITY INK_TP_CLOCK INK_CTRL_AHEAD INK_ROUTER_AHEAD`
77. `INK_CTRL_SFPU INK_CTRL_STREAM INK_ROW_STREAM INK_ROW_ACK INK_ROW_TEAM INK_ROW_PAIRS`
78. `INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INK_STRIPE_REUSE INK_TILED_PAIR INK_LOW_QKV INK_MOE_LOW_X INK_SHARED_COEFF INK_CORRECT_CTRL INK_RNE_PACK INK_WIDE_PIPE INK_DUAL_COEFF INK_CTRL_SFPU INK_CTRL_STREAM INK_CTRL_FACES INK_CTRL_FACES INK_CTRL_BANDS INK_STRIPE_PRODUCT_ROWS INK_STRIPE_WIDE_RNE INK_STRIPE_PRODUCT_ROWS INK_STRIPE_WIDE_RNE INK_STRIPE_DOT4 INK_STRIPE_PRODUCT_ROWS INK_STRIPE_WIDE_RNE INK_CTRL_FACES INK_CTRL_BANDS INK_CTRL_NORM INK_STRIPE_ACT INK_STRIPE_PRODUCT_ROWS INK_STRIPE_WIDE_RNE INK_CTRL_FACES INK_CTRL_BANDS INK_CTRL_NORM INK_STRIPE_ACT`
79. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_STRIPE_LINEAR INK_CTRL_TINY INK_CTRL_PRIORITY INK_MOE_ROWSEND`
80. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_STRIPE_LINEAR INK_CTRL_TINY INK_CTRL_PRIORITY INK_FLOAT_RING INK_PAIR_ALL`
81. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_STRIPE_LINEAR INK_CTRL_TINY INK_CTRL_PRIORITY INK_ROW_PLAIN INK_ROW_STREAM INK_WIDE_TEAM INK_WIDE_SFACCUM INK_WIDE_SFMASK INK_RESIDENT_ATTN INK_SHARED_PAGES INK_SUM_FOUR INK_SUM_ACK INK_SUM_VECTOR INK_WO_SUM INK_ROW_PULL INK_ROW_SPLIT INK_ROW_ACK INK_ROW_BLOCK INK_ROW_PAIRS INK_MOE_ROWSEND INK_CTRL_AHEAD INK_ROUTER_AHEAD INK_TP_ACK INK_TP_FANOUT INK_TP_LOCAL`
82. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_FLOAT_ATTN INK_MOE_PLANES INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_STRIPE_LINEAR INK_CTRL_TINY INK_CTRL_PRIORITY INK_FLOAT_RING INK_PAIR_ALL`
83. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_STRIPE_LINEAR INK_CTRL_TINY INK_CTRL_PRIORITY INK_ROW_PLAIN INK_ROW_STREAM INK_WIDE_TEAM INK_WIDE_SFACCUM INK_WIDE_SFMASK INK_RESIDENT_ATTN INK_SHARED_PAGES INK_SUM_FOUR INK_SUM_ACK INK_SUM_VECTOR INK_WO_SUM INK_ROW_PULL INK_ROW_SPLIT INK_ROW_ACK INK_ROW_BLOCK INK_ROW_PAIRS INK_MOE_ROWSEND INK_CTRL_AHEAD INK_ROUTER_AHEAD INK_TP_ACK INK_TP_FANOUT INK_TP_LOCAL INK_PACK_PROMPTS`
84. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_LOW_QKV INKLING_LOW_GATE INKLING_LOW_WO INKLING_FP16_KV INK_TILED_PAIR INK_STRIPE_REUSE INK_SHARED_COEFF INK_MOE_LOW_X INK_MOE_LOW_A INK_PRECISE_HISTORY INK_CORRECT_CTRL INK_RNE_PACK INK_KEEP_STRIPES INK_DUAL_COEFF INK_LOW_REL INK_MOE_SITU INK_MOE_NORM INK_CTRL_SFPU INK_CTRL_STREAM INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_ROWS INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_STRIPE_COLUMNS INK_CTRL_TINY INK_CTRL_STAGE INK_CTRL_PRIORITY INK_CTRL_AHEAD`
85. `INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC INKLING_PROLOGUE_GROUPS INK_STRIPE_REUSE INK_TILED_PAIR INKLING_LOW_WO INK_LOW_QKV INKLING_LOW_GATE INK_MOE_LOW_X INK_MOE_LOW_A INKLING_FP16_KV INK_PRECISE_HISTORY INK_KEEP_STRIPES INK_SHARED_COEFF INK_WIDE_OVERLAP INK_FAST_RELEASE INK_PULL_STRIPES INK_CORRECT_CTRL INK_DENSE_PAGES INK_RNE_PACK INK_LOW_REL INK_MOE_SITU INK_WIDE_SFEXP INK_NEW_PARTIAL INK_EARLY_PAD INK_DISTRIBUTE_ROWS INK_CTRL_SFPU INK_CTRL_STREAM INK_WIDE_SFCAST INK_WIDE_SFSHIFT INK_MOE_NORM INK_MOE_ROUTE INK_MOE_PUSH INK_MOE_SINGLE INK_MOE_BLOCK INK_TP_PHASES INK_TP_BURST INK_STRIPE_ROWS INK_HEAD_SHORT INK_COMBINE_FOUR INK_CONTEXT_RNE INK_WIDE_RESIDENT INK_CTRL_SHORT INK_CTRL_PACKET INK_CTRL_PULL INK_STRIPE_MIRROR INK_STRIPE_PIPE INK_STRIPE_TREE INK_CTRL_STAGE INK_STRIPE_SHARE INK_STRIPE_LINEAR INK_CTRL_TINY INK_CTRL_PRIORITY INK_ROW_PLAIN INK_ROW_STREAM INK_WIDE_TEAM INK_WIDE_SFACCUM INK_WIDE_SFMASK INK_RESIDENT_ATTN INK_SHARED_PAGES INK_SUM_FOUR INK_SUM_ACK INK_SUM_VECTOR INK_WO_SUM INK_ROW_PULL INK_ROW_SPLIT INK_ROW_ACK INK_ROW_BLOCK INK_ROW_PAIRS INK_MOE_ROWSEND INK_CTRL_AHEAD INK_ROUTER_AHEAD INK_TP_ACK INK_TP_FANOUT INK_TP_LOCAL INK_TP_CLOCK INK_TP_EARLY INK_TP_FORWARD`
