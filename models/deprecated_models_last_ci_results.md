# Deprecated Models: Last CI Results

These models moved to `tier: deprecated` in [#69284](https://github.com/tenstorrent/tt-metal/pull/69284). No CI pipeline runs them now. This page keeps their last CI results as a baseline for anyone who brings a model back.

Source: the 7 scheduled runs of the Tier 3 e2e and unit pipelines on `main`, 2026-12-08 to 2026-12-14 ([e2e runs](https://github.com/tenstorrent/tt-metal/actions/workflows/models-t3-e2e-tests.yaml?query=event%3Aschedule), [unit runs](https://github.com/tenstorrent/tt-metal/actions/workflows/models-t3-unit-tests.yaml?query=event%3Aschedule)). A pass is a job that ended in `success`. CI hours per week are the median job wall time (setup included) times 7 daily runs.

To bring a model back, set its SKU entries to a numbered tier and move it back in [model_ci_tiers.md](model_ci_tiers.md).

## Summary

29 models, 28 e2e legs and 23 unit legs: about 45.3 runner-hours per week (51.3 hours measured in the 7 days, including one cancelled 6-hour job).

| Model | Owner | E2E SKUs | Unit SKUs | Passes (7 days) | CI hours/week |
|---|---|---|---|---|---|
| VibeVoice-1.5B | Miguel Tairum Cruz | bh_p150b_civ2 | bh_p150b_civ2 | 14/14 | 3.4 |
| Gemma-2-2B | Miguel Tairum Cruz | wh_n150, wh_n300 | wh_n150, wh_n300 | 22/28 | 3.1 |
| Qwen2.5-VL-7B | Miguel Tairum Cruz | wh_llmbox_perf | wh_llmbox_perf | 13/14 | 2.7 |
| Qwen2.5-VL-32B | Miguel Tairum Cruz | wh_llmbox_perf, bh_quietbox_2 | wh_llmbox_perf | 15/21 | 2.6 |
| Mistral-Small-3.1-24B | Miguel Tairum Cruz | bh_quietbox_2 | wh_llmbox | 10/14 | 2.5 |
| Llama 3.2-11B Vision | Colman Glagovich | wh_llmbox_perf | wh_llmbox_perf | 13/14 | 2.4 |
| Qwen3-1.7B | Miguel Tairum Cruz | wh_n150, bh_p150 | — | 12/14 | 2.2 |
| Qwen3-0.6B | Miguel Tairum Cruz | wh_n150, bh_p150 | — | 12/14 | 2.0 |
| QwQ-32B | Miguel Tairum Cruz | wh_llmbox_perf | wh_llmbox_perf | 12/14 | 2.0 |
| Falcon-7B | Miguel Tairum Cruz, Joseph Chu | wh_n150 | wh_n150 | 11/14 | 1.8 |
| ModernBERT-base | Miguel Tairum Cruz | wh_n300 | wh_n300 | 13/14 | 1.7 |
| BERT-Large | Brian Liu | wh_n150 | wh_n150 | 8/14 | 1.7 |
| Falcon-40B | Djordje Ivanovic | wh_llmbox_perf | wh_llmbox_perf | 13/14 | 1.7 |
| Gemma-2-9B | Miguel Tairum Cruz | wh_n300 | wh_n300 | 11/14 | 1.7 |
| Qwen2.5-7B | Miguel Tairum Cruz | wh_n300 | wh_n300 | 13/14 | 1.5 |
| Phi-3-mini | Miguel Tairum Cruz | wh_n150 | wh_n150 | 12/14 | 1.5 |
| Llama 3.2-3B | Miguel Tairum Cruz | wh_n150 | wh_n150 | 13/14 | 1.4 |
| Llama 3.2-1B | Miguel Tairum Cruz | wh_n150 | wh_n150 | 9/14 | 1.3 |
| DiffusionDrive | Mark O'Connor | — | wh_n300 | 7/7 | 1.3 |
| YuNet | Teja Priya Vardhineni | wh_n150 | wh_n150 | 7/14 | 1.2 |
| Qwen2.5-72B | Mark O'Connor | — | wh_llmbox_perf | 6/7 | 0.8 |
| VGGNet | Borys Bradel | wh_n150 | — | 5/7 | 0.8 |
| ESM2-650M | Miguel Tairum Cruz | — | bh_p150 | 6/7 | 0.7 |
| DistilBERT | Austin Ho | wh_n150 | — | 5/7 | 0.6 |
| BERT-Tiny | Brian Liu | wh_n150 | — | 3/7 | 0.6 |
| SqueezeBERT | Joseph Chu | wh_n150 | — | 5/7 | 0.6 |
| Janus-Pro-7B | Milos Micic | — | bh_p150 | 6/7 | 0.5 |
| VoxCPM2 | Miguel Tairum Cruz | — | bh_p150 | 6/7 | 0.5 |
| Mamba-2.8B | Miguel Tairum Cruz | wh_n150 | — | 3/7 | 0.4 |

## End-to-End Results

Last perf and accuracy report printed by `validate_perf_targets.py` in each leg's most recent job that produced one. Tier 3 targets are report-only.

### Llama 3.2-1B — `wh_n150`

Passes: 5/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757531) `failure`. Last pass: [2026-12-13](https://github.com/tenstorrent/tt-metal/actions/runs/49070105291/job/150944221256).

Report from [2026-12-13](https://github.com/tenstorrent/tt-metal/actions/runs/49070105291/job/150944221256) (`success`, commit `56bd0b13df0`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| llama-3.2-1b-instruct | 1 | 512 | top1 | 82.2266 | 79.0 | top1_token_accuracy |
| llama-3.2-1b-instruct | 1 | 512 | top5 | 97.2656 | 97.0 | top5_token_accuracy |

### Llama 3.2-3B — `wh_n150`

Passes: 7/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757851) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757851).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757851) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| llama-3.2-3b-instruct | 1 | 512 | top1 | 90.4297 | 89.0 | top1_token_accuracy |
| llama-3.2-3b-instruct | 1 | 512 | top5 | 98.4375 | 98.0 | top5_token_accuracy |

### Llama 3.2-11B Vision — `wh_llmbox_perf`

Passes: 7/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757527) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757527).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757527) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| llama-3.2-11b-vision | 1 | 18 | compile_decode | 40.4573 | 46.5663 | time(s) |
| llama-3.2-11b-vision | 32 | 22 | compile_decode | 8.1298 | 8.0576 | time(s) |
| llama-3.2-11b-vision | 4 | 40 | compile_decode | 5.3262 | 5.211 | time(s) |
| llama-3.2-11b-vision | 1 | 18 | compile_prefill | 46.0252 | 47.5856 | time(s) |
| llama-3.2-11b-vision | 32 | 22 | compile_prefill | 29.5264 | 32.0277 | time(s) |
| llama-3.2-11b-vision | 4 | 40 | compile_prefill | 3.7649 | 4.1318 | time(s) |
| llama-3.2-11b-vision | 1 | 18 | decode_t/s | 32.7001 | 30.4926 | tokens/s |
| llama-3.2-11b-vision | 32 | 22 | decode_t/s | 652.5543 | 698.7447 | tokens/s |
| llama-3.2-11b-vision | 4 | 40 | decode_t/s | 122.652 | 113.6354 | tokens/s |
| llama-3.2-11b-vision | 1 | 18 | decode_t/s/u | 32.7001 | 30.4926 | tokens/s/user |
| llama-3.2-11b-vision | 32 | 22 | decode_t/s/u | 20.3923 | 21.8358 | tokens/s/user |
| llama-3.2-11b-vision | 4 | 40 | decode_t/s/u | 30.663 | 28.4089 | tokens/s/user |
| llama-3.2-11b-vision | 1 | 18 | prefill_t/s | 16.0114 | 14.6461 | tokens/s |
| llama-3.2-11b-vision | 32 | 22 | prefill_t/s | 15.8171 | 14.6152 | tokens/s |
| llama-3.2-11b-vision | 4 | 40 | prefill_t/s | 27.3285 | 24.8101 | tokens/s |
| llama-3.2-11b-vision | 1 | 18 | prefill_time_to_token | 1.1242 | 1.229 | time_to_token |
| llama-3.2-11b-vision | 32 | 22 | prefill_time_to_token | 36.4163 | 39.4111 | time_to_token |
| llama-3.2-11b-vision | 4 | 40 | prefill_time_to_token | 3.4579 | 3.8089 | time_to_token |

### Qwen3-0.6B — `wh_n150`

Passes: 5/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757814) `failure`. Last pass: [2026-12-13](https://github.com/tenstorrent/tt-metal/actions/runs/49070105291/job/150944221195).

Report from [2026-12-13](https://github.com/tenstorrent/tt-metal/actions/runs/49070105291/job/150944221195) (`success`, commit `56bd0b13df0`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| qwen3-0.6b | 1 | 88 | compile_decode | 0.0682 | 0.0856 | time(s) |
| qwen3-0.6b | 1 | 88 | compile_prefill | 164.4236 | 130.9641 | time(s) |
| qwen3-0.6b | 1 | 88 | decode_t/s | 26.1447 | 21.4045 | tokens/s |
| qwen3-0.6b | 1 | 88 | decode_t/s/u | 26.1447 | 21.4045 | tokens/s/user |
| qwen3-0.6b | 1 | 88 | prefill_t/s | 1798.3406 | 1221.8998 | tokens/s |
| qwen3-0.6b | 1 | 88 | prefill_time_to_token | 0.0489 | 0.072 | time_to_token |

### Qwen3-0.6B — `bh_p150`

Passes: 7/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757533) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757533).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757533) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| qwen3-0.6b | 1 | 88 | compile_decode | 0.0071 | 0.0079 | time(s) |
| qwen3-0.6b | 1 | 88 | compile_prefill | 134.2455 | 120.3348 | time(s) |
| qwen3-0.6b | 1 | 88 | decode_t/s | 158.9616 | 158.1968 | tokens/s |
| qwen3-0.6b | 1 | 88 | decode_t/s/u | 158.9616 | 158.1968 | tokens/s/user |
| qwen3-0.6b | 1 | 88 | prefill_t/s | 8421.0526 | 7138.801 | tokens/s |
| qwen3-0.6b | 1 | 88 | prefill_time_to_token | 0.0104 | 0.0123 | time_to_token |

### Qwen3-1.7B — `wh_n150`

Passes: 5/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757484) `failure`. Last pass: [2026-12-13](https://github.com/tenstorrent/tt-metal/actions/runs/49070105291/job/150944221250).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757484) (`failure`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| qwen3-1.7b | 1 | 88 | compile_decode | 0.0724 | 0.0896 | time(s) |
| qwen3-1.7b | 1 | 88 | compile_prefill | 164.998 | 135.4532 | time(s) |
| qwen3-1.7b | 1 | 88 | decode_t/s | 23.5642 | 19.5842 | tokens/s |
| qwen3-1.7b | 1 | 88 | decode_t/s/u | 23.5642 | 19.5842 | tokens/s/user |
| qwen3-1.7b | 1 | 88 | prefill_t/s | 1411.7043 | 1151.8325 | tokens/s |
| qwen3-1.7b | 1 | 88 | prefill_time_to_token | 0.0623 | 0.0764 | time_to_token |

### Qwen3-1.7B — `bh_p150`

Passes: 7/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757543) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757543).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757543) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| qwen3-1.7b | 1 | 88 | compile_decode | 0.0105 | 0.0105 | time(s) |
| qwen3-1.7b | 1 | 88 | compile_prefill | 137.0333 | 126.9007 | time(s) |
| qwen3-1.7b | 1 | 88 | decode_t/s | 103.0074 | 102.8112 | tokens/s |
| qwen3-1.7b | 1 | 88 | decode_t/s/u | 103.0074 | 102.8112 | tokens/s/user |
| qwen3-1.7b | 1 | 88 | prefill_t/s | 5546.4515 | 4809.2688 | tokens/s |
| qwen3-1.7b | 1 | 88 | prefill_time_to_token | 0.0159 | 0.0183 | time_to_token |

### Qwen2.5-7B — `wh_n300`

Passes: 7/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757601) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757601).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757601) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| qwen2.5-7b-instruct | 1 | 512 | top1 | 86.7188 | 84.0 | top1_token_accuracy |
| qwen2.5-7b-instruct | 1 | 512 | top5 | 96.0938 | 96.0 | top5_token_accuracy |

### Qwen2.5-VL-32B — `wh_llmbox_perf`

Passes: 6/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757602) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757602).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757602) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| qwen2.5-vl-32b | 32 | 2048 | compile_decode | 0.0432 | - | time(s) |
| qwen2.5-vl-32b | 1 | 128 | compile_decode | 5.2877 | - | time(s) |
| qwen2.5-vl-32b | 32 | 2048 | compile_prefill | 0.6358 | - | time(s) |
| qwen2.5-vl-32b | 1 | 128 | compile_prefill | 15.3072 | - | time(s) |
| qwen2.5-vl-32b | 32 | 2048 | decode_t/s | 729.3563 | 624.0 | tokens/s |
| qwen2.5-vl-32b | 1 | 128 | decode_t/s | 27.4212 | 22.0 | tokens/s |
| qwen2.5-vl-32b | 32 | 2048 | decode_t/s/u | 22.7924 | 19.5 | tokens/s/user |
| qwen2.5-vl-32b | 1 | 128 | decode_t/s/u | 27.4212 | 22.0 | tokens/s/user |
| qwen2.5-vl-32b | 32 | 2048 | prefill_t/s | 3680.4924 | - | tokens/s |
| qwen2.5-vl-32b | 1 | 128 | prefill_t/s | 1074.0958 | - | tokens/s |
| qwen2.5-vl-32b | 32 | 2048 | prefill_time_to_first_token | 556.4473 | 616.0 | ms |
| qwen2.5-vl-32b | 1 | 128 | prefill_time_to_first_token | 119.17 | 260.0 | ms |

### Qwen2.5-VL-32B — `bh_quietbox_2`

Passes: 3/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757553) `failure`. Last pass: [2026-12-13](https://github.com/tenstorrent/tt-metal/actions/runs/49070105291/job/150944221218).

No perf or accuracy report in the last 7 days.

### Qwen2.5-VL-7B — `wh_llmbox_perf`

Passes: 7/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757550) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757550).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757550) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| qwen2.5-vl-7b | 32 | 2048 | compile_decode | 0.0274 | - | time(s) |
| qwen2.5-vl-7b | 1 | 128 | compile_decode | 5.9611 | - | time(s) |
| qwen2.5-vl-7b | 32 | 2048 | compile_prefill | 0.2903 | - | time(s) |
| qwen2.5-vl-7b | 1 | 128 | compile_prefill | 15.8795 | - | time(s) |
| qwen2.5-vl-7b | 32 | 2048 | decode_t/s | 1189.8392 | 992.0 | tokens/s |
| qwen2.5-vl-7b | 1 | 128 | decode_t/s | 43.8056 | 40.0 | tokens/s |
| qwen2.5-vl-7b | 32 | 2048 | decode_t/s/u | 37.1825 | 31.0 | tokens/s/user |
| qwen2.5-vl-7b | 1 | 128 | decode_t/s/u | 43.8056 | 40.0 | tokens/s/user |
| qwen2.5-vl-7b | 32 | 2048 | prefill_t/s | 8187.2442 | - | tokens/s |
| qwen2.5-vl-7b | 1 | 128 | prefill_t/s | 2289.9261 | - | tokens/s |
| qwen2.5-vl-7b | 32 | 2048 | prefill_time_to_first_token | 250.1452 | 280.0 | ms |
| qwen2.5-vl-7b | 1 | 128 | prefill_time_to_first_token | 55.897 | 65.0 | ms |

### QwQ-32B — `wh_llmbox_perf`

Passes: 6/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757538) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757538).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757538) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| qwq-32b | 32 | 688 | compile_decode | 0.0342 | 0.0394 | time(s) |
| qwq-32b | 32 | 688 | compile_prefill | 239.8729 | 291.5327 | time(s) |
| qwq-32b | 32 | 688 | decode_t/s | 932.5608 | 808.3601 | tokens/s |
| qwq-32b | 32 | 688 | decode_t/s/u | 29.1425 | 25.2613 | tokens/s/user |
| qwq-32b | 32 | 688 | prefill_t/s | 6795.0785 | 6990.3248 | tokens/s |
| qwq-32b | 32 | 688 | prefill_time_to_token | 0.1012 | 0.0984 | time_to_token |

### Gemma-2-2B — `wh_n150`

Passes: 3/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757607) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757607).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757607) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| gemma-2-2b | 1 | 512 | top1 | 94.0 | 90.0 | top1_token_accuracy |
| gemma-2-2b | 1 | 512 | top5 | 100.0 | 100.0 | top5_token_accuracy |

### Gemma-2-2B — `wh_n300`

Passes: 7/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757578) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757578).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757578) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| gemma-2-2b | 1 | 512 | top1 | 94.4 | 90.0 | top1_token_accuracy |
| gemma-2-2b | 1 | 512 | top5 | 100.0 | 100.0 | top5_token_accuracy |

### Gemma-2-9B — `wh_n300`

Passes: 5/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757541) `failure`. Last pass: [2026-12-13](https://github.com/tenstorrent/tt-metal/actions/runs/49070105291/job/150944221200).

Report from [2026-12-13](https://github.com/tenstorrent/tt-metal/actions/runs/49070105291/job/150944221200) (`success`, commit `56bd0b13df0`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| gemma-2-9b | 1 | 512 | top1 | 94.2 | 92.0 | top1_token_accuracy |
| gemma-2-9b | 1 | 512 | top5 | 100.0 | 100.0 | top5_token_accuracy |

### Mistral-Small-3.1-24B — `bh_quietbox_2`

Passes: 4/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757808) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757808).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757808) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| mistral-small-3.1-24b | 1 | 522 | decode_t/s | 28.4881 | - | tokens/s |
| mistral-small-3.1-24b | 1 | 522 | decode_t/s/u | 28.4881 | - | tokens/s/user |
| mistral-small-3.1-24b | 1 | 522 | prefill_t/s | 20.9812 | - | tokens/s |
| mistral-small-3.1-24b | 1 | 522 | prefill_time_to_token | 24.8794 | - | time_to_token |

### Falcon-7B — `wh_n150`

Passes: 6/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757797) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757797).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757797) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| falcon-7b-instruct | 32 | 9 | compile_decode | 124.8416 | 122.6036 | time(s) |
| falcon-7b-instruct | 32 | 9 | compile_prefill | 24.2597 | 20.4288 | time(s) |
| falcon-7b-instruct | 32 | 9 | decode_t/s | 425.7009 | 393.1159 | tokens/s |
| falcon-7b-instruct | 32 | 9 | decode_t/s/u | 13.3032 | 12.2849 | tokens/s/user |
| falcon-7b-instruct | 32 | 9 | prefill_decode_t/s/u | 0.1792 | 0.1792 | tokens/s/user |
| falcon-7b-instruct | 32 | 9 | prefill_t/s | 5.8118 | 5.8197 | tokens/s |
| falcon-7b-instruct | 32 | 9 | prefill_time_to_token | 5.506 | 5.4986 | time_to_token |

### Falcon-40B — `wh_llmbox_perf`

Passes: 7/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414758094) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414758094).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414758094) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| falcon-40b-instruct | 32 | 127 | compile_decode | 21.5975 | 28.4805 | time(s) |
| falcon-40b-instruct | 32 | 127 | compile_prefill | 20.6125 | 27.7995 | time(s) |
| falcon-40b-instruct | 32 | 127 | decode_t/s | 306.9178 | 143.3182 | tokens/s |
| falcon-40b-instruct | 32 | 127 | decode_t/s/u | 9.5912 | 4.4787 | tokens/s/user |
| falcon-40b-instruct | 32 | 127 | prefill_decode_t/s/u | 4.996 | 1.7427 | tokens/s/user |
| falcon-40b-instruct | 32 | 127 | prefill_t/s | 1334.7302 | 365.1527 | tokens/s |
| falcon-40b-instruct | 32 | 127 | prefill_time_to_token | 0.0959 | 0.3505 | time_to_token |

### Phi-3-mini — `wh_n150`

Passes: 6/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414758005) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414758005).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414758005) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| phi-3-mini-128k-instruct | 1 | 512 | top1 | 90.0 | 89.0 | top1_token_accuracy |
| phi-3-mini-128k-instruct | 1 | 512 | top5 | 99.4 | 99.0 | top5_token_accuracy |

### Mamba-2.8B — `wh_n150`

Passes: 3/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757887) `failure`. Last pass: [2026-12-12](https://github.com/tenstorrent/tt-metal/actions/runs/48934588865/job/150508449829).

Report from [2026-12-12](https://github.com/tenstorrent/tt-metal/actions/runs/48934588865/job/150508449829) (`success`, commit `2284cd79ae3`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| mamba-2.8b-slimpj | 32 | 129 | compile_decode | 18.4903 | 15.8601 | time(s) |
| mamba-2.8b-slimpj | 32 | 129 | compile_prefill | 37.7021 | 32.8236 | time(s) |
| mamba-2.8b-slimpj | 32 | 129 | decode_t/s | 241.111 | 198.4482 | tokens/s |
| mamba-2.8b-slimpj | 32 | 129 | decode_t/s/u | 7.5347 | 6.2015 | tokens/s/user |
| mamba-2.8b-slimpj | 32 | 129 | prefill_decode_t/s/u | 0.0521 | 0.0588 | tokens/s/user |
| mamba-2.8b-slimpj | 32 | 129 | prefill_t/s | 373.3521 | 346.2002 | tokens/s |
| mamba-2.8b-slimpj | 32 | 129 | prefill_time_to_token | 0.0521 | 0.0588 | time_to_token |

### VGGNet — `wh_n150`

Passes: 5/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757891) `failure`. Last pass: [2026-12-13](https://github.com/tenstorrent/tt-metal/actions/runs/49070105291/job/150944221328).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757891) (`failure`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| vggnet | 1 | - | fps | 0.0266 | - | fps |
| vggnet | 1 | - | fps | 0.053 | - | fps |

### BERT-Tiny — `wh_n150`

Passes: 3/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757943) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757943).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757943) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| bert-tiny | 8 | - | fps | 0.4014 | - | fps |

### BERT-Large — `wh_n150`

Passes: 4/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757853) `failure`. Last pass: [2026-12-13](https://github.com/tenstorrent/tt-metal/actions/runs/49070105291/job/150944221337).

Report from [2026-12-13](https://github.com/tenstorrent/tt-metal/actions/runs/49070105291/job/150944221337) (`success`, commit `56bd0b13df0`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| bert-large | 8 | - | fps | 318.5618 | - | fps |

### ModernBERT-base — `wh_n300`

Passes: 7/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757966) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757966).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757966) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| modernbert-base | 4 | - | fps | 0.1518 | - | fps |

### DistilBERT — `wh_n150`

Passes: 5/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757877) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757877).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757877) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| distilbert | 8 | - | fps | 0.3132 | - | fps |

### SqueezeBERT — `wh_n150`

Passes: 5/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757945) `failure`. Last pass: [2026-12-13](https://github.com/tenstorrent/tt-metal/actions/runs/49070105291/job/150944221415).

No perf or accuracy report in the last 7 days.

### YuNet — `wh_n150`

Passes: 4/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757843) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757843).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757843) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| yunet | 1 | - | fps | 78.0201 | 76.0 | fps |

### VibeVoice-1.5B — `bh_p150b_civ2`

Passes: 7/7. Latest run: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757833) `success`. Last pass: [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757833).

Report from [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49217341814/job/151414757833) (`success`, commit `4c605266058`):

| Model | Batch | Seq | Metric | Measured | Target | Unit |
|---|---|---|---|---|---|---|
| vibevoice-1.5b | 1 | 848 | decode_t/s | 36.47 | - | tokens/s |
| vibevoice-1.5b | 1 | 848 | prefill_t/s | 17.19 | - | tokens/s |
| vibevoice-1.5b | 1 | 848 | prefill_time_to_token | 49.3274 | - | time_to_token |
| vibevoice-1.5b | 1 | 848 | rtf | 0.8422 | - | rtf |

## Unit Results

Unit legs report PCC pass or fail only. The test counts come from the pytest summaries of the latest job.

| Test | SKU | Latest run | Result | Tests (latest run) | Passes (7 days) | Last pass |
|---|---|---|---|---|---|---|
| Llama 3.2-1B | `wh_n150` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425768) | `success` | 3 passed | 4/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425768) |
| Llama 3.2-3B | `wh_n150` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425926) | `success` | 2 passed | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425926) |
| Llama 3.2-11B Vision | `wh_llmbox_perf` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425760) | `success` | 2 passed | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425760) |
| Mistral-Small-3.1-24B vision | `wh_llmbox` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425787) | `success` | 8 passed | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425787) |
| BERT-Large | `wh_n150` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425759) | `failure` | no pytest summary | 4/7 | [2026-12-12](https://github.com/tenstorrent/tt-metal/actions/runs/48940422218/job/150526664820) |
| ModernBERT-base | `wh_n300` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425758) | `success` | 102 passed | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425758) |
| Gemma-2-2B | `wh_n150` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425745) | `success` | 2 passed | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425745) |
| Gemma-2-2B | `wh_n300` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425779) | `success` | 2 passed | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425779) |
| Gemma-2-9B | `wh_n300` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425767) | `success` | 2 passed | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425767) |
| QwQ-32B | `wh_llmbox_perf` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425878) | `success` | 4 passed | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425878) |
| Falcon-7B | `wh_n150` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425710) | `success` | 4 passed | 5/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425710) |
| Falcon-40B | `wh_llmbox_perf` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425806) | `success` | 8 passed, 8 skipped | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425806) |
| Qwen2.5-7B | `wh_n300` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425864) | `success` | 2 passed | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425864) |
| Qwen2.5-72B | `wh_llmbox_perf` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425863) | `success` | 2 passed | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425863) |
| Qwen2.5-VL-32B | `wh_llmbox_perf` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425801) | `success` | 2 passed, 4 skipped | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425801) |
| Qwen2.5-VL-7B | `wh_llmbox_perf` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425856) | `success` | 56 passed, 12 skipped | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425856) |
| Phi-3-mini | `wh_n150` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444426129) | `success` | 2 passed | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444426129) |
| YuNet | `wh_n150` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444426015) | `failure` | no pytest summary | 3/7 | [2026-12-11](https://github.com/tenstorrent/tt-metal/actions/runs/48726891798/job/149790941826) |
| DiffusionDrive | `wh_n300` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444426122) | `success` | 49 passed | 7/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444426122) |
| VibeVoice-1.5B | `bh_p150b_civ2` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444426007) | `success` | 10 passed | 7/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444426007) |
| esm2 | `bh_p150` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444426264) | `success` | 19 passed | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444426264) |
| VoxCPM2 component accuracy tests | `bh_p150` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444426003) | `success` | 42 passed, 16 skipped | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444426003) |
| Janus Pro-7B | `bh_p150` | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425780) | `success` | 3 passed | 6/7 | [2026-12-14](https://github.com/tenstorrent/tt-metal/actions/runs/49226250503/job/151444425780) |
