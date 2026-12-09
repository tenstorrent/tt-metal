# task #1665: HyperFlow video + audio reference clip (13 s 1344x768, 32 chips): what fills the time outside the steps

Draft of 13:35 EST 2026-12-09 (state save; the final table follows below when the reads end).
A read: no code change, no device job, no measurement of ours. Tree read: ltx-rt tip 1eb139608025.
Serving's numbers are from the broker logs of the two served clips (data of the serving project):
`/var/log/tt-device-broker/2026-12-09_150310_479.log` (clip 1, job 8665) and
`/var/log/tt-device-broker/2026-12-09_160955_486.log` (clip 2, job 8685).

## Step 1
`packed sequence 211183 -> bucket 240640` (clip 2; clip 1: 211207), 97,869 condition rows: task 1664's
full-length case (about 212,300 rows). The reference was as long as the clip.

## Stage split outside the steps (clip 1 / clip 2, seconds; from log time stamps)

| part | s | where, how often | code |
| --- | --- | --- | --- |
| serving sandbox decode + prep | 1.65 / 1.67 | host CPU, per request | ltx-server worker.py:3955-4004, 4660-4690 |
| before the `ref2va` log line | 7.6 / 8.4 | host CPU, per request (cause not confirmed) | references.py:174-181, packing_ref2va.py:492-523; ltx-server worker.py:986-989 |
| Qwen3-VL prompt + vision encode (13,350 tokens) | 2.4 / 3.0 | device, per request | pipeline_minimax_h3.py:3038-3039, 1780, 1853 |
| audio encoder reload | 2.58 / 2.57 | weights to device, per request (evicted by the transformer) | pipeline_minimax_h3.py:3048, 2555-2559, 2385-2392 |
| VAE encoder load | 1.2 / 0.93 | per request (same eviction) | pipeline_minimax_h3.py:2385-2392 |
| reference VAE encode + audio encode + packing | 17.5 / 16.9 | device, per request | pipeline_minimax_h3.py:3050-3067, references.py:223-296 |
| preamble | 7.3 / 1.2 | clip 1: 6.2 s kernel compile for the new shape, once | pipeline_minimax_h3.py:4794, 5201 |
| denoise | 135.6 / 135.5 | 17.7 first, 16.83 x 7 | task 1664 |
| decode (+ handback) | 1.8 / 1.7 (+0.37) | device + host | |

Serving runs the ladder (`MINIMAX_H3_DYNAMIC_LENGTH=0`, ltx-server config.py:2378): 211,183 rows padded to 240,640 (+13.9%).
