# DiT model test digest: main, 2026-12-14 16:05 UTC to 2026-12-15 16:05 UTC

## Runs checked (main, last 24h, compared against the previous run of each workflow)
| Workflow | Run(s) in window | Overall | Previous run |
|---|---|---|---|
| (T1) Models Unit | 49380123118 (12-14 20:03), 49460017044 (12-15 04:03) | failure | 49209654070 |
| (T1) Models E2E | 49444308590 (12-15 02:09, **still in progress**: 2 quad perf jobs) | — | 49196440098 |
| (T2) Models Unit | 49436991275 | failure | 49191160109 |
| (T2) Models E2E | 49452870923 | failure | 49203582043 |
| (T3) Models Unit | 49477695442 | failure | 49226250503 |
| (T3) Models E2E | 49468692558 | failure | 49217341814 |
| Package and release (release-demo-tests) | 49428484243 | failure | 49184744286 |

No runs of the other release or publish workflows (`release-build-test-publish`, `publish-release-image*`, `demo-sp-release`) on main in the window.

## Changed from passing to failing
| Test | Type | Cause | Job |
|---|---|---|---|
| TT-DiT Wan2.2-T2V-A14B e2e [wh_galaxy_perf] (T1 e2e) | **CODE** | `TT_FATAL @ ttnn/core/tensor/topology_check.cpp:343`: shards labeled as replicas have different contents during weight conversion/caching (4x8 mesh). It passed at d612388b and failed at e8434374. | https://github.com/tenstorrent/tt-metal/actions/runs/49444308590/job/152224729361 |
| TT-DiT Wan2.2-I2V-A14B single galaxy perf [bh_sc1_high_power] (T1 e2e) | **CODE, likely (perf)** | Denoising took 124.7s against an allowed range of 44 to 83s (about 50% slower). The run did not crash. The host also logged slow ETH training, so rule out hardware before bisecting. | https://github.com/tenstorrent/tt-metal/actions/runs/49444308590/job/152224729246 |
| TT-DiT Wan2.2-T2V-A14B single galaxy perf [bh_sc1_high_power] (T1 e2e) | INFRA | `POST_RESET failed` for /dev/tenstorrent/16-19, so the job never reached tests | https://github.com/tenstorrent/tt-metal/actions/runs/49444308590/job/152224729149 |
| TT-DiT Qwen-Image unit [bh_quietbox_2] (T2 unit) | INFRA | Bad runner qb2-120-p03t03 (see below) | https://github.com/tenstorrent/tt-metal/actions/runs/49436991275/job/152181641957 |
| TT-DiT Wan2.2-A14B transformer block unit [bh_sc4] (T1 unit 20:03 run) | INFRA, flaky | Galaxy cluster recovery failed after 10 attempts. It **passed again** in the 04:03 run. | https://github.com/tenstorrent/tt-metal/actions/runs/49380123118/job/151986194297 |

## Changed from failing to passing
- TT-DiT Wan2.2-I2V-A14B multihost quad e2e [bh_sc4] (T1 e2e)
- TT-DiT Wan2.2-T2V-A14B multihost quad e2e [bh_sc4] (T1 e2e)
- Flux multihost tests [bh_sc1] (T1 unit; failed on 12-14 04:03, passed in both runs since)
- TT-DiT Wan2.2-A14B transformer block unit [bh_sc4]: passed in the 04:03 run after the 20:03 infra failure
- Still running: Wan2.2-I2V and Wan2.2-T2V multihost quad perf [bh_sc4_high_power]. Both failed in the previous run.

## Still failing (failed in the previous run and again in this window)
| Test | Type | Cause |
|---|---|---|
| TT-DiT common unit tests [bh_quietbox_2, wh_n150] (T1 unit) | **CODE** | Guard tests in `models/tt_dit/tests/unit/test_sdpa_min_blocked_pack_tiles_callers.py`: (1) `models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py:800` creates an SDPAProgramConfig without `min_blocked_pack_tiles=2`; (2) `min_blocked_pack_tiles` is set outside models/tt_dit (`models/experimental/ops/quasar/tests/...`). 2 failed, about 1,100 passed. |
| Flux.1-dev, Flux.1-schnell, Flux.2-dev, Wan2.2-T2V unit [bh_quietbox_2] (T1 unit); Flux.1 dev/schnell, Flux.2-dev, Wan2.2-T2V e2e [bh_quietbox_2] (T1 e2e); Qwen-Image e2e [bh_quietbox_2] (T2 e2e); release-demo Wan2.2-T2V e2e [bh_quietbox_2] (package-and-release) | INFRA | Every one of these ran on runner **qb2-120-p03t03** and failed at "Prepare workflow directory" in 0s: `Access to the path .../_actions/.../cachew-checkout/__pycache__/checkout.cpython-310.pyc is denied`. A root-owned file was left in the runner's _actions cache. Flux.1 release-demo jobs on other quietbox runners passed. **Fix: clean that runner's `_work/_actions` directory.** |
| TT-DiT encoder unit tests [wh_llmbox] (T1 unit) | INFRA | Hugging Face model download failed (offline runner with read-only HF cache). 23 failed, 104 passed. |
| TT-DiT Wan2.2-T2V-A14B unit [wh_galaxy] (T1 unit) | INFRA (04:03); possibly CODE (20:03) | 04:03: HF token expired (401) while fetching golden data. 20:03: device hang, `TT_THROW cq_backing.cpp:299` dispatch timeout in test_attention_wan. |
| TT-DiT Flux.2-dev multihost unit and e2e [bh_sc1] (T1) | INFRA | HF 403 GatedRepoError for black-forest-labs/FLUX.2-dev: the CI token is not authorized for the gated repo. |
| TT-DiT Mochi unit [wh_galaxy, wh_llmbox] (T3 unit), Mochi e2e [wh_galaxy_perf, wh_llmbox_perf] (T3 e2e) | INFRA | HF 404 for genmo/mochi-1-preview: the repo is not reachable with CI credentials and is not in the local cache. |
| TT-DiT Motif-Image-6B e2e [wh_llmbox_perf] (T2 e2e) | INFRA | `OSError: [Errno 28] No space left on device` on the runner |

## Passing
- **Minimax H3 Memory Test [wh_llmbox]**: passed in both T1 unit runs, and also in the previous run.
- TT-DiT SD3.5 Large unit and e2e; Motif-Image-6B unit; Wan2.2-I2V-A14B unit [wh_galaxy]; VBench x3 [bh_p150]
- Multihost: LTX-2.3 component unit, LTX-2.3 Fast/Pro I2V/T2V e2e and perf; Ideogram 4; MiniMax-H3 component unit; Wan2.2-I2V and Wan2.2-T2V unit (single BH galaxy)
- Package-and-release: TT-DiT Flux.1 dev and schnell e2e

## All failing job links (in window)
```
T1 unit 20:03 (49380123118)
  Flux.1-dev unit [qb2]           https://github.com/tenstorrent/tt-metal/actions/runs/49380123118/job/151986195624
  Flux.1-schnell unit [qb2]       https://github.com/tenstorrent/tt-metal/actions/runs/49380123118/job/151986195848
  Flux.2-dev unit [qb2]           https://github.com/tenstorrent/tt-metal/actions/runs/49380123118/job/151986195754
  Wan2.2-T2V unit [qb2]           https://github.com/tenstorrent/tt-metal/actions/runs/49380123118/job/151986195772
  Wan2.2-T2V unit [wh_galaxy]     https://github.com/tenstorrent/tt-metal/actions/runs/49380123118/job/151986195831
  common unit [qb2]               https://github.com/tenstorrent/tt-metal/actions/runs/49380123118/job/151986195714
  common unit [wh_n150]           https://github.com/tenstorrent/tt-metal/actions/runs/49380123118/job/151986195691
  encoder unit [wh_llmbox]        https://github.com/tenstorrent/tt-metal/actions/runs/49380123118/job/151986195625
  Flux.2-dev multihost unit       https://github.com/tenstorrent/tt-metal/actions/runs/49380123118/job/151986194127
  Wan2.2 xformer block [bh_sc4]   https://github.com/tenstorrent/tt-metal/actions/runs/49380123118/job/151986194297
T1 unit 04:03 (49460017044)
  Flux.1-dev unit [qb2]           https://github.com/tenstorrent/tt-metal/actions/runs/49460017044/job/152258785889
  Flux.1-schnell unit [qb2]       https://github.com/tenstorrent/tt-metal/actions/runs/49460017044/job/152258785853
  Flux.2-dev unit [qb2]           https://github.com/tenstorrent/tt-metal/actions/runs/49460017044/job/152258785798
  Wan2.2-T2V unit [qb2]           https://github.com/tenstorrent/tt-metal/actions/runs/49460017044/job/152258785839
  Wan2.2-T2V unit [wh_galaxy]     https://github.com/tenstorrent/tt-metal/actions/runs/49460017044/job/152258785897
  common unit [qb2]               https://github.com/tenstorrent/tt-metal/actions/runs/49460017044/job/152258785628
  common unit [wh_n150]           https://github.com/tenstorrent/tt-metal/actions/runs/49460017044/job/152258785772
  encoder unit [wh_llmbox]        https://github.com/tenstorrent/tt-metal/actions/runs/49460017044/job/152258785765
  Flux.2-dev multihost unit       https://github.com/tenstorrent/tt-metal/actions/runs/49460017044/job/152258783796
T1 e2e (49444308590)
  Flux.1 dev e2e [qb2]            https://github.com/tenstorrent/tt-metal/actions/runs/49444308590/job/152224729292
  Flux.1 schnell e2e [qb2]        https://github.com/tenstorrent/tt-metal/actions/runs/49444308590/job/152224729326
  Flux.2-dev e2e [qb2]            https://github.com/tenstorrent/tt-metal/actions/runs/49444308590/job/152224729422
  Wan2.2-T2V e2e [qb2]            https://github.com/tenstorrent/tt-metal/actions/runs/49444308590/job/152224729352
  Wan2.2-T2V e2e [wh_galaxy_perf] https://github.com/tenstorrent/tt-metal/actions/runs/49444308590/job/152224729361
  Flux.2-dev multihost e2e        https://github.com/tenstorrent/tt-metal/actions/runs/49444308590/job/152224729244
  Wan2.2-I2V 1-galaxy perf        https://github.com/tenstorrent/tt-metal/actions/runs/49444308590/job/152224729246
  Wan2.2-T2V 1-galaxy perf        https://github.com/tenstorrent/tt-metal/actions/runs/49444308590/job/152224729149
T2 unit (49436991275)
  Qwen-Image unit [qb2]           https://github.com/tenstorrent/tt-metal/actions/runs/49436991275/job/152181641957
T2 e2e (49452870923)
  Motif-Image-6B e2e              https://github.com/tenstorrent/tt-metal/actions/runs/49452870923/job/152234910991
  Qwen-Image e2e [qb2]            https://github.com/tenstorrent/tt-metal/actions/runs/49452870923/job/152234911049
T3 unit (49477695442)
  Mochi unit [wh_galaxy]          https://github.com/tenstorrent/tt-metal/actions/runs/49477695442/job/152318246256
  Mochi unit [wh_llmbox]          https://github.com/tenstorrent/tt-metal/actions/runs/49477695442/job/152318246301
T3 e2e (49468692558)
  Mochi e2e [wh_galaxy_perf]      https://github.com/tenstorrent/tt-metal/actions/runs/49468692558/job/152288321555
  Mochi e2e [wh_llmbox_perf]      https://github.com/tenstorrent/tt-metal/actions/runs/49468692558/job/152288321591
Package and release (49428484243)
  release-demo Wan2.2-T2V e2e     https://github.com/tenstorrent/tt-metal/actions/runs/49428484243/job/152513685945
```
SDXL (UNet, not DiT) and MiniMax-M3 jobs were left out as outside scope.
