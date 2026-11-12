# t603 result (2026-11-12 00:05 PST)

All GitHub reads went through `ttp gh-queue run` (the Mac route). Nothing on GitHub was changed. No branch was deleted.

## 1. PR 56035: closed, not merged; main does not have its change

`ttp gh-queue run -- pr view 56035 --repo tenstorrent/tt-metal --json state,closedAt,mergedAt,headRefName,title`:

```
{"closedAt":"2026-11-10T11:31:11Z","headRefName":"smarton/agmm-cache-identity-20260909","mergedAt":null,"state":"CLOSED","title":"ttnn/ccl: complete AGMM program cache identity and resolve cache-key aliasing"}
```

`ttp gh-queue run -- api 'repos/tenstorrent/tt-metal/issues/56035/events?per_page=100' --jq '[.[] | select(.event=="closed" or .event=="reopened") | {event, actor: .actor.login, created_at}]'`:

```
[{"actor":"smartonTT","created_at":"2026-11-10T11:31:11Z","event":"closed"}]
```

- Closed by the GitHub account smartonTT (the user's account) on 2026-11-10 03:31 PST. It was never reopened or merged.
- FastH3 had no gh login on blx04 then (logged out since the 11-08 lockdown). I found no FastH3 record of closing it.
- (The spec's first events call, without `?per_page=100`, returned `[]`: the close event is past the first page of 30 events. The `--paginate` form was refused by the route.)

Does main have the change? No.
- origin/main at 0de8c7f3aad (newest commit dated 2026-11-08 09:31 PST). PR head is e948a84b86e (`refs/pull/56035/head`), merge base 5079d38e859.
- The PR is not an ancestor of main, and all 6 files the PR changes still differ from main:
  - `all_gather_minimal_matmul_async_device_operation_types.hpp`: +22/-6. The `static_assert` arity guard is at line 172 in the PR; main has no `static_assert` in this file.
  - `tests/ttnn/unit_tests/gtests/ccl/test_all_gather_minimal_matmul_async_cache_identity.cpp` (host GTest, +82): not on main.
  - `models/tt_dit/tests/models/wan2_2/test_all_gather_minimal_matmul_async.py` (device regression, +147/-14), `tests/ttnn/unit_tests/gtests/sources.cmake` (+1), `tests/pipeline_reorg/models_unit_tests.yaml` (+17), `.github/time_budget.yaml` (+2): not on main.

## 2. The user's open PRs

From `ttp gh-queue run -- api 'search/issues?q=is:pr+is:open+author:@me&per_page=100'`. The spec's `search prs` call is not on the route's allowlist, so I used this search API call instead.

| Repo | PR | Draft | Title | Head branch (tt-metal only) |
|---|---|---|---|---|
| tt-metal | [65292](https://github.com/tenstorrent/tt-metal/pull/65292) | yes | [tt_dit] LTX-2: export the mp4 through the on-device YUV path by default | ttp/t609-draft-pr-to-main-port-pr-1-of-608-s-spee |
| tt-metal | [64844](https://github.com/tenstorrent/tt-metal/pull/64844) | yes | didt max_util: log one CRC-32 per worker core of the last output tile | ttp/t11249-maxutil-crc-rebase |
| tt-metal | [63872](https://github.com/tenstorrent/tt-metal/pull/63872) | yes | exabox health check: flag tray 12 V feed faults from HSC latches | ttp/t7079-busbar-hsc-check |
| tt-metal | [60209](https://github.com/tenstorrent/tt-metal/pull/60209) | yes | LTX-2.3 distilled: turn on bit-identical speed gains and a faster mp4 export by default | ttp/ltx23-main-pr |
| tt-metal | [59244](https://github.com/tenstorrent/tt-metal/pull/59244) | yes | Prepare C04 native GQA requalification with strict evidence binding | ttp/t68-deliver-reviewed-c04-harness-with-applic |
| tt-metal | [59242](https://github.com/tenstorrent/tt-metal/pull/59242) | yes | Add default-off C12 vocoder packing and time-block experiment | ttp/t59-deliver-independently-reviewed-c12-exper |
| tt-metal | [59235](https://github.com/tenstorrent/tt-metal/pull/59235) | yes | Fix LTX FPS propagation when refreshing trace anchors | ttp/t27-fix-pipeline-fps-propagation-during-chan |
| tt-metal | [55453](https://github.com/tenstorrent/tt-metal/pull/55453) | no | ltx: harden weight caches and add serving quality tiers | smarton/ltx-rt-pr1-cache-quality-20260904 |
| tray-test | [153](https://github.com/tenstorrent/tray-test/pull/153) | yes | hc2 step A part 1: core file manifest, local-only list and open-source lint for traytest/hc | |
| skills | [49](https://github.com/tenstorrent/skills/pull/49) | yes | tt-buddy note: lock with a noclobber create, not mkdir | |
| skills | [47](https://github.com/tenstorrent/skills/pull/47) | yes | tt-buddy run: device-hygiene guidance for shared devices | |
| skills | [46](https://github.com/tenstorrent/skills/pull/46) | yes | tt-profiler: PM FPU UTIL, warm window, dropped markers and tt-npe columns | |
| tt-dc-metal-infra | [73](https://github.com/tenstorrent/tt-dc-metal-infra/pull/73) | yes | bmc-power-api: read-only failing-busbar flag (HSC latch) and staggered tray HSC monitor | |
| tt-device-mcp | [257](https://github.com/tenstorrent/tt-device-mcp/pull/257) | no | Broker recovery and health hardening (consolidated) | |
| tt-smi | [282](https://github.com/tenstorrent/tt-smi/pull/282) | no | tt-smi -glx_reset: full-box recovery (keep going past a failed chip, rescan and recount to 32, name missing chips) | |

That is 15 open PRs. Head branches for tt-metal come from `pr list --repo tenstorrent/tt-metal --author @me --state open`.

## 3. The 22 merged origin branches: none deleted, all skipped

The spec's guard is `git merge-base --is-ancestor origin/<b> origin/main`. It fails for all 22 branches, so I skipped every one and pushed nothing.
- Every branch is still at the sha in remote-prune-list.txt.
- Every branch is fully contained in origin/ltx-rt (85b0c0db242) and in origin/ttp/t48-ltx25-integrated (1cbd0714a00). Deleting them would lose no work.
- None is the head of an open tt-metal PR.
- The prune list itself says these branches were picked as "contained in t48, ltx-rt or main", not main alone.

Skip reason for each branch: in ltx-rt and t48, but not an ancestor of origin/main.

ttp/t107-fix-pre-existing-test-denoise-trims-v2a-, ttp/t113-fold-t100-conv3d-blockings-into-t48, ttp/t117-t48-replace-5-non-fitting-ltx-conv3d-blo, ttp/t125-fold-t121-vae-reference-check-into-t48-o, ttp/t13-cut-mp4-export-0-70s-and-first-replay-en, ttp/t154-t48-cleanup-step-3-removal-commit-of-the, ttp/t20-wire-conv-decoder-as-main-ltx-2-5-decode, ttp/t22-continue-ltx-2-5-denoise-optimization-fr, ttp/t26-fix-ltx-2-5-dit-cache-key-instability-th, ttp/t31-try-pr-57395-bh-sdpa-set-on-ltx-2-5-dit-, ttp/t44-off-device-prototype-conv-vae-decode-op-, ttp/t48-integrate-all-ltx-2-5-wins-on-one-branch, ttp/t48-notes-archive, ttp/t52-fix-stale-gemma-import-paths-in-ltx-unit, ttp/t55-pre-pr-cleanup-of-t48-branch-off-device, ttp/t67-integrate-t40-gemma-trace-capture-fix-in, ttp/t69-land-66-fold-time-pad-default-d432db76c6, ttp/t72-land-60-w-mask-fold-as-default-on-t48-in, ttp/t73-cherry-pick-gate-fold-80882b291c2-onto-t, ttp/t8-ltx-2-5-quality-harness-pcc-psnr-partial, ttp/t91-fix-ref-encoder-warmup-skipped-on-early-, ttp/t92-remove-duplicate-warmup-encode-definitio

To delete them, a follow-up spec needs to accept "ancestor of origin/ltx-rt or origin/ttp/t48-ltx25-integrated" as the merge test.
