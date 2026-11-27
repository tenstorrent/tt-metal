# t834: babysit draft PR 66680 (H3 denoise preamble reuse)

State at 09:50 PST 2026-11-27 (run 3172).

- PR: https://github.com/tenstorrent/tt-metal/pull/66680 (draft, open). Head on origin and on the
  PR: 80b3cbcb1f3e (merges main at 4212b8a95a88). Read back at 09:30 PST: title and description equal
  task 797's files (`tt-project/t797/pr-66680-title.txt`, `pr-66680-description.md`), no reviewer
  requests, no comments, no reviews. `mergeable` read UNKNOWN (GitHub had not computed it; it was
  mergeable at 08:18 PST). Main (8141e91c513 at 09:35 PST) has not touched `models/tt_dit`, where
  all 4 PR files live, so no second merge is needed. Nothing was posted by this task.
- CI on 80b3cbcb1f3e so far:
  - `[post-commit] all - Static checks, linters etc.`: passed (run 46026567801).
  - `PR Gate` (run 46026568491) and `Merge Gate` (46026568527): skipped. PR Gate skips on a draft's
    pull_request event and needs a manual dispatch.
  - `(Tier 1) Models Unit Tests`: never ran on this head.
- CI runs used: 0 of 3. No dispatch has reached GitHub.

## Why CI has not started

The GitHub route goes through the user's workstation. blx04's side is fixed (0.2.1643 and later
take `workflow run ... -f key=value`; this host ran 0.2.1645), but the workstation still runs an
older tt-project, and its gh bridge refuses the call before gh runs. At 09:33-09:38 PST all three
dispatches (PR Gate; Tier 1 `model=minimax-h3`; Tier 1 `model=dit-common`) came back:

    refused on the workstation: its bridge runs an older release (it reports no version) that does
    not take `gh workflow run` like this; update tt-project on the workstation (rerun its install
    line, docs/install.md, Update), then run `ttp bridge setup <box>` there to restart its gh-pull
    service on the new release, then retry

- This is the user's step on his workstation. Task 842 (PR 66703, same wall) handed off blocked
  with that ask at about 09:40 PST, so this task sent no second notice.
- Upstream note 71cf256f840c452d: `ttp upstream --fixed` passes on blx04's release alone, so it is
  no wait for this. Task 842 recorded the regress at 09:40 PST. Do not `--ack` it until a dispatch
  really works.
- Possible second wall after the update: tt-buddy msg #1770 (11-17) got "Actor is not allowed to
  trigger Actions workflows" for the same GitHub account on another repo. `dispatch.sh` stops and
  wakes the task if tt-metal answers that.

## The wait (model-free, scripts in this folder)

1. `bridge-probe.sh` (retry_when): passes once an answer in `~/.tt-project/gh-outbox/*.done` from the
   last 40 min carries `bridge_version` 0.2.1643 or newer. It makes one `gh pr view` read through
   the route every 15 min so that a fresh answer exists. Prints what it saw.
2. `dispatch.sh` (on_pass_cmd): sends the three dispatches once each on
   `--ref ttp/t711-draft-pr-to-tt-metal-main-h3-denoise-pre`, records each accepted one in
   `dispatch.state` (never sent again), exits 0 when all three are accepted, non-zero (a wake) on any
   refusal or when one is still queued after 500 s. Tested against a stub at 09:43 PST.
3. `ci-wait.sh` (second stage): 3 minutes after the last dispatch it runs
   `ttp ci --repo tenstorrent/tt-metal --branch ttp/t711-draft-pr-to-tt-metal-main-h3-denoise-pre`.
   Its pass wakes the task at standard tier.

## Next step at that wake

1. Read `dispatch.state` (which runs were accepted and when) and the `ttp ci` output: run ids,
   URLs, results, any `hung:` line.
2. Triage each failure against main's latest run of the same job. Ours: fix as a new commit (CPU
   test ids named exactly), `ttp checks`, publish with `ttp push --own --detach`, one rerun
   (`ttp gh-queue run -- run rerun <id> --failed`). Main's own or flaky: name the main run showing it.
3. Read the PR back (mergeable, comments, reviews); answer any comment (each ends `<!-- ttp -->`).
4. `ttp upstream --ack 71cf256f840c452d "<the accepted dispatch as evidence>"`.
5. Hand off with: head commit, CI runs with URLs and results, triage, comments answered, what is left.

If `dispatch.sh` woke the task instead: its output names the refused dispatch and the ones already
accepted. Never re-send an accepted one; at most 3 CI runs in all; never Tier 1 without `model`.

The PR stays a draft: no `gh pr ready`, no reviewers, no merge, no device job, no speed measurement.

## Run 3216 (2026-11-27 15:25 PST): CI results on head 80b3cbcb1f3e

- PR read back 15:30 PST: title and description match t797's files, draft, MERGEABLE, no comments or reviews. Nothing posted.
- PR Gate (dispatch) 46053028967: success.
- Tier 1 `model=minimax-h3` 46053043562: failure. Failed job 140692660502 "Minimax H3 Memory Test [wh_llmbox]"; "TT-DiT MiniMax-H3 component unit tests [bh_sc1]" passed.
- Tier 1 `model=dit-common` 46053057874: failure. Failed jobs 140692845813 "[bh_quietbox_2]" and 140692845866 "[wh_n150]" of "TT-DiT common unit tests".
- Main's latest scheduled run of the same workflow: 46060941920 (698a59b165, 12:03 PST), failure; before it 45937701396 and 45888162390, both failure.
- All 3 allowed CI runs are used. Never dispatch again; a rerun is allowed only after a fix of ours.
- Left: read the 3 failed job logs and main's failed jobs, decide ours vs main's, ack upstream note 71cf256f840c452d.

### Triage (run 3216, 16:00 PST): all three failed jobs fail the same way on main; nothing of ours, no fix, no rerun

Main run compared: scheduled `(Tier 1) Models Unit Tests` 46060941920 on main 698a59b165 (12:03 PST 11-27). The scheduled runs before it (45937701396, 45888162390) fail the same three jobs.

| Our job | Failure | Same job on main |
|---|---|---|
| 140692660502 Minimax H3 Memory Test [wh_llmbox] | `test_mock_oom_minimax_h3.py::test_ref2va_warmup_fits_on_mock[wormhole_b0-4x8_WH]` and `::test_t2va_warmup_fits_on_mock[wormhole_b0-4x8_WH]`: `OSError: [Errno 30] Read-only file system: '/mnt/MLPerf/huggingface/tt_dit_cache/MiniMaxAI/MiniMax-H3/...'` | 140718790712: the same 2 tests, the same error |
| 140692845866 TT-DiT common unit tests [wh_n150] | `test_sdpa_min_blocked_pack_tiles_callers.py::test_dit_attention_sets_min_blocked_pack_tiles` (names `attention_minimax_h3.py:548`, a file the PR does not touch) and `test_tensor_utils.py::test_replay_with_new_input_compiles_nothing[wormhole_b0-mesh_device0]` (`assert 4 == 3`) | 140718849049: the same 2 tests, the same messages |
| 140692845813 TT-DiT common unit tests [bh_quietbox_2] | "The action has timed out." after 115 min, plus `test_group_norm[blackhole-8-input_shape5-1-fabric1d-mesh_device0]` (TT_FATAL groupnorm.cpp:322) and `test_replay_with_new_input_compiles_nothing[blackhole-mesh_device0]` (`assert 4 == 3`) | 140718790548: timed out after 115 min with the same 2 test failures |

The PR's own job, "TT-DiT MiniMax-H3 component unit tests [bh_sc1]" (140692660786), passed, and PR Gate 46053028967 passed.
The PR changes only `pipelines/minimax_h3/packing.py`, `pipelines/minimax_h3/pipeline_minimax_h3.py`, `utils/tracing.py` and its new test.
Task finished: nothing left for a later run of #834.
