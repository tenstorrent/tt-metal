# t797 notes (PR 66680: merge main, re-test, hand to review)

State at 2026-11-27 01:10 PST:

- Worktree `tt-project/worktrees/t797`, branch `ttp/t711-draft-pr-to-tt-metal-main-h3-denoise-pre`.
- Head `80b3cbcb1f3e9ef2970a400bb5eb517dcbace67b` (unpublished): one merge commit, parents f87fe5300e4b (old PR head, still the remote tip)
  and 4212b8a95a88 (origin/main). Do not rebase, squash or force-push. Do not publish: the review does.
- Done: conflict resolution, step 3 answer, CPU tests (82 passed, 5 skipped at this head), pre-commit, slop,
  the opus ponytail lane (pass; its one nit is fixed in the head), the description and title files here.
- Not done: `ttp checks`. It refuses the head: its leak scan reads main's own merged commits and trips on
  main's commit 416d26c84000 (`.github/scripts/test_llk_pr_review.py`, a redaction test string with a
  private-key header line, no key). Upstream note `aa17ecfd98b657a0` (urgent) asks tt-project to fix the scan.
  Never bypass the scan.

Next step, once `ttp upstream --fixed aa17ecfd98b657a0` exits 0:

1. `cd tt-project/worktrees/t797 && git rev-parse HEAD` must print `80b3cbcb1f3e9ef2970a400bb5eb517dcbace67b`.
2. `ttp checks`. If it still refuses on a commit of main, the fix does not cover this case: say so with
   `ttp note --to tt-project` on the same note and hand off `waiting` again.
3. When it passes: `ttp upstream --ack aa17ecfd98b657a0 "ttp checks passes on 80b3cbcb1f3e, a merge of main"`.
4. Hand off `done`: copy `tt-project/t797/handoff-done.json` to the new run's `result.json` (it holds the
   summary, the chat message, the self-check and the follow-up). If the earlier `waiting` hand-off already
   posted the long message to the chat, shorten `message` to two lines (checks pass; handed to review).

CPU test recipe (no ttnn build of main on blx04; main's Python against t701's ltx-rt build):

    T701=$(realpath ../t701); PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
    export TT_METAL_HOME=$PWD LD_LIBRARY_PATH=$T701/build_Release/lib
    PYTHONPATH=$PWD:$T701/ttnn:$PWD/tools ttp clip -- $PY -m pytest --rootdir=. --confcutdir=. -q -p no:cacheprovider \
      models/tt_dit/tests/unit/test_minimax_h3_shape_cache.py \
      models/tt_dit/tests/models/minimax_h3/test_packing_minimax_h3.py \
      models/tt_dit/tests/unit/test_residency.py models/tt_dit/tests/unit/test_tracer_registry.py \
      models/tt_dit/tests/models/minimax_h3/test_vsa_geometry_minimax_h3.py

Importing that build can leave an empty `../t701/build/profiler/build_wasm/traces` tree in t701's worktree:
remove it with `rmdir` (only if `find ../t701/build -type f` lists nothing).

State at 2026-11-27 07:15 PST (run 3117):

- `ttp upstream --fixed aa17ecfd98b657a0` still exits 1 (no fix recorded), but on harness 0.2.1635 `ttp checks --detach`
  no longer refuses the head at the start: it is queued for a host checks slot on 80b3cbcb1f3e.
- Hand-off: `waiting` on `ttp checks --result tt-project/state/runs/3117`. A pass records the `done` hand-off
  (from handoff-done.json) without a model run and acks the upstream note. A failure wakes the task: if it is the
  leak scan on main's commit 416d26c84000 again, hand off `waiting` on `ttp upstream --fixed aa17ecfd98b657a0`.
