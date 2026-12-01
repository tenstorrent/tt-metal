# t1097: one Tier 1 `model=dit-common` run on PR 66680's head a428516beb69

PR: https://github.com/tenstorrent/tt-metal/pull/66680 (draft, branch `ttp/t711-draft-pr-to-tt-metal-main-h3-denoise-pre`).

## Before the dispatch (04:59-05:01 PST 12-01)

- `pr view 66680 --json headRefName,headRefOid,isDraft`: head a428516beb6914bfc6aa9f8e17bc8457fcc45194, draft true.
- `.github/workflows/models-t1-unit-tests.yaml` at that head: `workflow_dispatch` input `model`, type choice, `dit-common` is option line 29.
- Dispatched runs on that head before ours: only 46607724301 (`model=minimax-h3`, completed success, created 00:31 PST). No dit-common run queued or running.

## The one dispatch (05:01-05:02 PST 12-01)

- First try, 04:59 PST: `ttp gh-queue run -- workflow run ...` with the tool's stdin open hung for 2 min and was killed; it queued nothing (no `.q`, `.taken` or `.done` of it in `~/.tt-project/gh-outbox`). Cause: `workflow run` is in prguard's `STDIN_COMMANDS`, so `gh-queue run` reads stdin to its end before it queues. Every `workflow run` call here needs `</dev/null`.
- The dispatch, queued 05:01:59 PST (exit 75, key 8b34f335975e0d13f63d1eebd549b30f), answered 05:02:22 PST (rc 0):
  `ttp gh-queue run -- workflow run models-t1-unit-tests.yaml -R tenstorrent/tt-metal --ref ttp/t711-draft-pr-to-tt-metal-main-h3-denoise-pre -f model=dit-common </dev/null`
  -> https://github.com/tenstorrent/tt-metal/actions/runs/46652176674 (run id 46652176674).
- This is the one run. NEVER dispatch again. The answer is kept for 24 h, so the same call again until 05:02 PST 12-02 only re-reads it; after that it would dispatch a second run.
