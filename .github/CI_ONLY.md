# Testing CI changes with CI-testing secrets (`/ci-only`)

Use this to run a change to `.github/` on real CI infrastructure, with the
`CI-testing` environment's secrets, before it merges to `main`. Spec: DSCI-150.

## How to use it

1. Open a PR from a branch in `tenstorrent/tt-metal` into `main`. It may change
   only files under `.github/`.
2. Comment `/ci-only add` on the PR. You must be the PR author.
3. The bot creates `ci-only/pr-<N>` at your PR's head commit as it was when you
   commented. If you are not in `CI-Editors`, the add waits until a
   `CI-Editors` member approves the run.
4. Test by dispatching workflows on that branch:
   `gh workflow run <workflow> --ref ci-only/pr-<N>`.
   Runs started by `pull_request` never get the environment or its secrets.
5. To test newer commits, push them to your PR and comment `/ci-only update`.
   The bot re-runs every check on the new head, including the `CI-Editors`
   approval if you need one, then moves `ci-only/pr-<N>` to it.

`ci-only/pr-<N>` has no PR of its own and is frozen: nobody, admins included,
can push to it, update it or delete it. Only the bot moves it, on
`/ci-only update`. Your PR branch is never frozen.

The branch is deleted when you run `/ci-only remove`. Otherwise a daily run
at 06:00 UTC deletes it, with no warning, once it was added 7 or more days ago,
or once your PR is closed or merged. So it can last up to a day past either.
`/ci-only update` does not restart the 7 days; `/ci-only remove` then
`/ci-only add` does. Merging follows the normal review.

## Commands

| Command | What it does |
| --- | --- |
| `/ci-only add` | Runs the entry checks, then creates `ci-only/pr-<N>` at your PR's head |
| `/ci-only update` | Runs the entry checks again, then moves the existing `ci-only/pr-<N>` to your PR's current head |
| `/ci-only remove` | Deletes `ci-only/pr-<N>` |

## Entry checks

| # | Check | If it fails |
| --- | --- | --- |
| 1 | The comment author is the PR author | Rejected |
| 2 | The PR is from this repository and targets `main` | Rejected |
| 3 | Every path changed since the merge-base is under `.github/` | Rejected |
| 4 | The PR author is in `CI-Editors` | Waits for a `CI-Editors` approval |

## How it works

- `.github/workflows/ci-only-entry.yaml` handles the `/ci-only` commands.
- `.github/workflows/ci-only-expiry.yaml` runs daily at 06:00 UTC. It deletes
  each branch that was added 7 or more days ago, whose PR is closed or merged,
  whose PR's own branch was deleted, or that has no state record.
- Both run only from `main`. The tenstorrent bot's token comes from Vault
  through the shared `tenstorrent/.github/actions/vault-secrets` action, and
  the Vault role issues it only to these two files on `main`.
- Each branch's state lives in an external store
  (`.github/scripts/ci-only/state.py`), never in PR comments.
- The whole feature is off unless the repository variable `CI_ONLY_ENABLED`
  is `true`.
