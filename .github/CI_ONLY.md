# Testing CI changes with CI-testing secrets (`/ci-only`)

Run a `.github/`-only PR on real CI with the `CI-testing` secrets before it merges (DSCI-150).

## Usage

1. Open a PR from a `tenstorrent/tt-metal` branch into `main` that changes only `.github/`.
2. Comment `/ci-only add`. The bot snapshots your PR head into `ci-only/pr-<N>`; non-`CI-Editors` wait for a
   `CI-Editors` approval.
3. Run workflows on it: `gh workflow run <workflow> --ref ci-only/pr-<N>`.
4. For new commits, push and comment `/ci-only update`; the checks run again on the new head.
5. Comment `/ci-only remove` when done.

`ci-only/pr-<N>` is frozen: only the bot can move or delete it. A daily run at 06:00 UTC deletes it 7 days after
the add (`update` does not reset this) or once the PR closes.

## Entry checks (on add and update)

| # | Check | If it fails |
| --- | --- | --- |
| 1 | The commenter is the PR author | Rejected |
| 2 | The PR is from this repository and targets `main` | Rejected |
| 3 | Every changed path is under `.github/` | Rejected |
| 4 | The PR author is in `CI-Editors` | Waits for a `CI-Editors` approval |

## Files

- `workflows/ci-only-entry.yaml`: the `/ci-only` commands.
- `workflows/ci-only-expiry.yaml`: the daily sweep.
- `scripts/ci-only/`: the state store client and teardown.

Both workflows run only from `main` and get the bot token from Vault. The commands are off until `CI_ONLY_ENABLED`
is `true`.
