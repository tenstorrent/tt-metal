# Testing CI changes with CI-testing secrets (`/ci-only`)

Run a `.github/`-only PR on real CI with the `CI-testing` secrets before it merges (DSCI-150).

## Usage

1. Open a PR from a `tenstorrent/tt-metal` branch into `main` that changes only `.github/`.
2. Comment `/ci-only add`. The CI-jailor GitHub App snapshots your PR head into `ci-only/pr-<N>`; authors outside
   `ci-only-maintainers` wait for an approval from that team.
3. Run workflows on it: `gh workflow run <workflow> --ref ci-only/pr-<N>`.
4. For new commits, push and comment `/ci-only update`; the checks run again on the new head.
5. Comment `/ci-only remove` when done.

`ci-only/pr-<N>` is frozen: only CI-jailor can move or delete it. A daily run at 06:00 UTC deletes it 7 days after
the add (`update` does not reset this) or once the PR closes.

## Entry checks (on add and update)

| # | Check | If it fails |
| --- | --- | --- |
| 1 | The commenter is the PR author | Rejected |
| 2 | The PR is from this repository and targets `main` | Rejected |
| 3 | Every changed path is under `.github/` | Rejected |
| 4 | The PR author is in `ci-only-maintainers` | Waits for a `ci-only-maintainers` approval |

## Files

- `workflows/ci-only-entry.yaml`: the `/ci-only` commands.
- `workflows/ci-only-expiry.yaml`: the daily sweep. A branch's time added is its latest `branch_creation` by CI-jailor
  in the repository activity API; nothing else is stored.
- `scripts/ci-only/teardown.sh`: deletes a branch and its label.

Both workflows run only from `main`. They get CI-jailor's token from Vault for branch writes, and use `GITHUB_TOKEN`
for everything else. The commands are off until `CI_ONLY_ENABLED` is `true`.
