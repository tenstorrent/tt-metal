# Testing CI changes with CI-testing secrets (`/ci-test`)

Run a `.github/`-only PR on real CI with the `CI-testing` secrets before it merges (DSCI-150).

## Usage

1. Open a PR from a `tenstorrent/tt-metal` branch into `main` that changes only `.github/`. The branch name may only
   use letters, digits, `.`, `_`, `/` and `-`.
2. Comment `/ci-test add`. The CI-jailor GitHub App snapshots your PR head into `ci-only/<branch>`, where `<branch>`
   is your PR's branch name. You must be in `ci-only-maintainers`, which org owners manage.
3. The add is a push to `ci-only/<branch>`, so every workflow whose `push` trigger matches `ci-only/**` runs. Triggers
   are read from the snapshot, so your PR can add `ci-only/**` to `on.push.branches` of the workflow it tests. Run
   others with `gh workflow run <workflow> --ref ci-only/<branch>`.
4. For new commits, push and comment `/ci-test update`; the checks run again on the new head, the branch moves to it
   and push-triggered workflows run again. If the head hasn't changed, nothing moves or runs.
5. Comment `/ci-test remove` when done.

`ci-only/<branch>` is frozen: only CI-jailor can move or delete it. A daily run at 06:00 UTC deletes it 7 days after
the add (`update` does not reset this), or once there is no open PR from `<branch>` into `main` (closed, or the branch
deleted or renamed).

## Entry checks (on add and update)

| # | Check | If it fails |
| --- | --- | --- |
| 1 | The commenter is the PR author | Rejected |
| 2 | The PR is open, from this repository and targets `main` (also checked on remove) | Rejected |
| 3 | Every changed path is under `.github/` | Rejected |
| 4 | The PR author is in `ci-only-maintainers` | Rejected |

## Files

- `workflows/ci-only-manage.yaml`: the `/ci-test` commands.
- `workflows/ci-only-expiry.yaml`: the daily sweep. A branch's time added is its latest `branch_creation` by CI-jailor
  in the repository activity API; nothing else is stored.
- `scripts/ci-only/teardown.sh`: deletes a branch and comments the reason on its PR.

Both workflows run only from `main`. They get CI-jailor's token from Vault for branch writes, and use `GITHUB_TOKEN`
for everything else. Commands fail until CI-jailor, its Vault role and the ruleset are in place.
