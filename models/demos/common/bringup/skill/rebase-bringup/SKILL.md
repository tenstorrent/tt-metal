---
name: rebase-bringup
description: Rebase the model bring-up branch (dnijemcevic/model_bringup) onto a new llk_helper_library, and bring everything that rides on it along - each model's fork folder (ttnn.bringup.<ns>) synced to its sources for that model only, the forks ported to changed APIs, the fork tests and baselines, every model on this box re-verified, the knowledge files re-checked for staleness - then publish with a backup. Use when asked to rebase or update the bring-up branch, or to sync a model's forks.
---

# Rebase the bring-up branch

The branch carries model bring-ups (`models/demos/<model>`), the framework (`models/demos/common/bringup`) and the
forked ops (`ttnn/ttnn/bringup`). A rebase moves all of it onto a new base; the forks then lag their sources, some
forks stop building, tests key on changed signatures, and knowledge entries go stale. Do the steps in order. Nothing is
pushed until step 9, and the owner decides every policy question (marked **owner**).

Throughout: `G="git -c gc.auto=0 -c maintenance.auto=false"`; long jobs (rebase, build, device runs) in tmux with a
log, watched; device runs only through `scripts/run_safe_pytest.sh`; never run two device jobs at once.

## 0. Know which tree
Several clones of tt-metal may sit side by side, each with its own `.git`: a push from one does not update another's
`origin/*` refs (`git status` there says "up to date" until a fetch). Confirm with the owner which clone holds the
branch, `git fetch` it, and check that no agent session is working in it.

## 1. Baseline (before touching anything)
- Old base: `$G merge-base <branch> <old llk_helper_library>`; new base: the target (`origin/llk_helper_library`).
- Build the branch as it is and measure one model's full set (step 7's recipe) into a scratch results dir: committed
  `results/*.json` may predate earlier rebases, so they are only a coarse reference.
- Every fork's every test, strictly: `python -m models.demos.common.bringup.testing.fork_suite` (F199: unit suites
  with their perf files, every model's cases, the original ops' tests; every test counted, every skip with its
  reason; about an hour on a 2x2). Show the owner the full list of failures and skips before rebasing. A failure is
  not "known" because it is in this list: each one is fixed (before or after the rebase, the owner's call) or waived
  by the owner (`tests.fork_waivers` in the model spec, reported WAIVED).

## 2. Rebase
- Partial clone (`remote.origin.partialclonefilter` set): prefetch the blobs once, or every commit fetches on its own
  (measured 7 vs 280 commits/min):
  `$G rev-list --objects --missing=print <old base>..<branch> | grep '^?' | cut -c2- | $G -c fetch.negotiationAlgorithm=noop fetch origin --no-tags --no-write-fetch-head --recurse-submodules=no --filter=blob:none --stdin`
- Before rebasing, list the branch's carried changes: commits that edit code outside the bring-up folders
  (`$G log --format='%h %an %s' <old base>..<branch> -- ttnn tt_metal tests ':!ttnn/ttnn/bringup'`). Each is one of:
  a cherry-pick of a PR merged in main (the new base may already have it), a cherry-pick of an open upstream PR, or a
  fix of our own headed for main (the owner accepts these as direct edits). Note each one's PR and whether the new
  base contains it (`$G log --grep='#<PR>' <new base>`; a patch-id match drops it on its own).
- `$G rebase --onto <new base> <old base>` in tmux (in a scratch worktree if the main tree is busy building or
  testing). Conflict policy under `ttnn/cpp/ttnn/operations` (and `tt_metal/`):
  - in a commit that edited an original op and a later branch commit restored it (the history before the ops were
    forked): take the new base's side (`checkout --ours`);
  - in a carried change: if the new base already contains it, take the new base's side; if not, keep the carried
    change re-applied on the new base's code, and list it for the owner (it changed under us and needs a re-check).
  Any other conflict: stop and show the owner.
- Verify: branch-owned paths (`git diff --name-only <old base> <old branch>`) equal the old branch except files both
  sides changed; every other path equals the new base; under `ttnn/cpp/ttnn/operations` and `tt_metal/` the only
  differences from the new base are the carried changes the new base does not have; for the files both sides changed,
  the branch's diff carried over unchanged.

## 3. Sync the forks to their sources
Which forks sync (F336):
- **Model folders** `ttnn/ttnn/bringup/<ns>/` (a model spec's `forks: {namespace: <ns>}`, F327): each op there is that
  model's own copy, called by that model only. Its README.md / CHANGELOG.md `Origin:` line names the source it was
  copied from (stock TTNN, a legacy flat fork or another model's copy) and the SHA. A copy is synced only for its own
  model: when the model needs what the source changed, or the new base breaks the copy, the **owner** decides per
  model; it is then re-verified with that model's tests (step 7) only. Another model's copy of the same source is that
  model's business, never synced alongside.
- **Legacy flat forks** `ttnn/ttnn/bringup/<op>/` (no namespace): stay as they are. No upstream sync; only what the new
  base breaks is ported (step 4) so the models that still call them build and pass.

To sync one model copy:
1. Its effective base: the source at the copy's origin SHA (or its last "Upstream sync" entry), minus the commits that
   sync skipped (listed in the CHANGELOG). **owner**: full sync (take everything upstream did; new options default
   off, upstream bug fixes change behaviour) or selective (build-required + fixes only).
2. Mechanical copies with `ttnn/ttnn/bringup/fork_op.py --model <ns>` in a scratch clone/worktree: the source at the base
   (with the skipped commits reverted: `git diff <c>^ <c> -- <src> | git apply -R`) and at the new base, same `--name`.
3. 3-way merge per file into the copy: `git merge-file -L fork -L base -L upstream <copy file> <base copy> <new copy>`;
   files new upstream are copied in. Conflicts are usually API-shaped: re-apply the copy's change on upstream's code.
4. After merging, grep the copy for spellings fixed by hand that upstream's new code reintroduces (shared types back in
   the source namespace, `prim::bringup::`, double `bringup::bringup`, the source's `ttnn.bringup.` prefix instead of
   `ttnn.bringup.<ns>.`) and fix them.
5. CHANGELOG entry ("Upstream sync to source @ <sha>": what was taken, conflicts and how, behaviour change) and the
   model's INDEX.md entry.

## 4. Build and port the forks without a source
`./build_metal.sh`; for the full error list at once: `ninja -C build_Release -k 0`. Forks generated by op-gen (no
source) break on API changes in the base (removed aliases, a replaced helper). Port them, C++ factory and Python
parity builder alike, with the same topology / semaphore ids where possible; the parity test
(`tests/unit/test_*cpp_parity*`) must pass. Record each port in the fork's CHANGELOG.

## 5. Fork tests
- `python -m models.demos.common.bringup.testing.fork_suite` (step 1's run, after the rebase): every fork's unit
  suite (perf files included), model cases and original-op tests. Fix tests that read old internals (wire layouts,
  removed fields). Done when it reports fork_suite_failed == 0; a failure is never accepted because step 1 had it
  too (owner, 2026-10-27), only fixed or owner-waived. Compare its skips with step 1's: a new skip is a finding.
  F256: a test for another box's mesh is skipped ("box: needs mesh RxC (this box RxC)", fork_suite_skipped_box),
  never run; those are the other boxes' to run.
- Call signatures (`sig`) in `tests/cases.py` and the models' `results/fork_calls.json` change when a shared config
  type gains fields or the models' tensors change placement. Re-key them, and check the new signatures against a fresh
  capture of a model on this box, never only by recomputing.
- Re-record the source-test baselines: `python -m models.demos.common.bringup.testing.fork_source --fork <f> --record`;
  explain count changes (upstream pruned or added tests). Any case the fork does not pass is a failure to fix (or to
  filter out of the entry's `k` with the reason, when the fork can never pass it by design), whatever the original
  does.

## 6. Commit
One commit per concern (fork syncs; API ports; test updates; baselines), formatted (`pre-commit run --files ...` until
clean), with the attribution lines.

## 7. Verify every model of this box
Also after a pull that brings new carried changes (an LLK or a shared op change reaches every model that runs it).
Per model (`models/demos/<model>/bringup/spec.yaml` box = this box), with `BRINGUP_SPEC`, `BRINGUP_RESULTS_DIR=<scratch>`
and `BRINGUP_TASK=<task>` set: each ladder rung (`BRINGUP_RUNG=<rung> scripts/run_safe_pytest.sh --run-all
models/demos/common/bringup/tests/test_ladder.py`), the contract test (`tests/test_contract.py`), and the fork-call
capture + coverage (`BRINGUP_CAPTURE_FORKS=<scratch>/fork_calls.json BRINGUP_RUNG=last ... -p
models.demos.common.bringup.testing.fork_capture`, then `python -m models.demos.common.bringup.testing.fork_cases
--capture <scratch>/fork_calls.json` with `--run-tests` once). Every gated metric within its recorded limit; list
each metric's move vs step 1's baseline (or the committed final `X.3.json` / `K.1.json`, noting their date) as a
fraction of its margin; investigate moves over a quarter of the margin; never require identical bits (owner: identity
with an older device path is never a criterion). Models whose mesh this box cannot open are listed as not verified.

## 8. Knowledge staleness
Follow `staleness.md` (in this folder): list the entries whose code changed, verify, fix or remove them, report.
Commit the result separately after the owner has read the report.

## 9. Publish
- Push a backup of the old remote tip first: `$G push origin <old tip sha>:refs/heads/<branch>_backup`.
- Then `$G push --force-with-lease=<branch>:<old tip sha> origin HEAD:refs/heads/<branch>`.
- Tell the owners of branches forked from the old tip: `git rebase --onto origin/<branch> origin/<branch>_backup`.
- Other clones of the repo on the box: `git fetch`, `git reset --hard origin/<branch>` (after checking they hold no
  unpushed work), submodules, rebuild.
