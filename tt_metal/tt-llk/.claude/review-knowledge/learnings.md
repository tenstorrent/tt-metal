# Accumulated Review Learnings

Append-only record of decisions reached during review discussions: things the
team has explicitly accepted, conventions confirmed, or false-positive patterns
to stop flagging. The bot reads this on every review and should respect it over
its priors. New entries are added (with human approval) at the end. A later entry
overrides an earlier one; mark the earlier one "Superseded by" and do not apply it.

Format per entry:

```
## <short title>
Context: <PR / situation>
Decision: <what was agreed>
Apply: <how future reviews should change>
```

<!-- entries below this line -->

## Move away from "unset"/"revert"/"uninit" flag-based APIs
Context: Recurring maintainer direction across the API-cleanup effort (e.g.
tenstorrent/tt-llk#412).
Decision: The team is removing APIs that take an "unset"/"revert" flag or do an
implicit `uninit`; they cause confusion and debug failures.
Apply: Flag *new* APIs that add such a flag or an end-of-call cleanup; suggest the
clean-state-on-entry contract instead. Don't demand it be ripped out of existing
code in an unrelated PR.

## Breaking changes need the metal counterpart ready first
**Superseded by "Breaking changes: the metal side goes in the same PR" below. Do not apply.**
Context: Near-templated maintainer comment across many PRs (e.g.
tenstorrent/tt-llk#469, tenstorrent/tt-llk#592, tenstorrent/tt-llk#925).
Decision: A signature / parameter-order / default-contract / golden-PCC change
that breaks tt-metal must have the metal-side PR prepared and tested before the
LLK PR merges, follow `CONTRIBUTING.md` breaking-changes guide, and be labelled.
Apply: When a diff is a breaking change, flag it as `propagation` and ask whether
the metal counterpart is ready — phrase as the standard heads-up, not a blocker
on the code itself.

## Quasar files are gated on regressions
**Superseded by "Quasar files are no longer frozen" below. Do not apply.**
Context: Maintainers repeatedly (tenstorrent/tt-llk#605, tenstorrent/tt-llk#614):
"do not modify quasar files while we still do not have regressions for it."
Decision: QSR kernels must not be changed until proper test coverage exists.
Apply: Flag QSR file changes that lack accompanying tests/regressions.

## AI-generated doxygen is acceptable
Context: A maintainer on tenstorrent/tt-llk#1180 — "please add doxygen
comments... it can be claude generated."
Decision: Doxygen on every LLK API is required, but it being AI-generated is fine
as long as it follows the tag policy.
Apply: Flag *missing* doxygen on new/changed LLK APIs; never flag doxygen merely
for being machine-generated.

## Breaking changes: the metal side goes in the same PR
Context: Replaces the entry "Breaking changes need the metal counterpart
ready first". tt-llk now lives in the tt-metal tree.
Decision: There is no separate metal-side PR; the metal adaptation belongs in the PR
that breaks the contract.
Apply: Flag a breaking change as `propagation` and ask whether the metal side in the
same PR is adapted and tested.

## Quasar files are no longer frozen
Context: Replaces the entry "Quasar files are gated on regressions". Quasar
now has regression tests that the PR and merge gates run on ttsim.
Decision: QSR files may be changed.
Apply: Flag only QSR changes that no test exercises.
