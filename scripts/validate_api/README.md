# Metalium API review policy and automation

The objective is to enforce routine API rules automatically and leave API owners
with explicit design, compatibility, and exception decisions. This policy covers
the host API under `tt_metal/api/`; it does not extend stability guarantees to
TTNN or device kernel APIs.

## Stability boundaries

Header locations below are relative to `tt_metal/api/`.

| Header location | Audience | Allowed API dependencies |
| --- | --- | --- |
| `tt-metalium/`, excluding `experimental/` and `legacy/` | Stable public API | Stable |
| `tt-metalium/<component>/legacy/` | A replacement exists in the stable API; retained for existing callers | Stable, legacy |
| `tt-metalium/experimental/` | External users accepting change | Stable, experimental |
| `internal/` | Tenstorrent components only | Stable, experimental, internal, legacy |

Internal headers belong in `tt_metal/api/internal/`, never `tt_metal/api/tt-metalium/internal/`.
See the [internal API README](../../tt_metal/api/internal/README.md) for the
difference between internal infrastructure and experimental functionality
intended for productization.

The boundary applies to transitive dependencies and exposed types as well as
direct includes. Moving an include into a helper header or replacing it with a
forward declaration must not expose a less stable type through a public
signature, alias, or base class. Private opaque implementation types and the
approved experimental free-function/friend pattern remain permitted.

## Checks implemented today

Run from the repository root:

```sh
python3 scripts/validate_api/validate_api.py tt_metal/api
uv run --no-project --with-requirements scripts/validate_api/test_check_deprecations.py \
    python -m unittest discover -s scripts/validate_api -p 'test_*.py'
```

The test command uses uv because the deprecation checker's tests need the pinned
dependencies declared inline in `test_check_deprecations.py`; see
[Deprecation checker](#deprecation-checker).

The `validate-metalium-api` pre-commit hook runs this command when a commit
touches `tt_metal/api/` or `scripts/validate_api/`, including a deletion.
Pre-commit does not report deleted paths, so the hook starts on every commit
and the script checks the diff itself before scanning. The `all-static-checks.yaml`
workflow runs on PR updates and merge groups. Checker failures fail its
`Run Pre-commit Hooks` job. The checker tests also run through pre-commit when
files under `scripts/validate_api/` change.

The shared parser checks includes in C++ sources and headers for angle-bracket
spelling, approved standard headers and prefixes, banned heavyweight headers,
and the frozen UMD header allowlist. Unused allowed prefixes are also reported.
The legacy include-style skip list remains unchanged; it does not exempt headers
from the new guard and stability-boundary checks.

For all `.h`, `.hpp`, `.hh`, and `.hxx` files under `tt_metal/api/`, it also checks:

- Unconditional `#pragma once` before declarations and other directives.
- Direct literal includes that violate the table above.
- Headers or includes using the incorrect `tt-metalium/internal/` location.
- Nonliteral includes whose API tier cannot be checked lexically.

Comments and raw string contents do not count as directives. Continued lines,
quoted relative includes, and normalized paths are handled. Quoted paths are
resolved for boundary diagnostics even though include-style validation rejects
them. Every conditional branch is checked, regardless of the current host
architecture.

**Coverage limit:** this first checker does not invoke the C++ preprocessor or
walk a transitive include graph. It recognizes API-root and quoted relative
includes even when the target is absent. Existing targets take precedence in
include-search order; otherwise quoted paths are source-relative, except the
canonical `tt-metalium/` and `internal/` API-root spellings.
It cannot classify custom compiler include roots or
dependencies hidden in external/helper headers. It does not prove source or
binary compatibility. Compiler-based analysis is follow-up work.

### Existing include exceptions

`scripts/validate_api/header_hygiene_exceptions.json` records the five existing
forbidden include edges at initial adoption. Each entry names an exact source
and target, an owner, a reason, and a removal condition. The checker rejects
wildcards, duplicates, malformed entries, and stale exceptions. Remove an entry
in the same PR that repairs its include or removes its source header.

These entries preserve existing behavior during cleanup; they do not approve
new API exposure. Adding or changing an exception requires API-owner review,
enforced through CODEOWNERS on `scripts/validate_api/`. Do not add exceptions just
to make CI pass. Existing indirect exposure through an excepted edge still needs
review until transitive analysis is implemented.

## Same-PR deprecation requirements

The PR introducing a deprecation must add the replacement, migrate every
production usage in this repository, and annotate the old interface with a
removal notice and specific migration instructions. Do not add new usages of
already-deprecated interfaces.

Compatibility tests intentionally exercising the old interface and necessary
compatibility-shim implementation may have narrowly scoped exceptions and
warning suppressions. Broad suppression of deprecation warnings is not a
substitute for migrating callers.

Preserve the old interface for downstream consumers for at least four weeks
after the deprecation PR merges to `main`, and honor any longer promised
deadline. Remove it in a separate PR. Extend `.github/deprecations.json` and its
reaper as automated symbol-level validation is added. The lexical hygiene check
does not enforce these requirements; the deprecation checker below enforces the
parts about adding, deprecating, and removing interfaces that local git history
can prove. Migrating callers and avoiding new usages remain review
responsibilities: name matching cannot tell a deprecated symbol from its
namesakes without full overload and type resolution.

## Deprecation checker

`check_deprecations.py` compares two snapshots of the repository against the
Metalium policy above and the TTNN Python policy in
`.github/instructions/ttnn-python-deprecation.instructions.md`. It is offline and
self-contained: it parses with tree-sitter, exchanges Pydantic models between its
stages, and declares pinned dependencies inline (PEP 723), so uv runs it without
any environment setup:

```sh
uv run scripts/validate_api/check_deprecations.py                     # staged changes
uv run scripts/validate_api/check_deprecations.py --target-commit HEAD
uv run scripts/validate_api/check_deprecations.py --source-commit origin/main --target-commit HEAD \
    --output-format json --report-path /tmp/report.json
```

The `check-api-deprecations` pre-commit hook runs it on every commit. It reads
the diff itself, so deleted files count, and it exits immediately when no
changed path is a monitored API file, `.github/deprecations.json`, or
`pytest.ini`.

### Configuration

| Setting | Default | Meaning |
| --- | --- | --- |
| `--source-commit` | see below | Base commit. Alone, it is compared with `HEAD`. |
| `--target-commit` | see below | Proposed commit. Alone, it is compared with its first parent. |
| `--mainline-ref` | `origin/main` | Ref whose first-parent history dates deprecations. Never fetched. |
| `--clock` | target committer time; now when staged | Evaluation time for age checks. A value without a timezone is UTC. |
| `--evidence-path` | none | JSON with authoritative PR-merge and PyPI-upload times. |
| `--output-format` | `text` | `text` or `json` on standard output. |
| `--report-path` | none | Also write the JSON report to this file. |
| `--history` / `--no-history` | on | Walk git history for removed deprecated interfaces. |
| `--always-run` | off | Check even when no changed path can affect the result. |
| `--repo` | `.` | Any path inside the work tree. |

Precedence, highest first: command-line flags, then `CHECK_DEPRECATIONS_*`
environment variables (for example `CHECK_DEPRECATIONS_TARGET_COMMIT`), then
pre-commit's `PRE_COMMIT_FROM_REF`/`PRE_COMMIT_TO_REF` (used only when neither
commit is set), then the defaults. With no commit set, the checker compares
`HEAD` with the staged index; unstaged working-tree edits are ignored, and
unresolved merge entries are an execution failure. The exact endpoints are
compared, never a merge base.

Committed endpoints are materialized as detached, checker-owned temporary
worktrees that check out only the files the check reads. They are removed on
exit, including after failures, and the repository configuration is not
modified. Git runs with hooks, LFS smudging, prompts, and non-file transports
disabled, so a missing object fails instead of being fetched.

Evidence file format (`version` must be 1):

```json
{
  "version": 1,
  "pr_merges": [{"pr": 12345, "merged_at": "2026-01-01T12:00:00Z", "merge_commit": "optional sha"}],
  "pypi_uploads": [{"release": "0.84.0", "uploaded_at": "2026-02-01T12:00:00Z", "commit": "optional sha"}]
}
```

### Outcomes and exit codes

Each finding is **blocking** or **unverified**. A finding blocks only when the
inputs prove the violation, such as a stable symbol removed with no deprecation
in its history, or a removal earlier than even the deprecating commit's author
time plus four weeks. Everything the checker cannot prove offline is
unverified and carries its limitations: merge times, PyPI upload times, export
resolution, overload resolution, and file moves it could not search. Commit and
tag dates never stand in for PR-merge or upload times. Evidence dated after the
clock is ignored.

The exit code is 0 when there are no blocking findings (unverified findings may
remain), 1 when at least one finding blocks, and 2 on an execution failure such
as an absent ref, a missing blob, or invalid settings. The JSON report contains
the compared endpoints, the clock, each finding with its timeline, evidence and
limitations, any failures, and statistics. Rule descriptions are in `RULES` in
the script. Diagnostic IDs are deterministic, so reports can be diffed and
handed to an LLM for triage.

### Coverage

- **Metalium** (`tt_metal/api/**` headers): removal of stable or legacy
  symbols, overloads, enumerators, and members; removal before the deprecation
  window or a promised date ("will be removed after YYYY-MM-DD"); overloads for
  which no remaining overload accepts the old argument count; tier downgrades;
  specialization or constraint identity changes; and `[[deprecated]]` messages
  without a removal notice or migration instruction.
- **TTNN Python** (`ttnn/ttnn/**.py`, nanobind registrations, package
  re-exports): removal of public names and keyword arguments, deprecation
  windows (four weeks after merge and a final release on PyPI, or the
  manifest's longer `grace`), `warn_deprecated` argument contracts, ordering
  and `try` placement, hand-written `warnings.warn`, `PyErr_WarnEx`, and log-only
  deprecations, the docstring `.. deprecated::` note and its version for every
  new runtime warning, manifest entries and fields, `-Wdeprecated-declarations`
  suppressions in bindings, and `pytest.ini` turning `FutureWarning` into
  errors.
- **Not covered:** uses of deprecated interfaces. The checker reports neither
  callers left unmigrated by a deprecation nor new calls to deprecated
  interfaces, and it does not check that a binding's C++ counterpart is
  deprecated too.
- **History:** the start of an uninterrupted deprecation is found by blame,
  then verified by parsing the parent commit; the walk continues while the
  parent already had the deprecation, including across files and through
  `warnings.warn`-to-helper migrations. Reverts restart the clock. A message
  reword does not.

Symbol identity is a qualified name plus specialization and constraint
arguments: `template <Concept T> struct S` is `S[Concept]`, `template <> struct
S<int>` is `S[int]`, and `template <typename T> struct Y` is `Y`. Partial
specializations are treated like full ones. Overloads share an identity and are
distinguished by parameter types and qualifiers.

### Limitations

The checker is lexical and syntactic. It does not run the preprocessor, so every
`#if` alternative is parsed and recorded. It does not resolve overloads,
implicit conversions, ADL, or using-directives, and it does not prove ABI
compatibility. Files that tree-sitter cannot parse completely downgrade
removals in them to unverified (`check.parse-incomplete` when added lines are
affected). Python exports are resolved only for static `from … import …` in
package `__init__` files and `register_python_operation`/`bind_function`
names; dynamic exports remain unresolved. Whole-header deprecations
(`#warning`, `DEPRECATED-FORWARDING-HEADER`) are not tracked, so deleting a
deprecated forwarding header is not checked against its window. Local tags may
be stale, and without an evidence file, windows that have probably elapsed stay
unverified.

### Evaluation

Behaviour on real history is measured by running the checker on the 15 latest
first-parent `origin/main` commits plus 15 commits drawn with a recorded seed
from the preceding three calendar months, one `--target-commit` run per commit.
The raw JSON reports, commit SHAs, checker version, clock, and durations are kept
outside the repository. A separate reviewer adjudicates every finding as a true
or false positive and samples clean commits for missed violations. Fixes for
checker errors gain regression tests, and the same cohort is rerun. Precision is
TP / (TP + FP); the false-discovery rate is FP / (TP + FP).

## Next automation increments

1. **Compiler-based hygiene:** resolved transitive include chains; exposed-type
   boundaries; standalone consumer compilation for each public header; global
   namespace pollution; and implementation placement. Ordinary runtime bodies
   belong in source files. Allow defaulted/deleted functions, trivial accessors,
   small forwarding wrappers, and definitions required for templates or constant
   evaluation. `inline` alone is not a reason to keep implementation in a header.
   Preserve deprecated global aliases until their compatibility window expires.
2. **Compatibility and deprecation:** compare compiler-derived API inventories
   for the base and proposed merge result; compile unchanged consumer fixtures;
   resolve usages of exact deprecated symbols/overloads; verify the introducing
   PR and merge time; and enforce same-PR migration and separate-PR removal.
   Report unsupported configurations explicitly. Define the ABI and supported
   release contract before adding binary-compatibility enforcement.
3. **AI-assisted resolution:** feed deterministic findings, implementation
   changes, tests, and approval evidence into an API skill that prepares fixes,
   migrations, documentation, and cleanup proposals. Produce one report with
   verified violations and specific unresolved decisions. AI cannot waive a
   deterministic failure or substitute for Runtime graduation/design approval.
4. **Selective specialist review:** validate against historical PRs and seeded
   violations, measuring missed breaks, false positives, and reviewer time.
   Change ownership/routing only after the checks demonstrate adequate coverage.
   A successful hygiene check alone does not establish that a PR needs no API
   specialist review.
