---
name: bringup-fork-op
description: Copy an op into the model's own fork folder ttnn/ttnn/bringup/<ns> (registered as ttnn.bringup.<ns>.<op>) when a model bring-up needs it changed or needs a bring-up op another model made, whether a feature or a bug fix. Covers checking INDEX.md (the model's own ops, other models' and legacy ops to copy), running fork_op.py from stock TTNN or --from a bring-up op, cleaning the copy, making the change behind an option, the changelog, the build and its usual errors, switching the model to the copy, and testing it. Use instead of ever editing an op under ttnn/cpp or another model's fork.
---

# Fork an op for a bring-up

A bring-up never edits an existing TTNN op, and never edits another model's fork. Every model has its own fork folder
`ttnn/ttnn/bringup/<ns>/`, where `<ns>` is its spec's `forks.namespace` (e.g. `ds41`). When a step needs an op to
behave differently (a missing feature, a precision option, a bug on this mesh shape), or needs a bring-up op another
model made, the op is copied into that folder and changed there. The copy registers as `ttnn.bringup.<ns>.<python
name>`, is made for and tested with this model only, and no other model calls it. Later, a person decides whether the
change is ported back to the original, and then deletes the fork.

An op enters the model's folder only as a copy, in one of three ways:
- forked from a stock TTNN op;
- copied from another model's folder, or from a legacy flat fork `ttnn/ttnn/bringup/<op>/`, to extend it;
- copied from there to use as-is.

The copy is cleaned to what the model uses (options, code paths, tests and cases other models needed go) and named
without model history: no `_<model>` and no `_v2` in folder, op or option names.

## 1. Look before you fork

Read `ttnn/ttnn/bringup/INDEX.md`: one section per model namespace, then the legacy flat forks, one entry per op with
the stock ops to consider it instead of.
- The op is in your model's section: call it (`ttnn.bringup.<ns>.<op>`, and `ttnn.bringup.<ns>.<Enum>` for its
  enums), read its `README.md` (what it does, options, measured, limits) and `CHANGELOG.md`, and extend it there if the
  change you need is not in it yet.
- The op is in another model's section or in the legacy list: it is a source to copy from, never to call or edit.
  Copy it with `fork_op.py --from` (section 2), then use or extend the copy.
- Otherwise fork the stock op (section 2).

Never copy the same op into your folder twice: one folder per op of the model.

## 2. Fork or copy

```
# from stock TTNN (a C++ op folder)
python ttnn/ttnn/bringup/fork_op.py <stock op folder> --model <ns> --task <task id>
# e.g. ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/dispatch

# from a bring-up op: a legacy flat fork, or another model's copy
python ttnn/ttnn/bringup/fork_op.py --from ttnn/ttnn/bringup/<op> --model <ns> --task <task id> [--name <op>] [--as-is]
python ttnn/ttnn/bringup/fork_op.py --from ttnn/ttnn/bringup/<other ns>/<op> --model <ns> --task <task id>
```

`--name` names the folder without model history (default: the source folder's name); a folder that is a Python package
(has an `__init__.py`) never takes its op's name, or the package would shadow `ttnn.bringup.<ns>.<op>`. `--as-is`
records that the copy is used unchanged. The script makes the copy a separate op of the model:
- Namespaces: the op's C++ namespace moves under `ttnn::operations::bringup::<ns>`. Every other namespace the copy
  declares (for example `ttnn::prim`, where device ops register their prim function) nests as `N::bringup::<ns>`; a
  bring-up source's `::bringup` (or `::bringup::<other ns>`) becomes `::bringup::<ns>`. Without this, the copies clash
  at link time.
- CMake: the target becomes `ttnn_op_bringup_<ns>_<folder>`, with alias `TTNN::Ops::Bringup::<Ns>::<Folder>`. Host
  `.cpp` files that a stock source had compiled from ttnn's central `sources.cmake` go into this target. When a stock
  source has no `CMakeLists.txt` of its own (a subfolder of a larger target, e.g. `transformer/sdpa` in
  `ttnn_op_transformer`), the script writes one.
- Paths: kernel paths, install destinations and the copy's `#include`s point at the copy; a relative include that
  leaves the source folder points at the same file from the new place.
- Python: the op binds under `ttnn.bringup.<ns>.`, registered in `<ns>/namespace_nanobind.cpp`; a Python op is listed
  in `<ns>/__init__.py` `PYTHON_OPS`. The op's own names in the copied code, tests and docs follow.
- The model's folder: with its first op the script creates `<ns>/__init__.py`, `<ns>/namespace_nanobind.cpp`,
  `<ns>/CMakeLists.txt`, the submodule in `bringup_nanobind.cpp` and the model's `INDEX.md` section.
- Records: it writes `CHANGELOG.md` and a `README.md` skeleton that record the origin (source path and SHA, and how
  the op entered), an `INDEX.md` entry in the model's section and, for a stock source, `tests/source.yaml`. Fill in
  all of them before you finish.

It prints every line still pointing outside the copy: a stock source's sibling ops, or another bring-up op (a legacy
fork's op, the shared `ttnn.bringup._contract` / `_testing` helpers). Shared stock dependencies stay. A call into
another bring-up op is copied too (another `--from`) or replaced; the shared helpers stay.

Then clean the copy: drop what the model does not use (options, branches, kernels, tests), and from a bring-up
source the other models' records it carried (`tests/cases.py` entries of other models, `tests/source_baseline.json`,
which you re-record).

## 2b. Carry the source op's tests (best-effort)

A fork must keep passing what its source op was tested on, not only the calls our models make. Otherwise a later model
with another shape or placement can hit a regression nobody saw. The source op's tests stay where they are: the fork
lists a selection in `tests/source.yaml` (fork_op.py writes the skeleton with the swap map), and
`testing/fork_source.py` runs them in place with the original op's name pointing at the fork. A copy of a bring-up op
brings the source's `tests/source.yaml` along, its swap map naming the copy: keep the entries that cover what the
model uses and re-record the baseline (step 5).

An op's tests are scattered and mostly mixed with other ops' (rms_norm's sit in 8+ places, mostly in files that also
test layernorm), so pick a reasonable set, not an exhaustive one:
1. Find the call sites: grep the source's Python name (e.g. `ttnn.rms_norm(`,
   `ttnn.experimental.deepseek_prefill.dispatch(`) and its thin wrappers (e.g. `TtDispatchModule`) under
   `tests/ttnn/unit_tests`, `tests/ttnn/nightly`, and the op's own model folder (e.g.
   `models/demos/deepseek_v3_d_p/tests/op_unit_tests`). The CI lists in `tests/pipeline_reorg/*.yaml` show which of them
   the sanity and nightly tiers run.
2. Keep op-level tests that run on this box. Take whole files that test only this op. From mixed files, take this op's
   cases with a `k:` filter (a parametrize id or a test name). Skip:
   - model tests (they need weights);
   - tests for meshes this box does not have (T3K, Galaxy);
   - tests that are already skipped (except where a conftest's hardware table skips cases this box can run: an
     entry's `unskip: "<skip reason text>"` drops those skips in both runs; say in `why:` why they run here, as
     `ttnn/ttnn/bringup/dispatch/tests/source.yaml` does);
   - look-alike ops with their own kernels.
3. Aim for minutes, not hours. A check (fork only, warm kernel cache) should take a few minutes; recording runs
   everything twice, cold the first time. Prefer breadth (layouts, placements, dtypes, program configs) over many
   shapes of one kind: the sanity-tier file and the nightly file of the op usually cover most of it. Note in `why:`
   what each entry covers. For reference, `ttnn.bringup.rms_norm` carries 4 entries (263 tests: the sanity-tier
   interleaved and sharded files, the nightly file, and the rms cases of the nightly ULP file). Recording took about
   6 minutes in all; a check takes about 1 minute.
   Give an entry whose tests open a mesh its `mesh: [rows, cols]` (otherwise the first `RxC` of its `k:` filter, else
   1x1): `fork_source` runs each entry with only the cards that form that mesh on the current box visible
   (`testing/cards.py`), so a selection recorded on one box runs on another. Do not write card ids anywhere.
4. Complete the `swap:` map. Every Python name the tests reach, including enum types they pass, points at the fork.
   If the tests also hand that enum to original ops, keep it and convert at the fork op instead: a swap value
   `{op: ttnn.bringup.<ns>.<op>, convert_enums: {ttnn.<Enum>: ttnn.bringup.<ns>.<Enum>}}` maps each original-enum argument to
   the fork enum's member of the same name (see `ttnn/ttnn/bringup/unified_routed_expert_ffn/tests/source.yaml`).
5. Record the baseline: `python -m models.demos.common.bringup.testing.fork_source --fork <ns>/<op> --record`. It runs the
   selection on the original op and on the fork, and writes `tests/source_baseline.json`. Everything runs in the
   foreground, so when the selection is long, record one entry at a time (`--record --entry N`; the results merge into
   the baseline). The swap also hands the fork the source op's golden function, because upstream tests take their
   reference from `ttnn.get_golden_function(<source op>)`. The two should agree right
   after forking. Every case the fork does not pass is a failure, also when the original fails it too (F198, owner
   2026-10-27): fix it, or, when the fork can never pass it by design (its change), filter it out of the entry's `k`
   with the reason in the manifest's comment. A selection that produces no results (a collection error) is a failure.
   Commit the manifest and the baseline.

The same applies to an AI-generated drop-in (a new op that replaces an existing one, such as `ttnn.bringup.rms_norm`
for `ttnn.rms_norm`): the replaced op's tests are its source tests.

## 3. Change it

Make the change in the model's copy only. Keep it as small as the need; the smaller the diff, the easier the port
back. Extending the copy must never change what the model already gets from it. Follow this recipe for every change
to an existing op of the model, whether it is a new feature, a new argument, a new output or a bug fix:

1. **Know the baseline; don't rerun it.** The fork's last known state is on record: the source tests in
   `tests/source_baseline.json`, and the model cases, which passed at their last O.1. Rerun a baseline before
   changing anything only if that record is missing or older than the fork's last change.
2. **Behind an option, default off.** The new behaviour is an argument or enum value whose default keeps today's
   behaviour, return type and program. When it is off, the program must be the one it was: the same kernels
   (e.g. new kernel code only behind a define that is absent when off), the same compile-time and runtime args, and
   the same circular buffers. If the option changes what the program compiles to, add it to the program-cache key
   (the op's `compute_program_hash` / attributes).
3. **Iterate on the minimum.** A kernel edit changes the kernel's compile hash, so every program using it recompiles,
   and a full suite would cost many minutes per iteration. While developing, run only:
   - a handful of targeted cases of the new setting (`-k`);
   - the case of the model that needs the change (`tests/test_*.py -k <model>`).
   Write the new tests (step 4) early, so that this loop exercises them. When they pass, run the model's own
   gate that uses the op (its component test, or the short ladder rung). The change is correct in the op and inside
   the model only once that passes.
4. **New tests for the new setting.** Put them in the fork's own tests (`tests/unit/` for an op-level feature). Check
   the new output against a torch reference, cover the shapes, layouts and placements you claim, test the refusals,
   and show once, by hand, that a test fails when the new output is corrupted. A model that starts calling the new
   setting then gets its case through task O.1 (skill `bringup-fork-tests`).
5. **Then the full regression, once, option off.** Only after step 3 passes:
   - the fork's unit suite (`tests/unit/`, if it has one);
   - the source-test check, `python -m models.demos.common.bringup.testing.fork_source --fork <ns>/<op>`;
   - the model's cases, `scripts/run_safe_pytest.sh --run-all ttnn/ttnn/bringup/<ns>/<op>/tests/test_*.py`.
   Every test must pass. A failing test is never accepted because it failed before (owner, 2026-10-27: "same
   failures as the baseline" let 12 crashing tests stand for 16 days): fix it, or stop and show the owner, who alone
   may waive it (`tests.fork_waivers`). List every skip with its reason in your report; a skip that is not "this
   box has too few chips" is a finding. `fork_source` fails on any test the fork does not pass. Where the fork has a
   program-level check (a parity or descriptor test), it must show the option-off program is unchanged. If step 5
   finds a failure, fix it, go back to step 3 for the fix, then repeat step 5. (Every fork's every test runs once more,
   strictly, at the end of the run: task F.1, `testing/fork_suite.py`.)
6. **Record it.** Add a `CHANGELOG.md` entry (below), and update the `README.md` and the `INDEX.md` entry.

A bug fix that has to change the default behaviour is the one exception to step 2. Say so in the changelog, and
rerun the model's cases in step 5.
- Kernels compile at run time, so kernel-only edits need no build. Host code (program factory, device operation,
  bindings) does.

Record the change in the fork's `CHANGELOG.md` under `## Changes`, one entry per change:

```
### <short title>
- What: the change, and the option that turns it on (default = previous behaviour).
- Why: the symptom it fixes or the feature it adds, with numbers if you measured any.
- Needed by: <model> <task>
- Files: <paths inside the fork>
```

Then the fork's `README.md` (the current contract; the changelog is the history), with these sections, which
`models/demos/common/bringup/testing/ops_lint.py` checks: `## What it does` (for a fork: only what it adds or fixes
over the stock op), `## Consider it instead of`, `## Options` (each with its default), `## Measured` (numbers with
box, shapes and the file they come from; "not measured" otherwise), `## Limits`, `## How to call`, `## Used by`. And
its `INDEX.md` entry in the model's section, one line plus the stock ops to consider it instead of:

```
- `ttnn.bringup.<ns>.<op>` (<ns>/<folder>): <what it does, one line>.
  Consider instead of: <stock op>, <stock op>. -> <ns>/<folder>/README.md
```

## 4. Build

Run `./build_metal.sh` from the repo root in the foreground, and fix any errors. An incremental build rebuilds only
the fork and relinks ttnn. If a build dies halfway, run it again before reading anything into the error.

| Error | Cause | Fix |
|---|---|---|
| `'ttnn/operations/...' file not found` | the target lost the source's `ttnn/cpp` include dir | `target_include_directories(<target> PRIVATE ${FixmeOpAPIDir})` (fork_op.py adds it) |
| `use of undeclared identifier 'ccl'` (or another sibling namespace) | an unqualified lookup relied on the source's namespace | the fork must stay inside `ttnn::operations`; qualify the name fully |
| `no member named 'ccl' in namespace '...::bringup'` (a shared sibling namespace) | the nesting rewrote `N::X` inside the fork's `namespace N {}` for a namespace the fork shares with the source (e.g. `ttnn::experimental::ccl`) | restore the original qualification by hand and note it in the CHANGELOG |
| `duplicate symbol` at link | the copy declares a namespace fork_op.py did not nest | nest it as `N::bringup` and qualify the references to its symbols |
| `no member named 'X' in namespace 'ttnn::prim'` (or another nested namespace) | a relative qualification (`prim::X`, `transformer::X` from a sibling namespace) that the nesting did not rewrite | add the `::bringup` (`prim::bringup::X`); a type the fork shares with a sibling op (e.g. `SDPAProgramConfig`) goes back to the source's namespace |
| `undefined symbol ... bringup::<op>` on `import ttnn` | a host `.cpp` is not in the fork's target | add it with `target_sources(<target> PRIVATE <file>)` |
| `type ... is already registered` (nanobind) on `import ttnn` | the copy binds a C++ type from outside the copy (a stock type) that its source also binds | bind it once: drop the copy's `nb::class_` / `nb::enum_` of that type and use the source's |

## 5. Use it from the model

- Call `ttnn.bringup.<ns>.<op>` where the model called the original (or the other model's op). Enums and constants the
  op binds are there too, for example `ttnn.bringup.<ns>.RoutedExpertActivation`. The originals' enums are different
  Python types; do not mix them.
- The model's code (`tt/`, `bringup/hooks.py`, its tests) names only `ttnn.bringup.<ns>.*` and stock ttnn: the
  orchestrator refuses a line that names another `ttnn.bringup.*` op, and a change to another model's fork folder or to
  a legacy flat fork (`testing/fork_scope.py`). `python -m models.demos.common.bringup.testing.fork_scope --spec
  <spec>` lists every such line in the model's code.
- If the model reached the op through a Python wrapper that hard-codes the original (e.g. `TtDispatchModule`), keep the
  wrapper for its setup, and call the fork directly with the wrapper's attributes (see `_dispatch` / `_combine` in
  `models/demos/mimo_v2_6_d_p/tt/experts.py`). Do not edit the wrapper.

## 6. Test

- Run the model's own gate: its accuracy must not change beyond what the change intends.
- Give the fork a test case for every call the model makes. That is the `bringup-fork-tests` skill
  (`models/demos/common/bringup/skill/bringup-fork-tests/SKILL.md`), with random inputs.
- Run the op's whole test folder, not only your cases: `scripts/run_safe_pytest.sh --run-all
  ttnn/ttnn/bringup/<ns>/<op>/tests`. When you extended an existing op of the model, this is step 5 of the recipe in
  section 3: run it once, after the targeted tests and the model's gate pass, not after every edit.

## 7. For the reviewer

`git diff -w --no-index <source folder> ttnn/ttnn/bringup/<ns>/<op>` shows everything. That is the mechanical
renames, plus whitespace from the repo's formatters, plus the cleaning and the real changes. To see only those, copy
the unchanged source again under a scratch name (`--name <op>_chk`), diff the two, then delete the scratch copy and
restore `INDEX.md` and `<ns>/namespace_nanobind.cpp` (and `<ns>/__init__.py` for a Python op).
