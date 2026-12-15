#!/usr/bin/env bash
set -euo pipefail
shopt -s extglob

# Determine the merge-base between main and the current branch
MERGE_BASE=$(git merge-base origin/main HEAD)

# Get the list of files changed since the merge-base, ignoring changes on main
CHANGED_FILES=$(git diff --name-only --diff-filter=ACMRT "${MERGE_BASE}..HEAD")

# TEST ONLY, not for main: replace the list of changed files.
if [[ -n "${CHANGED_FILES_OVERRIDE:-}" ]]; then
    CHANGED_FILES="$CHANGED_FILES_OVERRIDE"
elif [[ -f .github/changed-files-override.txt ]]; then
    CHANGED_FILES=$(cat .github/changed-files-override.txt)
fi
echo "CHANGED_FILES used:"; echo "$CHANGED_FILES"

# Check for specific file patterns
CMAKE_CHANGED=false
CLANG_TIDY_CONFIG_CHANGED=false
TTMETALIUM_CHANGED=false
TTNN_CHANGED=false
TTMETALIUM_TESTS_CHANGED=false
TTNN_TESTS_CHANGED=false
TTMETALIUM_OR_TTNN_TESTS_CHANGED=false
TTTRAIN_CHANGED=false
TOOLS_CHANGED=false
ANY_CODE_CHANGED=false
DOCS_CHANGED=false
MODEL_CHARTS_CHANGED=false
MODELS_CHANGED=false
BUILD_WORKFLOWS_CHANGED=false
LLK_WORMHOLE_CHANGED=false
LLK_BLACKHOLE_CHANGED=false
LLK_COMMON_CHANGED=false
LLK_SFPI_CHANGED=false
LLK_QUASAR_CHANGED=false
LLK_TESTS_CHANGED=false
LLK_UNIT_TESTS_CHANGED=false
LLK_PERF_CHANGED=false
LLK_HARDWARE_FREE_CHANGED=false
LLK_CI_CHANGED=false
TTSIM_CI_CHANGED=false
WORKFLOWS_CHANGED=false


while IFS= read -r FILE; do
    case "$FILE" in
        # tt-train's specific patterns - must come before the generic CMake catch-all.
        tt-train/*(*/)CMakeLists.txt|tt-train/*(*/)*.@(cmake|cmake.in)|cmake/packaging.cmake)
            CMAKE_CHANGED=true
            TTTRAIN_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        CMakeLists.txt|**/CMakeLists.txt|**/*.cmake|*.cmake.in|**/*.cmake.in|CMakePresets.json)
            CMAKE_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        tt_metal/sfpi-info.sh|tt_metal/sfpi-version)
            # Read in by a cmake file; also pins the SFPI compiler used to build LLK
            # device kernels, so any change must re-run LLK tests on all archs.
            CMAKE_CHANGED=true
            LLK_SFPI_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        tt_metal/ttsim-version)
            # Pins the ttsim release that fetch-ttsim downloads for every sim_* SKU. An
            # incompatible simulator build breaks the ttsim pipelines and nothing else, so
            # this gets its own flag rather than the blanket ANY_CODE_CHANGED fanout.
            # The Quasar LLK PR gate subscribes to the same flag.
            TTSIM_CI_CHANGED=true
            ;;
        tests/pipeline_reorg/ttsim_merge_gate_tests.yaml|tests/pipeline_reorg/ttsim_sanity_tests.yaml|tests/pipeline_reorg/ttsim_unit_tests.yaml|tests/pipeline_reorg/ttsim-skip-list.yaml)
            # ttsim test matrices and the skip list. These are maintained independently of
            # the code they run, so a PR that only tunes them must still validate itself.
            TTSIM_CI_CHANGED=true
            ;;
        # The ttsim actions and the ttsim-*-impl.yaml workflows that drive them, including
        # ttsim-merge-gate-tests-impl.yaml, which owns the merge-gate matrix.
        # WORKFLOWS_CHANGED is raised too because this pattern matches before the
        # .github/workflows/*.yaml catch-all below: without it a ttsim-*.yaml-only PR
        # would lose the standard full-gate fanout that catch-all exists to guarantee.
        .github/actions/fetch-ttsim/**|.github/actions/setup-ttsim/**|.github/workflows/ttsim-*.yaml)
            TTSIM_CI_CHANGED=true
            WORKFLOWS_CHANGED=true
            ;;
        # The gate that schedules the ttsim legs, and the budget they are checked
        # against. A PR that rewires either must exercise the legs it just changed
        # rather than skipping them and discovering a broken filter on main.
        # WORKFLOWS_CHANGED is raised too so this keeps the standard full-gate fanout
        # it gets from the .github/workflows/*.yaml catch-all below.
        .github/workflows/merge-gate.yaml)
            TTSIM_CI_CHANGED=true
            WORKFLOWS_CHANGED=true
            ;;
        .github/time_budget.yaml)
            TTSIM_CI_CHANGED=true
            ;;
        .clang-tidy|**/.clang-tidy|\
        cmake/clang-tidy.d/.clang-tidy.v23-new-checks.yaml)
            CLANG_TIDY_CONFIG_CHANGED=true
            ;;
        tt_stl/**/*.@(h|hpp|c|cpp))
            # TT-STL is so small; not going to be so fine grained; just treat it as a TT-Metalium change
            TTMETALIUM_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        # LLK-specific patterns — must come before the generic tt_metal/** catch-all.
        tt_metal/tt-llk/.github/**|tt_metal/tt-llk/tests/requirements.txt)
            LLK_CI_CHANGED=true
            ;;
        tt_metal/tt-llk/tt_llk_wormhole_b0/**|tt_metal/hw/ckernels/wormhole_b0/**)
            LLK_WORMHOLE_CHANGED=true
            ;;
        tt_metal/tt-llk/tt_llk_blackhole/**|tt_metal/hw/ckernels/blackhole/**)
            LLK_BLACKHOLE_CHANGED=true
            ;;
        tt_metal/tt-llk/common/**)
            LLK_COMMON_CHANGED=true
            ;;
        tt_metal/tt-llk/tt_llk_quasar/**|tt_metal/tt-llk/tests/sources/quasar/**|tt_metal/tt-llk/tests/python_tests/quasar/**|tt_metal/hw/ckernels/quasar/**)
            LLK_QUASAR_CHANGED=true
            ;;
        # Host-only tests, and the gate modules they import. Before the perf and
        # tests catch-alls: those would start the card perf and smoke jobs.
        tt_metal/tt-llk/tests/hardware_free/**|tt_metal/tt-llk/tests/run_hardware_free.sh)
            LLK_HARDWARE_FREE_CHANGED=true
            ;;
        tt_metal/tt-llk/perf/**)
            LLK_HARDWARE_FREE_CHANGED=true
            TTMETALIUM_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        tt_metal/tt-llk/tests/**/perf/**|tt_metal/tt-llk/tests/**/*perf*)
            LLK_PERF_CHANGED=true
            ;;
        # Shared Python test harness (helpers/ and conftest.py) — imported by ALL arch-specific
        # test suites including quasar. A break here causes quasar collection to fail even if no
        # quasar-specific file changed, so treat it as a quasar change.
        tt_metal/tt-llk/tests/python_tests/helpers/**|tt_metal/tt-llk/tests/python_tests/conftest.py)
            LLK_QUASAR_CHANGED=true
            LLK_TESTS_CHANGED=true
            ;;
        tt_metal/tt-llk/tests/python_tests/fuser/**)
            LLK_QUASAR_CHANGED=true
            LLK_TESTS_CHANGED=true
            ;;
        # Shared perf counter headers and Python package: both the LLK perf harness (every arch, quasar
        # included) and the metal tools/tracy consume them, so run both sides.
        tt_metal/tt-llk/tools/include/perf_counters/**|tt_metal/tt-llk/tools/python/**)
            LLK_QUASAR_CHANGED=true
            LLK_TESTS_CHANGED=true
            LLK_PERF_CHANGED=true
            TOOLS_CHANGED=true
            TTMETALIUM_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        tt_metal/tt-llk/tests/**)
            LLK_TESTS_CHANGED=true
            ;;
        .github/workflows/llk-*.yaml|.github/workflows/build-quasar-perf.yml|.github/scripts/llk-*.sh|tests/pipeline_reorg/llk_unit_tests.yaml|tests/pipeline_reorg/llk_merge_gate_tests.yaml|tests/pipeline_reorg/llk_pr_gate_tests.yaml|tests/pipeline_reorg/llk_hardware_free_tests.yaml)
            LLK_CI_CHANGED=true
            ;;
        tt_metal/**/*.@(h|hpp|inl|c|cpp|cc|py|S|ld))
            TTMETALIUM_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        # LLK unit-test sources (built into the unit_tests_llk gtest binary). Mirror the
        # llk-tests-changed pattern but for the in-tree gtest unit tests rather than the
        # LLK engine submodule's pytest suite. Must come before the generic
        # tests/tt_metal/**/*.{h,hpp,c,cpp,py} catch-all so the narrower flag is set; we
        # also raise the broader TTMETALIUM_TESTS_CHANGED here so existing test gates
        # (e.g. runtime-smoke-tests) keep firing for these changes.
        tests/tt_metal/tt_metal/llk/**)
            LLK_UNIT_TESTS_CHANGED=true
            TTMETALIUM_TESTS_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        ttnn/**/*.@(h|hpp|inl|c|cpp|py))
            TTNN_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        tests/tt_metal/**/*.@(h|hpp|c|cpp|py))
            TTMETALIUM_TESTS_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        tests/ttnn/**/*.@(h|hpp|c|cpp|py))
            TTNN_TESTS_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        # The tt-train gate test lists. They are not source files but decide what the gates
        # run, so a PR that only edits them must still build and run the train gate jobs.
        tt-train/tests/ops/smoke_tests.txt|tt-train/tests/ops/run_smoke_tests.sh|tests/pipeline_reorg/train_pr_gate_tests.yaml|tests/pipeline_reorg/train_merge_gate_tests.yaml)
            TTTRAIN_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        tt-train/*(*/)*.@(h|hpp|inl|c|cpp|py|fbs))
            TTTRAIN_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        tools/**/*.@(h|hpp|inl|c|cpp|py))
            TOOLS_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        tt_metal/python_env/requirements*.txt|tt_metal/python_env/create_venv.sh)
            # Runtime dependency changes can alter behavior of tests/tooling
            # without touching C++/Python source directly.
            ANY_CODE_CHANGED=true
            ;;
        tools/triage/requirements.txt)
            TOOLS_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        docs/**|**/*.rst|**/*.md)
            DOCS_CHANGED=true
            if [[ "$FILE" == "README.md" || "$FILE" == "models/README.md" ]]; then
               MODEL_CHARTS_CHANGED=true
            fi
            ;;
        models/**)
            MODELS_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        .github/workflows/build-artifact.yaml|.github/workflows/build-docker-artifact.yaml)
            BUILD_WORKFLOWS_CHANGED=true
            ANY_CODE_CHANGED=true
            ;;
        # Any other workflow change runs the standard PR gate. More specific workflow
        # patterns above (e.g. llk-*.yaml, build-artifact.yaml) match first and keep
        # their targeted behavior; this catch-all ensures a workflow-only PR never
        # silently skips CI. Fanned out to the full gate below (same as submodule).
        .github/workflows/*.yaml|.github/workflows/*.yml)
            WORKFLOWS_CHANGED=true
            ;;
    esac
done <<< "$CHANGED_FILES"

# CHANGED_FILES leaves deletions out, so a PR that only deletes an SFPU accuracy budget table
# would start no LLK job and skip the SFPU ULP PR check (llk_pr_gate_tests.yaml), which is what
# fails a table that no longer loads. Route that deletion like any other change to the table.
if git diff --name-only --diff-filter=D "${MERGE_BASE}..HEAD" -- \
    'tt_metal/tt-llk/tests/python_tests/helpers/sfpu_accuracy_budget_*.yaml' | grep -q .; then
    LLK_TESTS_CHANGED=true
fi

# docs-build-changed: the files that the build-docs job of the PR Gate reads and that
# tt-nn-changed, tt-metalium-changed, and cmake-changed do not cover. docs-changed and
# tt-nn-tests-changed are too wide for that job: docs-changed is true for each .md or
# .rst file in the repository. The tools pattern is there because the job runs
# `uv pip install .` and setup.py finds its packages in tools/.
DOCS_BUILD_CHANGED=false
while IFS= read -r FILE; do
    case "$FILE" in
        docs/*|INSTALLING.md|ttnn/tutorials/*|\
        tests/ttnn/docs_examples/*|\
        tests/ttnn/unit_tests/operations/debug/test_generic_op_program_spec.py|\
        scripts/detect_undocumented_ttnn_ops.py|tests/scripts/run_build_docs.sh|\
        setup.py|pyproject.toml|MANIFEST.in|tools/*/__init__.py)
            DOCS_BUILD_CHANGED=true
            ;;
    esac
done <<< "$CHANGED_FILES"

# --- run-clang-tidy inputs: raw snapshot + dedicated re-scans ---------------
# Snapshot the language-agnostic per-file flags NOW, before the blanket
# submodule/workflow "treat as everything changed" fallback below mutates
# them. run-clang-tidy must reflect only changes that can plausibly alter
# clang-tidy results; deriving it from the post-fallback values would force
# a full code-analysis rescan for every workflow-only PR, including
# standalone workflows with zero relevance to what gets built or scanned.
RAW_CMAKE_CHANGED=$CMAKE_CHANGED
RAW_CLANG_TIDY_CONFIG_CHANGED=$CLANG_TIDY_CONFIG_CHANGED
RAW_LLK_WORMHOLE_CHANGED=$LLK_WORMHOLE_CHANGED
RAW_LLK_BLACKHOLE_CHANGED=$LLK_BLACKHOLE_CHANGED
RAW_LLK_COMMON_CHANGED=$LLK_COMMON_CHANGED
RAW_LLK_SFPI_CHANGED=$LLK_SFPI_CHANGED

# clang-tidy is a C/C++-only linter, so the "did relevant source change?"
# half of run-clang-tidy gets its own dedicated scan for C/C++ extensions
# only. The shared flags above (tt-metalium-changed, tools-changed, ...) are
# deliberately NOT reused here: their patterns also match .py files (and
# e.g. tools/triage/requirements.txt) because other jobs legitimately fire
# on Python changes — but a Python-only PR cannot affect clang-tidy output.
# Each directory needs BOTH a root-level (dir/*.ext) and a nested
# (dir/**/*.ext) alternative: this script only enables extglob, not
# globstar, so in case-pattern matching `dir/**/*.ext` requires at least
# one subdirectory component and would miss files directly in `dir/`.
# tests/scale_out and tests/tt_eager are included because the clang-tidy
# CMake preset inherits TT_METAL_BUILD_TESTS=TRUE and TTNN_BUILD_TESTS=TRUE,
# and tests/CMakeLists.txt builds those trees under exactly those flags.
#
# .fbs is included alongside the C/C++ extensions: FlatBuffer schemas
# (tt_metal/impl/flatbuffer/*.fbs, tt_metal/api/.../serialized_descriptors/*.fbs,
# ttnn/core/tensor/flatbuffer/*.fbs, tt-train/.../serialization/*.fbs) generate
# *_generated.h headers via GENERATE_FBS_HEADER (cmake/flatbuffers.cmake) that
# are compiled straight into their target's sources with no SKIP_LINTING or
# HeaderFilterRegex exclusion — clang-tidy genuinely analyzes them, so an
# .fbs-only PR must not be skipped.
#
# .proto is deliberately NOT included, despite generating C++ the same way:
# GENERATE_PROTO_FILES (cmake/protobuf.cmake) sets SKIP_LINTING on the
# generated .pb.cc, drops a no-op .clang-tidy into the generated directory so
# the .pb.h is never scanned via #include either, and the repo's top-level
# .clang-tidy HeaderFilterRegex separately excludes '.pb.h$' outright. Same
# reasoning excludes .capnp: tt_metal/impl/CMakeLists.txt sets SKIP_LINTING
# on every capnp-generated RPC source/header. Neither can affect clang-tidy
# output no matter how the schema changes.
CPP_SOURCE_FOR_CLANG_TIDY_CHANGED=false
# Explicit, human-auditable list of workflow files whose changes affect the
# clang-tidy scan itself (its definition, implementation, caller/inputs, or
# the docker image it runs inside). Deliberately a literal list rather than
# any computed call-graph traversal. NOT listed on purpose:
# .github/workflows/check-harbor.yaml — it only health-checks the Harbor
# registry cache and cannot affect what gets built or scanned.
CLANG_TIDY_KEY_WORKFLOW_CHANGED=false
while IFS= read -r FILE; do
    case "$FILE" in
        @(tt_metal|ttnn|tests/tt_metal|tests/ttnn|tests/scale_out|tests/tt_eager|tt-train|tools|tt_stl)/*(*/)*.@(h|hpp|c|cpp|cc|inl|tpp|fbs))
            CPP_SOURCE_FOR_CLANG_TIDY_CHANGED=true
            ;;
        # tt_metal/llrt/hal's codegen.py/codegen.sh regenerate dev_msgs.hpp,
        # fabric_telemetry.hpp, and realtime_profiler_msgs.hpp (+ *_impl.hpp),
        # which ARE linted (no SKIP_LINTING in tt_metal/llrt/hal/CMakeLists.txt).
        # Their primary inputs (tt_metal/hw/inc/hostdev/*.h) already match the
        # pattern above, but the generator scripts themselves don't live under
        # tt_metal/**/*.h|.cpp — a change to the generator logic alone, with no
        # input header touched, would otherwise regenerate different linted
        # headers undetected.
        tt_metal/llrt/hal/codegen/codegen.py|tt_metal/llrt/hal/codegen/codegen.sh)
            CPP_SOURCE_FOR_CLANG_TIDY_CHANGED=true
            ;;
        .github/workflows/code-analysis.yaml|\
        .github/workflows/clang-tidy-reusable.yaml|\
        .github/workflows/pr-gate.yaml|\
        .github/workflows/build-docker-artifact.yaml|\
        .github/workflows/resolve-docker-pull-refs.yaml|\
        cmake/clang-tidy-export-fixes-wrapper.sh)
            CLANG_TIDY_KEY_WORKFLOW_CHANGED=true
            ;;
    esac
done <<< "$CHANGED_FILES"
# ----------------------------------------------------------------------------

# tt-metalium-api-headers-changed: runs the misc-include-cleaner gate on the
# tt_metal public headers (include-cleaner job in code-analysis.yaml; the job
# always sweeps every public header and fails on any finding). Set by a change
# to a tt_metal/api header, to a file that decides which headers the gate sees
# (the TT_METAL_PUBLIC_API manifest, the target that consumes it, and the iwyu
# preset that generates the verification stubs), or to a file that defines or
# detects the check, so a PR that edits the check also exercises it.
# Deliberately not derived from tt-metalium-changed, which fires on any
# tt_metal source.
#
# pr-gate.yaml only calls code-analysis.yaml when run-clang-tidy (computed
# below) is true. Headers reach it through CPP_SOURCE_FOR_CLANG_TIDY_CHANGED
# and the manifest, target and preset through RAW_CMAKE_CHANGED;
# code-analysis.yaml is already a key workflow. The check's config, script and
# tests, and the change detection itself (find-changed-files.sh and its
# action.yml), are promoted to key-workflow changes here so that a PR which
# breaks the detector still runs the check it implements. That does not force
# a full clang-tidy scan: do-full-scan only follows a clang-tidy config change,
# main, or force-scan.
TTMETALIUM_API_HEADERS_CHANGED=false
while IFS= read -r FILE; do
    case "$FILE" in
        tt_metal/api/*(*/)*.@(h|hpp|tpp|inl)|\
        tt_metal/sources.cmake|\
        tt_metal/CMakeLists.txt|\
        CMakePresets.json|\
        .github/workflows/code-analysis.yaml)
            TTMETALIUM_API_HEADERS_CHANGED=true
            ;;
        .github/api-include-cleaner.clang-tidy|\
        .github/scripts/utils/run_api_header_include_cleaner.py|\
        .github/scripts/utils/test_run_api_header_include_cleaner.py|\
        .github/scripts/utils/find-changed-files.sh|\
        .github/actions/find-changed-files/action.yml)
            TTMETALIUM_API_HEADERS_CHANGED=true
            CLANG_TIDY_KEY_WORKFLOW_CHANGED=true
            ;;
    esac
done <<< "$CHANGED_FILES"

SUBMODULE_PATHS=$(git config --file .gitmodules --get-regexp path | awk '{print $2}')
SUBMODULE_CHANGED=false
for submodule_path in $SUBMODULE_PATHS; do
    if echo "$CHANGED_FILES" | grep -q "^$submodule_path"; then
        SUBMODULE_CHANGED=true
        break
    fi
done

# A submodule bump (notably UMD) can change what the public headers should
# include, e.g. when a header's symbol moves to another header. The api-header
# include-cleaner gate sweeps every public header in ~40 s, so run it on any
# submodule change instead of only when a tt_metal/api header is edited.
if [ "$SUBMODULE_CHANGED" = true ]; then
    TTMETALIUM_API_HEADERS_CHANGED=true
fi

# run-clang-tidy: should the code-analysis (clang-tidy) job run? Computed
# from the dedicated C/C++-only scan and the RAW pre-fallback flags above
# (plus SUBMODULE_CHANGED, which the fallback never mutates, and the explicit
# key-workflow list) — must be decided before the blanket fallback below
# forces the shared flags true. Submodules stay included to match the repo's
# conservative posture: a submodule bump can change header behavior
# clang-tidy would flag. LLK flags are included because LLK sources are
# compiled into Metalium device kernels.
RUN_CLANG_TIDY=false
if [[ "$CPP_SOURCE_FOR_CLANG_TIDY_CHANGED" = true || \
      "$RAW_CMAKE_CHANGED" = true || "$RAW_CLANG_TIDY_CONFIG_CHANGED" = true || \
      "$RAW_LLK_WORMHOLE_CHANGED" = true || "$RAW_LLK_BLACKHOLE_CHANGED" = true || \
      "$RAW_LLK_COMMON_CHANGED" = true || "$RAW_LLK_SFPI_CHANGED" = true || \
      "$SUBMODULE_CHANGED" = true || "$CLANG_TIDY_KEY_WORKFLOW_CHANGED" = true ]]; then
    RUN_CLANG_TIDY=true
fi

if [[ "$SUBMODULE_CHANGED" = true || "$WORKFLOWS_CHANGED" = true ]]; then
    # Treat any submodule or workflow change as a change to everything; not going to manage dependency trees for this.
    # For workflows this guarantees a workflow-only PR runs the full standard gate (build + smoke + examples + code-analysis)
    # rather than silently skipping, matching every other PR.
    TTMETALIUM_CHANGED=true
    TTNN_CHANGED=true
    TTMETALIUM_TESTS_CHANGED=true
    TTNN_TESTS_CHANGED=true
    TTTRAIN_CHANGED=true
    # TODO: Well, this could likely just depend on the UMD submodule changing...
    # Something to make more efficient in future.
    TOOLS_CHANGED=true
    ANY_CODE_CHANGED=true
    # Issue: https://github.com/tenstorrent/tt-metal/issues/31344
    CMAKE_CHANGED=true
fi

# LLK engine changes imply Metalium may be affected (LLK is compiled into device kernels)
if [[ "$LLK_WORMHOLE_CHANGED" = true || "$LLK_BLACKHOLE_CHANGED" = true || "$LLK_COMMON_CHANGED" = true || "$LLK_SFPI_CHANGED" = true ]]; then
    TTMETALIUM_CHANGED=true
    ANY_CODE_CHANGED=true
fi

# Derive combined tests-changed flag from isolated flags
if [[ "$TTMETALIUM_TESTS_CHANGED" = true || "$TTNN_TESTS_CHANGED" = true ]]; then
    TTMETALIUM_OR_TTNN_TESTS_CHANGED=true
else
    TTMETALIUM_OR_TTNN_TESTS_CHANGED=false
fi

declare -A changes=(
    [cmake-changed]=$CMAKE_CHANGED
    [clang-tidy-config-changed]=$CLANG_TIDY_CONFIG_CHANGED
    [tt-metalium-changed]=$TTMETALIUM_CHANGED
    [tt-metalium-api-headers-changed]=$TTMETALIUM_API_HEADERS_CHANGED
    [tt-nn-changed]=$TTNN_CHANGED
    [tt-metalium-tests-changed]=$TTMETALIUM_TESTS_CHANGED
    [tt-nn-tests-changed]=$TTNN_TESTS_CHANGED
    [tt-metalium-or-tt-nn-tests-changed]=$TTMETALIUM_OR_TTNN_TESTS_CHANGED
    [tt-train-changed]=$TTTRAIN_CHANGED
    [tools-changed]=$TOOLS_CHANGED
    [submodule-changed]=$SUBMODULE_CHANGED
    [any-code-changed]=$ANY_CODE_CHANGED
    [run-clang-tidy]=$RUN_CLANG_TIDY
    [docs-changed]=$DOCS_CHANGED
    [docs-build-changed]=$DOCS_BUILD_CHANGED
    [model-charts-changed]=$MODEL_CHARTS_CHANGED
    [models-changed]=$MODELS_CHANGED
    [build-workflows-changed]=$BUILD_WORKFLOWS_CHANGED
    [llk-wormhole-changed]=$LLK_WORMHOLE_CHANGED
    [llk-blackhole-changed]=$LLK_BLACKHOLE_CHANGED
    [llk-common-changed]=$LLK_COMMON_CHANGED
    [llk-sfpi-changed]=$LLK_SFPI_CHANGED
    [llk-quasar-changed]=$LLK_QUASAR_CHANGED
    [llk-tests-changed]=$LLK_TESTS_CHANGED
    [llk-unit-tests-changed]=$LLK_UNIT_TESTS_CHANGED
    [llk-perf-changed]=$LLK_PERF_CHANGED
    [llk-hardware-free-changed]=$LLK_HARDWARE_FREE_CHANGED
    [llk-ci-changed]=$LLK_CI_CHANGED
    [ttsim-ci-changed]=$TTSIM_CI_CHANGED
)

for var in "${!changes[@]}"; do
    echo "$var=${changes[$var]}"
    if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
        # Output results in GitHub Actions format when run in GHA
        echo "$var=${changes[$var]}" >> "$GITHUB_OUTPUT"
    fi
done
