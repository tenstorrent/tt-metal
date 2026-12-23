#!/usr/bin/env bash

if [ -n "${RUNNER_TEMP:-}" ]; then
    ARTEFACTS_DIR="$RUNNER_TEMP/tt-llk-build"
else
    # The harness's default root: tempfile.gettempdir() also reads TEMP/TMP and checks the dir is writable.
    ARTEFACTS_DIR="$(python3 -c 'import os, tempfile; print(os.path.join(tempfile.gettempdir(), f"tt-llk-build-{os.getuid()}"))')"
fi
COVERAGE_INFO="${ARTEFACTS_DIR}/merged_coverage.info"

if [ ! -f "$COVERAGE_INFO" ]; then
    echo "Error: Coverage file $COVERAGE_INFO not found." >&2
    echo "Ensure coverage artefcats was generated!" >&2
    exit 1
fi
genhtml "$COVERAGE_INFO" --output-directory ../../coverage_report
