#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Runs TypeScript type checks (tsc --noEmit) and Node unit tests for the fabric
# visualizer UI. Invoked by the `fabric-visualizer-ui-checks` pre-commit hook
# (which provides `tsc` on PATH via `language: node`) or directly by developers.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../../.." && pwd)"
TSCONFIG="$REPO_ROOT/tt_metal/fabric/debug/visualizer/ui/tsconfig.json"
TYPESCRIPT_VERSION="7.0.2"

if ! command -v node >/dev/null 2>&1; then
    echo "error: node is required to run fabric visualizer UI checks" >&2
    exit 1
fi

status=0

echo "==> tsc --noEmit"
if command -v tsc >/dev/null 2>&1; then
    tsc --noEmit -p "$TSCONFIG" || status=1
elif command -v npx >/dev/null 2>&1; then
    npx --yes -p "typescript@${TYPESCRIPT_VERSION}" tsc --noEmit -p "$TSCONFIG" || status=1
else
    echo "error: neither tsc nor npx found on PATH" >&2
    status=1
fi

echo "==> node --test"
shopt -s nullglob
test_files=("$SCRIPT_DIR"/test_*.mjs)
if [ "${#test_files[@]}" -eq 0 ]; then
    echo "error: no UI test files matched $SCRIPT_DIR/test_*.mjs" >&2
    status=1
else
    node --test "${test_files[@]}" || status=1
fi

exit "$status"
