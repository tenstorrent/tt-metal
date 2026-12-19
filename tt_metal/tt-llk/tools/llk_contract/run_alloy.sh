#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
# Search short call sequences with Alloy, for every scenario in examples/scenarios/, and with the Python reference
# search, so the two can be compared. Needs Java 17+ and the Alloy 6 jar (org.alloytools.alloy.dist.jar):
#   ALLOY_JAR=~/alloy/org.alloytools.alloy.dist.jar ./run_alloy.sh [STEPS]
# Writes docs/alloy/<scenario>.als, .legend.txt, .alloy.txt (Alloy's sequences) and .search.txt (Python's).
set -euo pipefail
cd "$(dirname "$0")"
STEPS="${1:-5}"
: "${ALLOY_JAR:?set ALLOY_JAR to the Alloy 6 jar (org.alloytools.alloy.dist.jar)}"
C=contract/llk_contract.yaml
OUT=docs/alloy
mkdir -p "$OUT"
for s in examples/scenarios/*.yaml; do
  n="$(basename "$s" .yaml)"
  python3 tools/contract_alloy.py alloy "$C" "$s" "$OUT" --steps "$STEPS"
  python3 tools/contract_alloy.py search "$C" "$s" --steps "$STEPS" > "$OUT/$n.search.txt"
done
javac -cp "$ALLOY_JAR" -d "$OUT" "$OUT/AlloyRun.java"
for s in examples/scenarios/*.yaml; do
  n="$(basename "$s" .yaml)"
  echo "== $n"
  java -cp "$ALLOY_JAR:$OUT" AlloyRun "$OUT/$n.als" | tee "$OUT/$n.alloy.txt" | tail -2
  tail -1 "$OUT/$n.search.txt"
done
