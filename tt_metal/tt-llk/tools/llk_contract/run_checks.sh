#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
# Run every check of the LLK contract against a tt-metal checkout, and regenerate docs/.
#   ./run_checks.sh                 the tt-metal checkout this folder is in (tt_metal/tt-llk/tools/llk_contract)
#   ./run_checks.sh ~/tt-metal      another checkout
# Needs: pip install pyyaml jsonschema z3-solver
# Set TT_ISA_DOC to a tt-isa-documentation checkout to resolve the hardware contract's ISA citations.
set -euo pipefail
cd "$(dirname "$0")"
REPO="$(cd "${1:-../../../..}" && pwd)"
[ -d "$REPO/tt_metal/tt-llk/tt_llk_blackhole" ] || { echo "not a tt-metal checkout: $REPO" >&2; exit 2; }
C=contract/llk_contract.yaml
API_MAP="$(mktemp -d)/api_map.json"

echo "== check-hw (the hardware contract on its own)"
                          python3 hw/tools/check_hw.py ${TT_ISA_DOC:+--isa "$TT_ISA_DOC"} | tail -1
echo "== validate (all findings: docs/validate_findings.txt)"
                          python3 tools/contract_tool.py validate   "$C" > docs/validate_findings.txt
                          head -1 docs/validate_findings.txt
                          awk 'NR > 1 {print $1}' docs/validate_findings.txt | sort | uniq -c | sed 's/^/  /'
                          python3 tools/contract_tool.py validate "$C" --accepted contract/accepted_findings.yaml | tail -1 || true
echo "== check-code";     python3 tools/contract_tool.py check-code "$C" "$REPO"
echo "== check-api (reads the whole compute API: about a minute)"
                          python3 tools/compute_api_map.py "$REPO" --all --json "$API_MAP" > /dev/null
                          python3 tools/contract_tool.py check-api  "$C" "$API_MAP"
echo "== coverage (docs/coverage.md: the compute API functions no entry point covers)"
                          python3 tools/coverage.py "$C" "$API_MAP" --md docs/coverage.md
echo "== trace";          python3 tools/contract_tool.py trace      "$C" "$REPO" --md docs/requirements_trace.md | tail -1
                          python3 tools/contract_tool.py trace      "$C" "$REPO" --op tilize,reconfig_srca --md docs/tilize_contract.md > /dev/null
echo "== prove (all results: docs/proofs.txt; a failure here is a finding, not an error)"
                          python3 tools/contract_z3.py prove        "$C" > docs/proofs.txt || true
                          tail -1 docs/proofs.txt
echo "== op cards";       python3 tools/op_cards.py "$C" docs/ops
echo "== hw guide";       python3 hw/tools/hw_guide.py --out docs/hw_guide.md
                          python3 hw/tools/hw_guide.py --core --out docs/hw_guide_core.md
echo "== prove-hw";       python3 tools/prove_hw.py                 "$C" | tail -1
echo "== sequence search (Python reference of the Alloy search; ./run_alloy.sh runs Alloy itself)"
mkdir -p docs/alloy
for s in examples/scenarios/*.yaml; do
  python3 tools/contract_alloy.py search "$C" "$s" > "docs/alloy/$(basename "$s" .yaml).search.txt"
  printf '  %-12s %s\n' "$(basename "$s" .yaml)" "$(tail -1 "docs/alloy/$(basename "$s" .yaml).search.txt" | sed 's/^contract-alloy search: //')"
done
echo "== two kernels in a row (hardware state kept, software state reset; about a minute per scenario)"
for s in examples/scenarios/*.yaml; do
  python3 tools/contract_alloy.py cross "$C" "$s" > "docs/alloy/$(basename "$s" .yaml).cross.txt"
  printf '  %-12s %s\n' "$(basename "$s" .yaml)" "$(tail -1 "docs/alloy/$(basename "$s" .yaml).cross.txt" | sed 's/^contract-alloy cross: //')"
done
echo "== DEST hand-off between threads (docs/dest_sync.md; a failure here is a finding, not an error)"
                          python3 tools/dest_sync_model.py --md docs/dest_sync.md | tail -1
echo "== a second generation: what carries over to Wormhole B0 (informational)"
if [ -n "${TT_ISA_DOC:-}" ]; then
                          python3 tools/generation_diff.py "$REPO" "$TT_ISA_DOC" --md docs/generation_wormhole.md | sed 's/^/  /'
else
  echo "  hw/: set TT_ISA_DOC to compare the ISA sections (tools/generation_diff.py)"
fi
                          LLK_ARCH=wormhole_b0 python3 tools/contract_tool.py check-code "$C" "$REPO" > docs/check_code_wormhole.txt || true
                          printf '  LLK contract on the Wormhole LLK: %s\n' "$(tail -1 docs/check_code_wormhole.txt | sed 's/^check-code: //')"
echo "== sequences"
for f in examples/sequences/*.yaml; do
  printf '  %-55s %s | %s\n' "$(basename "$f")" \
    "$(python3 tools/contract_tool.py check-sequence "$C" "$f" | tail -1 | sed 's/^check-sequence: //')" \
    "$(python3 tools/contract_z3.py prove-sequence "$C" "$f" | tail -1 | sed 's/^prove-sequence: //')"
done
