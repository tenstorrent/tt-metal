#!/bin/bash
# Summarize a tt-triage dump: count of RISCs per (innermost model-kernel frame).
grep -oE "(q4::[a-z_:]+ \(\)|kernel_main \(\)|[A-Za-z_]+ \(\)) at \./models/autoports/[^ ]+ [0-9]+" "$1" | sed 's/ at .*\// @ /' | sort | uniq -c | sort -rn | head -30
echo "--- AR core (9,9):"
grep -n "(9,9) *│ *\(brisc\|ncrisc\)" -A6 "$1" | grep -oE "(brisc|ncrisc|[A-Za-z_:<>]+ \(\) at [^ ]+ [0-9:]+)" | grep -v "_start\|firmware" | head -16
