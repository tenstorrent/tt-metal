#!/bin/bash
set -euo pipefail
T=models/demos/deepseek_v3_d_p/tests/moe_block
mkdir -p "$PROFILE_DIR"
tt-smi -s --snapshot_no_tty >"$PROFILE_DIR/smi.json"
for leg in n g;do
 bash "$T/leg.sh" "$leg" xy4 default 10240 glm53-xy4,kimi_k3-xy4,mistral_large_4-xy4
 bash "$T/leg.sh" "$leg" 8x4 default 2560,10240 mistral_large_4-8x4,minimax_m4-8x4
done
