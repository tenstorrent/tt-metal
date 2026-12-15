#!/bin/bash
set -euo pipefail
T=models/demos/deepseek_v3_d_p/tests/moe_block
mkdir -p "$PROFILE_DIR"
tt-smi -s --snapshot_no_tty >"$PROFILE_DIR/smi.json"
for leg in n f;do
 bash "$T/leg.sh" "$leg" xy4 default,uniform,hot 2560,5120,10240 glm53-xy4
 bash "$T/leg.sh" "$leg" 8x4 default,uniform,hot 2560,5120,8192,10240 glm53-8x4,dsv41_flash-8x4,kimi_k3-8x4
done
