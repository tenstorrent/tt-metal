#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/build_pl.log 2>&1 || { echo BUILD_FAIL; grep -m10 "error" $S/build_pl.log; exit 1; }
echo BUILD_OK
KVD_PLACEMENT_LOG=1 bash $S/psrv_start.sh
