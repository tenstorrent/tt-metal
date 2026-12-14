#!/bin/bash
# Task 1909, on yyz2-d30u08: CPU-only checks, no device (TT_VISIBLE_DEVICES empty, no device fixture runs).
#   dry1909.sh collect    the import check of drive1909.py (pytest --collect-only); the provenance row goes to out/dry
#   dry1909.sh unit       the new CPU test from the staged tree of bd1364aa100a (must pass)
#   dry1909.sh unitbase   the same test against the base commit's encoder file (must fail: the 1D program at 96 rows)
set -u
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1909
S=/mnt/raid/smarton/fasth3-t1793
B=$T/build-a29b7b89691c
F=$S/flash
W=$T/tree-bd1364aa100a
O=$Q/out/dry
ENC=models/tt_dit/models/audio_vae/minimax_h3/encoder_minimax_h3_audio.py
TEST=models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py
MODE=${1:-collect}
mkdir -p "$O" "$Q/home" "$Q/cwd" && cd "$Q/cwd" || exit 75
if [ "$MODE" = unitbase ]; then
  X=$Q/tree-basecheck
  rm -rf "$X" && cp -al "$W" "$X" && rm "$X/$ENC" && cp "$T/tree-c1386094baad/$ENC" "$X/$ENC" || exit 75
  trap 'rm -rf "$X"' EXIT
  W=$X
fi
run() {
  env -i PATH="$T/venv/bin:/usr/local/bin:/usr/bin:/bin" HOME="$Q/home" TMPDIR="$T/tmp/job" \
    LANG=C.UTF-8 LD_LIBRARY_PATH="$B/build_Release/lib" TT_METAL_HOME="$B" TT_METAL_KERNEL_PATH="$W" \
    PYTHONPATH="$W:$B/ttnn:$B/tools" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE="$T/cache/jit" \
    TT_DIT_CACHE_DIR="$T/cache/dit" TT_VISIBLE_DEVICES= MINIMAX_H3_AUDIO_T_SHARD=0 MINIMAX_H3_MODEL_PATH="$T/models/minimax-h3" \
    MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
    MINIMAX_H3_FLASH_PATH="$F" T1809_FLASH="$F" T1809_CELL=voice T1809_ROOT="$O" T1809_IN="$S/in/voice" T1809_MODE=ref \
    T1809_ARM=dry T1809_OVR= T1809_DEADLINE=0 T1809_SHA=bd1364aa100a T1809_JOB=dry T1809_CMP= T1809_FORWARDS=6 \
    T1870_BASE="$Q/bin/drive1842.py" T1909_IN_EDGE="$Q/in/edge.pt" T1909_IN_PAR="$Q/in/par.pt" \
    T1909_SUMS="$Q/tree-bd1364aa100a.sha256" \
    nice -n 19 timeout -k 5 150 "$T/venv/bin/python" -u -m pytest -c "$W/pytest.ini" --rootdir="$W" -q \
    -p no:cacheprovider "$@"
}
case $MODE in
  collect) run -p conftest --collect-only "$Q/bin/drive1909.py" -k test_t1909proj ;;
  unit | unitbase) run "$W/$TEST" -k test_voice_encoder_proj_runs_one_matmul_program ;;
  *) echo "dry1909: collect | unit | unitbase"; exit 2 ;;
esac
