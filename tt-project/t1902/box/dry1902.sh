#!/bin/bash
# Task 1902, on yyz2-d30u08: a CPU-only import check of drive1902.py (pytest --collect-only). It opens no device:
# the devices are hidden (TT_VISIBLE_DEVICES empty) and no fixture runs. It writes the provenance row to out/dry.
set -u
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1902
S=/mnt/raid/smarton/fasth3-t1793
B=$T/build-a29b7b89691c
F=$S/flash
W=$T/tree-0ef5cfaa8ead
O=$Q/out/dry
mkdir -p "$O" "$Q/home" "$Q/cwd" && cd "$Q/cwd" || exit 75
exec env -i PATH="$T/venv/bin:/usr/local/bin:/usr/bin:/bin" HOME="$Q/home" TMPDIR="$T/tmp/job" \
  LANG=C.UTF-8 LD_LIBRARY_PATH="$B/build_Release/lib" TT_METAL_HOME="$B" TT_METAL_KERNEL_PATH="$W" \
  PYTHONPATH="$W:$B/ttnn:$B/tools" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE="$T/cache/jit" \
  TT_DIT_CACHE_DIR="$T/cache/dit" TT_VISIBLE_DEVICES= MINIMAX_H3_AUDIO_T_SHARD=0 MINIMAX_H3_MODEL_PATH="$T/models/minimax-h3" \
  MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
  MINIMAX_H3_FLASH_PATH="$F" T1809_FLASH="$F" T1809_CELL=voice T1809_ROOT="$O" T1809_IN="$S/in/voice" T1809_MODE=ref \
  T1809_ARM=dry T1809_OVR= T1809_DEADLINE=0 T1809_SHA=0ef5cfaa8ead T1809_JOB=dry T1809_CMP= T1809_FORWARDS=6 \
  T1870_BASE="$Q/bin/drive1842.py" T1902_IN="$Q/in/randn60800.pt" T1902_SUMS="$T/t1886/tree-0ef5cfaa8ead.changed.sha256" \
  nice -n 19 timeout -k 5 150 "$T/venv/bin/python" -u -m pytest -c "$W/pytest.ini" --rootdir="$W" -p conftest -q \
  -p no:cacheprovider --collect-only "$Q/bin/drive1902.py" -k test_t1902loc
