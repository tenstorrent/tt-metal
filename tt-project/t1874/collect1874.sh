D=/mnt/raid/smarton/fasth3-t1874; T=/mnt/raid/smarton/fasth3-d30u08; W=$T/tree-721c4cfd08d2; B=$D/b/a29b7b89691c; Q=/mnt/raid/smarton/fasth3-t1843
O=$D/collect-check; mkdir -p $O/home; cd $O
F=$T/models/flash; [ -e $F/fl2va_bf16/config.json ] || F=/mnt/raid/smarton/fasth3-t1793/flash
env -i PATH=/usr/bin:/bin HOME=$O/home LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TT_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 \
 MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_FLASH_PATH=$F T1843_FLASH=$F T1843_OUT=$O T1843_MODE=f1 T1843_PROMPT_FILE=$Q/in/st1-prompt.txt T1843_NOISE=$Q/noise-text-s42 \
 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=1 H3_SOL_DENSE_LAYERS=0 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_LOWRES_STEPS=0 T1843_REF=$Q/ref-text-s42-fp32 T1843_DEADLINE=0 T1843_STOP_FILE=$O/stop T1843_SHA=x T1843_BUILD=x T1843_FEED_PACKED_DIR=$Q/ref-text-s42-bf16/blocks-f1 T1843_MID=0 T1843_B0STEPS=0 T1843_SLOTS=0 \
 nice -n 19 timeout 120 $T/venv/bin/python -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -p no:cacheprovider $D/ctl1874.py -k test_t1843 --collect-only -q 2>&1 | grep -v '^$' | tail -5 | cut -c1-300
ls $O | head; rm -rf $O/generated
