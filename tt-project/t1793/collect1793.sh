#!/bin/bash
# t1793: a no-device check of the driver on yyz2-d30u08 before its window: pytest --collect-only with the job's own
# environment (imports against the tip tree), then the reference objects and the names the driver takes from the tree.
# Opens no device and writes only under our folder. Run under the box lock:
#   ttp lock --timeout 5 yyz2-d30u08 -- bash tt-project/t1793/collect1793.sh
set -u
C=/home/smarton/fasth3/tt-metal/tt-project/t1793; BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-t1793
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
rsync -a --timeout=60 -e "$SSH" $C/drive1793.py $C/job1793.sh $BOX:$Q/bin/ || exit 3
timeout 200 $SSH $BOX 'bash -s' <<'EOF'
T=/mnt/raid/smarton/fasth3-d30u08; Q=/mnt/raid/smarton/fasth3-t1793; B=$T/build-a29b7b89691c; W=$T/tree-b5fe2096ada7
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || exit 2
mkdir -p $Q/cwd $Q/home $Q/out/_collect $T/tmp/job
cd $Q/cwd || exit 3
E="env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_FLASH_PATH=$Q/flash T1793_FLASH=$Q/flash T1793_CELL=voice T1793_ROOT=$Q/out/_collect T1793_IN=$Q/in/voice T1793_MODE=ref T1793_DEADLINE=0 T1793_SHA=b5fe2096ada7 T1793_BUILD=a29b7b89691c"
$E nice -n 19 timeout 90 $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -p no:cacheprovider --collect-only -q $Q/bin/drive1793.py -k test_t1793 2>&1 | tail -n 6 | cut -c1-300
echo "collect rc ${PIPESTATUS[0]}"
$E nice -n 19 timeout 90 $T/venv/bin/python -u - <<'PY' 2>&1 | tail -n 12 | cut -c1-300
import sys
sys.path.insert(0, "/mnt/raid/smarton/fasth3-t1793/bin")
import drive1793 as d
from PIL import Image
w, r = d.decode_reference_audio(str(d.IN / "voice.wav"))
print("voice", getattr(w, "shape", None), r)
f = Image.open(d.IN / "first.png").convert("RGB")
refs = [d.MiniMaxH3Reference(image=f, anchor="first"), d.MiniMaxH3Reference(image=f, anchor="last"),
        d.MiniMaxH3Reference(audio=w, sample_rate=r)]
print("refs ok", len(refs))
for n in ("_publish_cache", "_walk_parameters", "_structure", "_leaf_lock", "_swap_into_place", "CACHE_FORMAT", "CACHE_DICT_FILE"):
    assert hasattr(d.cache, n), n
print("cache hook", d.cache._publish_cache.__name__, "forwards", d.FORWARDS)
print("create_pipeline", hasattr(d.pf.MiniMaxH3FlashPipeline, "create_pipeline"), "weights", d.weights_dir("text_encoder", "vae", "audio_vae"))
import inspect
print("call sig", [p for p in inspect.signature(d.pm.MiniMaxH3Pipeline.__call__).parameters][:24])
print("CHECK OK")
PY
echo "names rc ${PIPESTATUS[0]}"
rm -rf $Q/out/_collect
EOF
