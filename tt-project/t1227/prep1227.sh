#!/bin/bash
# prep1227.sh: the data folder of task #1227 (CPU only, safe to rerun). Nothing is written in task 1205's or 1115's folders.
#   tree-51a4e808fa4c/    python tree of the commit job 411 ran (the built libraries come from task 1140's worktree)
#   dit_cache/minimax-h3  our own folders for the leaves job 411 read (reflink copies of task 1205's folders: the
#                         transformer_ref LightX2V leaf stays 534 links into serving's read-only leaf, no new leaf)
#   jit                   kernel cache of our own: reflink copy of task 1205's (same build as job 411; task 1115's is gone)
#   frames/               ex4-first.png, ex4-last.png (job 411's two pictures), ex4-sheet.jpg (chat-int's ex4 sheet),
#                         ex2-first.png, ex2-last.png, ex2-sheet.jpg (task 1115's ex2 cell: its anchors and its sheet)
#   cases.json            ex4 (task 1205's) and ex2 (task 1115's) video prompts
set -eo pipefail
SHA=51a4e808fa4cca47283d69986316456cc35e3467
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1227
A=/home/smarton/fasth3/data/t1205; C=/home/smarton/fasth3/data/t1115
mkdir -p $R/tmp $R/frames $R/out
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    rm -rf $T.new; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
fi
if [ ! -d $R/dit_cache ]; then
    rm -rf $R/dit_cache.new; mkdir -p $R/dit_cache.new/minimax-h3
    for leaf in transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0 text_encoder \
        vae_decoder_t7_h16_w16_pxdenorm audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 vision_tower \
        vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc; do
        nice -n 19 cp -a --reflink=auto $A/dit_cache/minimax-h3/$leaf $R/dit_cache.new/minimax-h3/
    done
    find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
if [ ! -d $R/jit ]; then
    rm -rf $R/jit.new
    nice -n 19 cp -a --reflink=auto $A/jit $R/jit.new
    mv $R/jit.new $R/jit
fi
cp -n $A/frames/ex4-first.png $A/frames/ex4-last.png $R/frames/
cp -n $C/frames/lx-ex2-f4-first.png $R/frames/ex2-first.png
cp -n $C/frames/lx-ex2-f4-last.png $R/frames/ex2-last.png
cp -n $C/fixtures/ex2/sheet.jpg $R/frames/ex2-sheet.jpg
cp -n /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/sheet.jpg $R/frames/ex4-sheet.jpg
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'PY'
import hashlib, json, os
R = "/home/smarton/fasth3/data/t1227"
a = json.load(open("/home/smarton/fasth3/data/t1205/cases.json"))["ex4"]
b = json.load(open("/home/smarton/fasth3/data/t1115/fixtures/cases.json"))["ex2"]
cases = {"ex4": {"video_prompt": a["video_prompt"], "chars": a["chars"], "sha256": a["sha256"]},
         "ex2": {"video_prompt": b["video_prompt"], "chars": b["chars"], "sha256": b["prompt_sha256"]}}
for k, v in cases.items():
    assert hashlib.sha256(v["video_prompt"].encode()).hexdigest() == v["sha256"] and len(v["video_prompt"]) == v["chars"], k
    for p in ("first.png", "last.png", "sheet.jpg"):
        f = f"{R}/frames/{k}-{p}"
        v[p.split(".")[0]] = f
        v[p.split(".")[0] + "_sha256"] = hashlib.sha256(open(f, "rb").read()).hexdigest()
tmp = f"{R}/cases.json.tmp"
json.dump(cases, open(tmp, "w"), indent=1)
os.replace(tmp, f"{R}/cases.json")
print("PREP1227 cases", {k: (v["chars"], v["sha256"][:12], v["sheet_sha256"][:12]) for k, v in cases.items()})
PY
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1227 broken link"; exit 3; }
echo "PREP1227 ok $T, $(find $R/jit -type f | wc -l) kernel files"
