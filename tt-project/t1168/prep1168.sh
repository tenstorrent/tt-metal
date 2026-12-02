#!/bin/bash
# prep1168.sh <ltx-rt commit>: the data folder of task #1168 (CPU only, safe to rerun).
#   tree-<sha12>/         python tree of the commit (the built libraries come from task 889's worktree)
#   dit_cache/minimax-h3  folders of our own holding links to the converted leaves (read only), so a lock file
#                         lands here, never in another task's or sulphur's folder: v1t (task 807's leaf), v1tm025
#                         (task 979's), the rest as task #1122 linked them.
#   jit                   kernel cache, a reflink copy of task #1143's (same build, task 889)
#   frames/ex4-first.png  serving's start frame of case ex4, cover-cropped to 1344x768 (task #1109's file)
#   cases.json            alley = the chat agent's alley prompt (/home/smarton/chat-run/hf/alley.txt, read only);
#                         ex4 = the video half of chat-int's ex4 prompt (the text after 'Generated video:')
set -eo pipefail
SHA=$1
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project
R=/home/smarton/fasth3/data/t1168
Q=/home/smarton/fasth3/data/t1122/dit_cache/minimax-h3
[ ${#SHA} = 40 ] || { echo "usage: prep1168.sh <40-char commit>"; exit 2; }
mkdir -p $R/tmp $R/frames $R/out
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    rm -rf $T.new; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
fi
E=$R/dit_cache/minimax-h3
link() {  # link <folder> <leaf>: our own folder, one link in it to the leaf task #1122's folder links
    local to; to=$(readlink -f "$Q/$1/$2")
    [ -e "$to/cache_dict.json" ] || [ -d "$to" ] || { echo "PREP1168 missing $Q/$1/$2"; exit 3; }
    mkdir -p "$E/$1"; [ -L "$E/$1/$2" ] || ln -s "$to" "$E/$1/$2"
}
link text_encoder TP4_0_SP8_1_mesh4x8_bf16_FSDP
link vae_decoder_t7_h16_w16_pxdenorm TP1_0_mesh4x8_fp32_c42e2d98bd5de
link audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 TP1_0_mesh4x8_fp32
link vision_tower TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1
link vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 TP1_0_mesh4x8_fp32_c438824acc5c7
link comfy_pruned_v1t_40222982712_resident_adaln TP4_0_SP8_1_mesh4x8_bf16
link comfy_pruned_v1tm025_40222982784_resident_adaln TP4_0_SP8_1_mesh4x8_bf16
[ -d $R/jit ] || { rm -rf $R/jit.new; nice -n 19 cp -a --reflink=auto /home/smarton/fasth3/data/t1143/jit $R/jit.new; mv $R/jit.new $R/jit; }
[ -e $R/frames/ex4-first.png ] || { cp /home/smarton/fasth3/data/t1109/frames/ex4-first.png $R/frames/ex4-first.png.tmp; mv $R/frames/ex4-first.png.tmp $R/frames/ex4-first.png; }
(cd $R/tmp && /home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'PY'
import hashlib, json, os
R = "/home/smarton/fasth3/data/t1168"
text = open("/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/prompt.txt").read()
ex4 = text[text.index("Generated video:") + len("Generated video:"):].strip()  # picture-mode clips are sent only this
alley = open("/home/smarton/chat-run/hf/alley.txt").read().strip()
cases = {k: {"video_prompt": v, "chars": len(v), "sha256": hashlib.sha256(v.encode()).hexdigest()} for k, v in (("ex4", ex4), ("alley", alley))}
assert (cases["ex4"]["chars"], cases["ex4"]["sha256"][:12]) == (1215, "f5588a0c87f7"), cases["ex4"]
assert alley.startswith("A slow, steady camera push-in") and alley.endswith("a distant dog barking."), alley
json.dump(cases, open(f"{R}/cases.json.tmp", "w"), indent=1)
os.replace(f"{R}/cases.json.tmp", f"{R}/cases.json")
print("PREP1168 cases", {k: (v["chars"], v["sha256"][:12]) for k, v in cases.items()})
PY
)
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1168 broken link"; exit 3; }
echo "PREP1168 ok $T"
