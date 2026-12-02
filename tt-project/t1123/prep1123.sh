#!/bin/bash
# prep1123.sh <ltx-rt commit>: the data folder of task #1123 (CPU only, safe to rerun).
#   tree-<sha12>/         python tree of the commit (the built libraries come from task 889's worktree)
#   dit_cache/minimax-h3  the cache folder of the reference rows (LightX2V v1.3 on base H3, Turbo v1t, HyperFlow on
#                         base H3, plain base H3): every component is a folder of our own holding links to the
#                         converted leaves (read only), so a lock file or a new leaf lands here, never in another
#                         task's or sulphur's folder
#   dit_cache_rig/minimax-h3   the same without a transformer leaf: an arm that merges an adapter onto a 10Eros-Max
#                         file finds no cached transformer there and builds its device weights from the dict merged
#                         in memory (cache off)
#   jit                   kernel cache, a reflink copy of task 1106's (same tree but one upscaler commit)
#   frames/ex<N>-first.png  serving's start frame of cases ex1-ex4, cover-cropped to 1344x768 as ltx_server/h3.py does
#   cases.json            the four prompts (the video half of chat-int's prompt files)
set -eo pipefail
SHA=$1
P=/home/smarton/fasth3/tt-metal/tt-project
G=/home/smarton/fasth3/tt-metal
R=/home/smarton/fasth3/data/t1123
S=/home/smarton/fasth3/data/t1106/dit_cache/minimax-h3
X=/home/smarton/fasth3/data/t772/dit_cache/all/minimax-h3
[ ${#SHA} = 40 ] || { echo "usage: prep1123.sh <40-char commit>"; exit 2; }
mkdir -p $R/tmp $R/frames $R/out
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    rm -rf $T.new; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
fi
leaf() { # leaf <cache root> <component> <leaf name> <source leaf path>
    local src; src=$(readlink -f "$4")
    [ -e "$src/cache_dict.json" ] || { echo "PREP1123 missing leaf $4"; exit 3; }
    mkdir -p "$1/$2"
    [ -e "$1/$2/$3" ] || ln -s "$src" "$1/$2/$3"
}
others() { # the components every pipeline of this task loads beside its transformer
    leaf $1 text_encoder TP4_0_SP8_1_mesh4x8_bf16_FSDP $S/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP
    leaf $1 vae_decoder_t7_h16_w16_pxdenorm TP1_0_mesh4x8_fp32_c42e2d98bd5de $S/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de
    leaf $1 audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 TP1_0_mesh4x8_fp32 $S/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32
    leaf $1 vision_tower TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 $S/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1
    leaf $1 vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 TP1_0_mesh4x8_fp32_c438824acc5c7 $S/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7
}
E=$R/dit_cache/minimax-h3
others $E
D=TP4_0_SP8_1_mesh4x8_bf16
for m in comfy_pruned_v1t_40222982712_resident_adaln transformer_resident_adaln \
    transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0; do
    leaf $E $m $D $S/$m/$D
done
m=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0
leaf $E $m $D $X/$m/$D
others $R/dit_cache_rig/minimax-h3
if [ ! -d $R/jit ]; then
    rm -rf $R/jit.new
    nice -n 19 cp -a --reflink=auto /home/smarton/fasth3/data/t1106/jit $R/jit.new
    mv $R/jit.new $R/jit
fi
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'EOF'
import hashlib, json, math, os
from PIL import Image

R = "/home/smarton/fasth3/data/t1123"
M = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs"
W, H = 1344, 768


def cover_crop(img, width, height):  # ltx_server/h3.py cover_crop, as serving fits a start frame
    if img.size == (width, height):
        return img
    scale = max(width / img.width, height / img.height)
    new_w, new_h = max(width, math.ceil(img.width * scale)), max(height, math.ceil(img.height * scale))
    x, y = (new_w - width) // 2, (new_h - height) // 2
    return img.resize((new_w, new_h), Image.LANCZOS).crop((x, y, x + width, y + height))


shas = {}
for case in ("ex1", "ex2", "ex3", "ex4"):
    out = f"{R}/frames/{case}-first.png"
    if not os.path.exists(out):
        src = Image.open(f"{M}/{case}/first.jpg").convert("RGB")
        cover_crop(src, W, H).save(out + ".tmp.png")
        os.replace(out + ".tmp.png", out)
    im = Image.open(out)
    assert im.size == (W, H) and im.mode == "RGB", (im.size, im.mode)
    shas[case] = hashlib.sha256(open(out, "rb").read()).hexdigest()
cases = {}
want = {"ex4": (1215, "f5588a0c87f7"), "ex1": (1336, "7a25fef858ea")}  # as task 1109 sent them
for case in ("ex1", "ex2", "ex3", "ex4"):
    text = open(f"{M}/{case}/prompt.txt").read()
    video = text[text.index("Generated video:") + len("Generated video:"):].strip()
    got = (len(video), hashlib.sha256(video.encode()).hexdigest()[:12])
    assert case not in want or got == want[case], (case, got, want[case])
    cases[case] = {"video_prompt": video, "chars": got[0], "sha256": hashlib.sha256(video.encode()).hexdigest(),
                   "frame_sha256": shas[case]}
json.dump(cases, open(f"{R}/cases.json.tmp", "w"), indent=1)
os.replace(f"{R}/cases.json.tmp", f"{R}/cases.json")
print("PREP1123 frames", {k: v[:12] for k, v in shas.items()}, "cases", {k: v["chars"] for k, v in cases.items()})
EOF
[ -z "$(find $R/dit_cache $R/dit_cache_rig -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1123 broken link"; exit 3; }
echo "PREP1123 ok $T"
