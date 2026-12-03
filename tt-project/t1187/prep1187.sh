#!/bin/bash
# prep1187.sh <ltx-rt commit>: the data folder of task #1187 (CPU only, safe to rerun; a second commit adds its tree copy).
#   tree-<sha12>/         python tree of the commit, with COMMIT and BUILD.wt (the build worktree it runs on: task
#                         1140's landing worktree, built at COMMIT.build beside this script; run1187.sh checks that
#                         its ttnn and tt_metal sources equal the commit's)
#   dit_cache/minimax-h3  a cache folder of our own: one link each to the converted text encoder, VAE decoder, audio
#                         decoder and vision tower (LEAVES.txt; a lock file lands in our folder, never in the
#                         owner's), a copy of the float32 start-frame encoder leaf, and the leaf of Sulphur 3's
#                         published file, which our first job converts and writes
#   jit-tip               kernel cache, a reflink copy of task #1140's for the same build
#   frames/ex4-first.png  serving's start frame of case ex4, cover-cropped to 1344x768 (task #1109's file)
#   cases.json            task #1140's (ex4 = the video half of chat-int's ex4 prompt, checked here by length and hash)
set -eo pipefail
SHA=$1
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; D=$P/t1187
R=/home/smarton/fasth3/data/t1187; Q=/home/smarton/fasth3/data/t1140
BW=$P/worktrees/t1140-land
[ ${#SHA} = 40 ] || { echo "usage: prep1187.sh <40-char commit>"; exit 2; }
mkdir -p $R/tmp $R/frames $R/out
git -C $BW diff --quiet $(cat $D/COMMIT.build) $SHA -- ttnn tt_metal || { echo "PREP1187 the build $(cat $D/COMMIT.build) differs from $SHA in ttnn or tt_metal"; exit 3; }
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    rm -rf $T.new; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $BW > $T.new/BUILD.wt
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
fi
E=$R/dit_cache/minimax-h3
link() {  # link <folder> <leaf> <owner's folder>: our own folder holding one link to the owner's leaf
    [ -d "$3/$2" ] || { echo "PREP1187 missing leaf $3/$2"; exit 3; }
    mkdir -p $E/$1; [ -e $E/$1/$2 ] || ln -s $3/$2 $E/$1/$2
}
S=/home/sulphur/tt_dit_cache/minimax-h3/minimax-h3
link text_encoder TP4_0_SP8_1_mesh4x8_bf16_FSDP $S/text_encoder
link audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 TP1_0_mesh4x8_fp32 $S/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3
link vision_tower TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 $S/vision_tower
link vae_decoder_t7_h16_w16_pxdenorm TP1_0_mesh4x8_fp32_c42e2d98bd5de /home/smarton/fasth3/data/t828/dit_cache/minimax-h3/vae_decoder_t7_h16_w16_pxdenorm
ENC=vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc; ENCLEAF=TP1_0_mesh4x8_fp32_cc8aae6680162
if [ ! -d $E/$ENC/$ENCLEAF ]; then
    mkdir -p $E/$ENC; rm -rf $E/$ENC/$ENCLEAF.new
    cp -a --reflink=auto /home/smarton/fasth3/data/t1183/dit_cache/minimax-h3/$ENC/$ENCLEAF $E/$ENC/$ENCLEAF.new
    find $E/$ENC/$ENCLEAF.new -name '*.lock' -delete
    mv $E/$ENC/$ENCLEAF.new $E/$ENC/$ENCLEAF
fi
[ -d $R/jit-tip ] || { rm -rf $R/jit-tip.new; nice -n 19 cp -a --reflink=auto $Q/jit-tip $R/jit-tip.new; mv $R/jit-tip.new $R/jit-tip; }
[ -e $R/frames/ex4-first.png ] || { cp $Q/frames/ex4-first.png $R/frames/ex4-first.png.tmp; mv $R/frames/ex4-first.png.tmp $R/frames/ex4-first.png; }
[ -e $R/cases.json ] || { cp $Q/cases.json $R/cases.json.tmp; mv $R/cases.json.tmp $R/cases.json; }
(cd $R/tmp && /home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'PY'
import hashlib, json
R = "/home/smarton/fasth3/data/t1187"
case = json.load(open(f"{R}/cases.json"))["ex4"]
text = open("/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/prompt.txt").read()
video = text[text.index("Generated video:") + len("Generated video:"):].strip()
assert case["video_prompt"] == video, "cases.json ex4 differs from chat-int's ex4 prompt"
got = (len(video), hashlib.sha256(video.encode()).hexdigest()[:12])
assert got == (1215, "f5588a0c87f7"), got
frame = hashlib.sha256(open(f"{R}/frames/ex4-first.png", "rb").read()).hexdigest()
assert frame.startswith("fa775f75695c"), frame
print("PREP1187 case ex4", got, "frame", frame[:12])
PY
) || { echo "PREP1187 case check failed"; exit 3; }
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1187 broken link in dit_cache"; exit 3; }
echo "PREP1187 ok $T"
