#!/bin/bash
# prep1214.sh: the data folder of task #1214's device job (CPU only; safe to rerun). From t1188/prep1188.sh.
#   tree-<sha12>/         python tree of the ltx-rt commit in COMMIT.run, with COMMIT and BUILD.wt (the build worktree
#                         it runs on: task 1140's landing worktree, built at COMMIT.build; run1214.sh checks that its
#                         ttnn and tt_metal sources equal the commit's)
#   dit_cache/minimax-h3  a cache folder of our own (LEAVES.txt): one link each to the converted text encoder, VAE
#                         decoder, audio decoder and vision tower (a lock file lands in our folder, never in the
#                         owner's), a copy of the float32 start-frame encoder leaf, and a reflink copy of the leaf of
#                         Sulphur 3's published file that task #1187's job 328 converted (no new conversion)
#   jit-tip               kernel cache, a reflink copy of task #1187's (or #1140's) for the same build
#   frames/               the 448x256 start frame of ex4 that the reference run read (checked by its sha256)
#   cases.json            case ex4 (the prompt of the reference run, checked against its prompt file by sha256)
#   The reference's kept files are read in place, in task 1188's folder (never written): /home/smarton/fasth3/data/t1188/ref/ex4-s44-f22/
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; D=$P/t1214
R=/home/smarton/fasth3/data/t1214; Q=/home/smarton/fasth3/data
BW=$P/worktrees/t1140-land
SHA=$(head -1 $D/COMMIT.run)
[ ${#SHA} = 40 ] || { echo "PREP1214 bad COMMIT.run"; exit 2; }
mkdir -p $R/tmp $R/frames $R/out
git -C $BW diff --quiet $(cat $D/COMMIT.build) $SHA -- ttnn tt_metal || { echo "PREP1214 the build $(cat $D/COMMIT.build) differs from $SHA in ttnn or tt_metal"; exit 3; }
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
    [ -d "$3/$2" ] || { echo "PREP1214 missing leaf $3/$2"; exit 3; }
    mkdir -p $E/$1; [ -e $E/$1/$2 ] || ln -s $3/$2 $E/$1/$2
}
copy() {  # copy <folder> <leaf> <owner's cache> <reflink mode>: our own copy of a leaf whose owner's folder ends soon
    [ -d $E/$1/$2 ] && return 0
    [ -e "$3/$1/$2/cache_dict.json" ] || { echo "PREP1214 missing leaf $3/$1/$2"; exit 3; }
    mkdir -p $E/$1; rm -rf $E/$1/$2.new
    nice -n 19 cp -a --reflink=$4 $3/$1/$2 $E/$1/$2.new
    find $E/$1/$2.new -name '*.lock' -delete
    [ "$(find $3/$1/$2 -type f ! -name '*.lock' | wc -l)" = "$(find $E/$1/$2.new -type f | wc -l)" ] || { echo "PREP1214 copy of $1 is short"; exit 3; }
    mv $E/$1/$2.new $E/$1/$2
}
S=/home/sulphur/tt_dit_cache/minimax-h3/minimax-h3
link text_encoder TP4_0_SP8_1_mesh4x8_bf16_FSDP $S/text_encoder
link audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 TP1_0_mesh4x8_fp32 $S/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3
link vision_tower TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 $S/vision_tower
link vae_decoder_t7_h16_w16_pxdenorm TP1_0_mesh4x8_fp32_c42e2d98bd5de $Q/t828/dit_cache/minimax-h3/vae_decoder_t7_h16_w16_pxdenorm
O=$Q/t1187/dit_cache/minimax-h3
copy vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc TP1_0_mesh4x8_fp32_cc8aae6680162 $O auto
# 62-63 G: only as a reflink (no second copy of the data on disk), so the folder stays under its 20 G beside the leaf
copy comfy_pruned_s3_$(stat -Lc %s /home/smarton/models/sulphur-3/s3.safetensors)_resident_adaln TP4_0_SP8_1_mesh4x8_bf16 $O always
if [ ! -d $R/jit-tip ]; then
    J=$Q/t1187/jit-tip; [ -d $J ] || J=$Q/t1140/jit-tip
    rm -rf $R/jit-tip.new; nice -n 19 cp -a --reflink=auto $J $R/jit-tip.new; mv $R/jit-tip.new $R/jit-tip
fi
F=$R/frames/ex4-first-448x256.png
[ -e $F ] || { cp $Q/t1125/frames/ex4-first-448x256.png $F.tmp; mv $F.tmp $F; }
(cd $R/tmp && /home/smarton/fasth3/tt-metal/python_env/bin/python -I - $Q/t1166/cases.json $R $Q/t1124/ex4-prompt.txt <<'PY'
import hashlib, json, os, sys
src, R, prompt = sys.argv[1:4]
have = f"{R}/cases.json"
case = json.load(open(have if os.path.exists(have) else src))["ex4"]
text = open(prompt).read()
assert case["video_prompt"] == text, "the case's prompt is not the reference run's prompt file"
sha = hashlib.sha256(text.encode()).hexdigest()
assert sha == case["sha256"] and sha.startswith("f5588a0c87f713f7") and len(text) == 1215, (sha, len(text))
frame = hashlib.sha256(open(f"{R}/frames/ex4-first-448x256.png", "rb").read()).hexdigest()
assert frame.startswith("8a26c86dae2c0f10"), frame  # what the reference run read as its start frame
if not os.path.exists(have):
    json.dump({"ex4": case}, open(have + ".tmp", "w"), indent=1)
    os.replace(have + ".tmp", have)
print("PREP1214 case ex4", len(text), sha[:12], "frame", frame[:12])
PY
) || { echo "PREP1214 case check failed"; exit 3; }
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1214 broken link in dit_cache"; exit 3; }
echo "PREP1214 ok $T; leaves: $(ls $E | tr '\n' ' '); jit: $(ls $R/jit-tip | tr '\n' ' ')"
