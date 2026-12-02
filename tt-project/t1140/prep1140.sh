#!/bin/bash
# prep1140.sh <ltx-rt commit>: the data folder of task #1140 (CPU only, safe to rerun).
#   tree-<sha12>/         python tree of the commit (the built libraries come from task 889's worktree)
#   dit_cache, dit_cache-s3h, dit_cache-h3   cache folders of our own. Each holds task #1109's links to the converted
#                         text encoder, VAE, audio decoder and vision tower (read only: a lock file lands in our
#                         folder, never in another task's or sulphur's). dit_cache takes the leaf of Sulphur 3's
#                         published file, dit_cache-s3h the leaves of its regular-H3-folder copy (plain and with an
#                         adapter), all converted and written by our own jobs; dit_cache-h3 links base H3's leaf
#   jit                   kernel cache, a reflink copy of task #1100's (same build, task 889)
#   frames/ex4-first.png  serving's start frame of case ex4, cover-cropped to 1344x768 (task #1109's file)
#   cases.json            alley = the chat agent's alley prompt (hf/alley.txt, equal to its seed 6 job record);
#                         c4 = task #1060's text-only case 4 prompt; ex4 = the video half of chat-int's ex4 prompt
set -eo pipefail
SHA=$1
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project
R=/home/smarton/fasth3/data/t1140; Q=/home/smarton/fasth3/data/t1109
[ ${#SHA} = 40 ] || { echo "usage: prep1140.sh <40-char commit>"; exit 2; }
mkdir -p $R/tmp $R/frames $R/out $R/sent
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
    rm -rf $T.new; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT
    mv $T.new $T
fi
OTHER="audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 text_encoder vae_decoder_t7_h16_w16_pxdenorm vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 vision_tower"
for c in dit_cache dit_cache-s3h dit_cache-h3; do
    [ ! -d $R/$c ] || continue
    rm -rf $R/$c.new; mkdir -p $R/$c.new/minimax-h3
    for leaf in $OTHER $([ $c != dit_cache-h3 ] || echo transformer_resident_adaln); do cp -a $Q/dit_cache/minimax-h3/$leaf $R/$c.new/minimax-h3/; done
    find $R/$c.new -name '*.lock' -delete
    mv $R/$c.new $R/$c
done
[ -d $R/jit ] || { rm -rf $R/jit.new; nice -n 19 cp -a --reflink=auto /home/smarton/fasth3/data/t1100/jit $R/jit.new; mv $R/jit.new $R/jit; }
[ -e $R/frames/ex4-first.png ] || { cp $Q/frames/ex4-first.png $R/frames/ex4-first.png.tmp; mv $R/frames/ex4-first.png.tmp $R/frames/ex4-first.png; }
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'PY'
import hashlib, json, os
R = "/home/smarton/fasth3/data/t1140"
M = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs"
c4 = json.load(open("/home/smarton/fasth3/tt-metal/tt-project/t1060/cases.json"))["4"]["video_prompt"]
cases = {"c4": {"video_prompt": c4, "chars": len(c4), "sha256": hashlib.sha256(c4.encode()).hexdigest()}}
for case, want in (("ex4", (1215, "f5588a0c87f7")),):  # the text after 'Generated video:'
    text = open(f"{M}/{case}/prompt.txt").read()
    video = text[text.index("Generated video:") + len("Generated video:"):].strip()
    got = (len(video), hashlib.sha256(video.encode()).hexdigest()[:12])
    assert got == want, (case, got, want)
    cases[case] = {"video_prompt": video, "chars": got[0], "sha256": hashlib.sha256(video.encode()).hexdigest()}
assert cases["c4"]["sha256"].startswith("56e2aa09410d"), cases["c4"]["sha256"]
alley = open("/home/smarton/chat-run/hf/alley.txt").read()  # the chat agent's alley prompt, as its seed 6 job sent it
job = json.load(open("/home/smarton/chat-run/ref/chili-jobs/chili-cam-ex1-t2v-10s_6.job.json"))["config"]
assert alley == job["prompt"] and job["seed"] == 6, "the alley prompt differs from the chat agent's seed 6 job record"
cases["alley"] = {"video_prompt": alley, "chars": len(alley), "sha256": hashlib.sha256(alley.encode()).hexdigest()}
assert (len(alley), cases["alley"]["sha256"][:12]) == (429, "e337ddf16f0e"), (len(alley), cases["alley"]["sha256"][:12])
json.dump(cases, open(f"{R}/cases.json.tmp", "w"), indent=1)
os.replace(f"{R}/cases.json.tmp", f"{R}/cases.json")
print("PREP1140 cases", {k: (v["chars"], v["sha256"][:12]) for k, v in cases.items()})
PY
# case ex4o: the hedgehog prompt in base H3's own prompt format (plan token ex4so)
(cd $R/tmp && /home/smarton/fasth3/tt-metal/python_env/bin/python -I /home/smarton/fasth3/tt-metal/tt-project/t1140/case1140o.py) || { echo "PREP1140 case ex4o failed"; exit 3; }
for c in dit_cache dit_cache-s3h dit_cache-h3; do
    [ -z "$(find $R/$c -maxdepth 4 -xtype l | head -1)" ] || { echo "PREP1140 broken link in $c"; exit 3; }
done
echo "PREP1140 ok $T"
