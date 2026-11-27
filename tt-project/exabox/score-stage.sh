#!/bin/bash
# score-stage.sh: stages what fasth3-score --exabox needs on exabox, once (task 819, user msg 1108):
#   /data/smarton/fasth3/vbench_env     the VBench environment, built there by remote/fh-score-env.sh from
#                                       remote/score-requirements.txt (CPU torch; the 6.4 G blx04 env is not copied)
#   /data/smarton/fasth3/vbench_cache   blx04's model cache (/home/smarton/fasth3/data/t707/vbench_cache) and, as
#                                       home/.cache/clip/ViT-B-32.pt, the CLIP weights VBench reads from ~/.cache
# Every call goes over the one shared connection (fasth3-exabox-conn); exit 255 while it is down.
# usage: score-stage.sh req      rewrite remote/score-requirements.txt from blx04's env (then commit it)
#        score-stage.sh cache    copy the model cache (about 900 M, one part per lock hold; rerun resumes)
#        score-stage.sh env      sync the toolkit and start the env build on the login node (returns at once)
#        score-stage.sh status   exit 0 once the env is built and the cache is complete, 1 not yet, 255 alias down
set -u
ROOT=/home/smarton/fasth3/tt-metal; X=$ROOT/tt-project/exabox; H=exabox-login; F=/data/smarton/fasth3
CONN=$ROOT/tt-project/harness/bin/fasth3-exabox-conn; TTP=$ROOT/tt-project/harness/bin/ttp
V=/home/smarton/fasth3/data/t707/vbench_env; VC=/home/smarton/fasth3/data/t707/vbench_cache; CLIP=$HOME/.cache/clip/ViT-B-32.pt
lk() { if [ -n "${TTP_RUN_DIR:-}" ]; then "$TTP" lock exabox -- "$@"; else "$@"; fi; }
case ${1:-} in
  req)
    { sed -n '1,3p' $X/remote/score-requirements.txt
      uv pip freeze --python $V/bin/python.fasth3-score 2>/dev/null | grep -vE '^(nvidia-|cuda-|triton==|opencv-python-headless==)' |
        sed -E 's/^(torch|torchvision)==([0-9.]+)$/\1==\2+cpu/; s/^opencv-python==/opencv-python-headless==/'; } > $X/remote/score-requirements.txt.new &&
      mv $X/remote/score-requirements.txt.new $X/remote/score-requirements.txt; exit;;
esac
$CONN up || { echo "[score-stage] the exabox connection is down"; exit 255; }
SSHO=$($CONN opts)
case ${1:-} in
  cache)
    lk timeout 60 $CONN ssh "mkdir -p $F/vbench_cache/home/.cache/clip $F/score" || exit
    for p in $VC/*/; do lk timeout 900 rsync -a --partial -e "ssh $SSHO" "${p%/}" $H:$F/vbench_cache/ || exit; echo "[score-stage] copied $(basename $p)"; done
    lk timeout 900 rsync -a --partial -e "ssh $SSHO" $CLIP $H:$F/vbench_cache/home/.cache/clip/ || exit
    (cd $VC && find . -type f -printf '%s %p\n'; stat -c '%s ./home/.cache/clip/ViT-B-32.pt' $CLIP) | LC_ALL=C sort > /tmp/score-stage.$$
    lk timeout 60 $CONN ssh "cd $F/vbench_cache && find . -type f ! -name .fh-ok -printf '%s %p\n'" | LC_ALL=C sort | diff - /tmp/score-stage.$$ > /dev/null; rc=$?; rm -f /tmp/score-stage.$$
    [ $rc = 0 ] && lk timeout 60 $CONN ssh "touch $F/vbench_cache/.fh-ok" && echo "[score-stage] cache complete" || { echo "[score-stage] the cache on exabox differs from blx04's"; exit 1; };;
  env)
    lk timeout 120 rsync -a -e "ssh $SSHO" $X/remote/ $ROOT/tt-project/harness/bin/fasth3-score-clip.py $H:$F/bin/ || exit
    lk timeout 60 $CONN ssh "mkdir -p $F/score; nohup bash $F/bin/fh-score-env.sh > $F/score/env.log 2>&1 < /dev/null & echo started";;
  status)
    out=$(timeout 60 $CONN ssh "tail -2 $F/score/env.log 2>/dev/null; echo env=\$(cat $F/vbench_env/.fh-ok 2>/dev/null) want=\$(sha256sum < $F/bin/score-requirements.txt | cut -c1-16) cache=\$(ls $F/vbench_cache/.fh-ok 2>/dev/null | wc -l)") || exit 255
    echo "$out"; e=$(grep -oP 'env=\K\S+' <<<"$out"); w=$(grep -oP 'want=\K\S+' <<<"$out")
    [ -n "$e" ] && [ "$e" = "$w" ] && grep -q 'cache=1' <<<"$out";;
  *) sed -n '2,12p' "$0"; exit 2;;
esac
