#!/bin/bash
# tell1140.sh: the wake step of task #1140, model-free.
#   tell1140.sh --probe   read-only: exit 0 when a clip is not told yet or something waits for a model's judgement,
#                         else print what it waits on and exit 1 (the hand-off's retry_when).
#   tell1140.sh           run inside a wake: sends each new clip's path once (ttp note + ttp notify, which goes out when
#                         that run ends), marks it under told/, then prints one JUDGE line per thing a model must read.
# Markers in $R/told: <clip name> (told), JUDGED-A (full-steps legs read), JUDGED-BC (adapter clips read), JUDGED-land, JUDGED-ref,
# JUDGED-build, JUDGED-safety, JUDGED-cut, FAIL-<chain> (a failed chain was handled), DEADLINE (epoch: wake a model anyway).
# A model that has dealt with a JUDGE line touches its marker; nothing else clears one.
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1140; C=/home/smarton/fasth3/private/sulphur3/clips
PROBE=0; [ "$1" = --probe ] && PROBE=1
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
what() {  # a clip's name in plain words (as chain1140.sh)
  local b=$1 m w
  case ${b%%-*} in s3) m="Sulphur 3 (s3.safetensors)" ;; s3h) m="Sulphur 3 as a regular H3 folder" ;; s3lx) m="Sulphur 3 + LightX2V" ;;
    s3hf) m="Sulphur 3 + HyperFlow" ;; h3) m="base H3" ;; *) m=${b%%-*} ;; esac
  case $b in *-alley-*) w="the alley, text only" ;; *-ex4so-*) w="the hedgehog start frame (ex4), prompt in base H3's own format" ;; *-ex4s-*) w="the hedgehog start frame (ex4)" ;; *-c4-*) w="text cell (case 4)" ;; *) w=clip ;; esac
  # which tree and which switches: copied from the clip's job records by switch1140.py, never typed here
  w="$w, $(python3 -I $D/switch1140.py --short $b 2>/dev/null || echo 'switches not read from the job record')"
  echo "$m, $w, $(echo $b | sed -n 's/.*-\(6\|10\)-f\([0-9]*\)-.*-s\([0-9]*\)$/\1 s 1344x768, \2 forwards, seed \3/p')"
}
row() {  # job, tree, shift and start noise of a clip, from the index
  python3 -I - "$C/index.jsonl" "$1" <<'PY'
import json, sys
r = None
for line in open(sys.argv[1]):
    x = json.loads(line)
    if x.get("name") == sys.argv[2]:
        r = x
if r is None:
    print("no index row yet")
else:
    n = (r.get("noise_sha256") or [{}])[0]
    print("blx04 job %s, tree %s, shift %s video / %s audio, start noise sha256 video %s audio %s" % (
        r.get("job"), str(r.get("commit"))[:12], r.get("video_shift"), r.get("audio_shift"), n.get("video"), n.get("audio")))
PY
}
merged() {  # the adapter target counts the label's load records give (a job that reads the converted weights back gives none)
  python3 -I - "$@" <<'PY'
import json, sys, os
out = []
for f in sys.argv[1:]:
    if not os.path.exists(f):
        continue
    for line in open(f):
        try:
            x = json.loads(line)
        except ValueError:
            continue
        if x.get("kind") == "load" and x.get("merged_targets") is not None:
            out.append("%s (job %s)" % (x["merged_targets"], x.get("job")))
print(", ".join(dict.fromkeys(out)) or "not recorded")
PY
}
done_of() { cat $D/$1.done 2>/dev/null; }
settled() { [ -e $D/$1.done ] || grep -qE " $1 (skipped|not started)" $D/seq.log 2>/dev/null; }
judge() {  # the JUDGE lines that are due
  local c
  ls $D/*.safety_stop > /dev/null 2>&1 && [ ! -e $R/told/JUDGED-safety ] && echo "JUDGE safety: a device fault is recorded ($(ls $D/*.safety_stop | head -1)): read it, the chains have stopped"
  [ -e $D/build1140.done ] && [ "$(cat $D/build1140.done)" != 0 ] && [ ! -e $R/told/JUDGED-build ] && echo "JUDGE build: build1140.sh ended $(cat $D/build1140.done): quote its log, no landing-head run"
  for c in s3mw s3aa s3ae s3me s3lx s3hf s3ln s3sw s3sr s3tf s3th; do
    [ $c = s3sw ] && [ "$(done_of $c)" = 16 ] && continue  # planned: its one job converts the weights and keeps what fits
    [ -e $D/$c.done ] && [ "$(done_of $c)" != 0 ] && [ ! -e $R/told/FAIL-$c ] && echo "JUDGE chain $c ended $(done_of $c): $(tail -1 $D/$c.results 2>/dev/null)"
  done
  settled s3mw && settled s3aa && settled s3ae && settled s3me && [ ! -e $R/told/JUDGED-A ] && echo "JUDGE A: the full-steps legs (main, speed defaults off, tree defaults) are all in: three-leg compare, page, TABLE.txt"
  [ -e $D/s3sw.done ] && [ -e $D/s3sr.done ] && [ ! -e $R/told/JUDGED-cut ] && echo "JUDGE cut: the seed 42, seed 43 and base-format-prompt clips are in (s3sw $(done_of s3sw), s3sr $(done_of s3sr)): scene detector, stills, the two windows, page rows, o425 milestone s3-cut-seeds"
  settled s3lx && settled s3hf && [ ! -e $R/told/JUDGED-BC ] && echo "JUDGE BC: the LightX2V and HyperFlow clips are in: read them, page, TABLE.txt"
  [ -e $D/land1140.done ] && [ ! -e $R/told/JUDGED-land ] && echo "JUDGE land: the landing-head device run ended $(cat $D/land1140.done): read the clip, then the size check and ttp push"
  # the reference is judged with its device twins (chains s3tf: the single file, s3th: the folder; clips under $R/twin),
  # or without them once the time in told/REF-BY has passed
  [ -e $D/ref1140.done ] && [ ! -e $R/told/JUDGED-ref ] && { { [ -e $D/s3tf.done ] && [ -e $D/s3th.done ]; } || [ "$(date +%s)" -ge "$(cat $R/told/REF-BY 2>/dev/null || echo 0)" ]; } &&
    echo "JUDGE ref: the CPU reference of Sulphur 3 + LightX2V (ref1140.sh, authors' code, 448x256) ended $(cat $D/ref1140.done), twins s3tf $(done_of s3tf) s3th $(done_of s3th) (empty: still in line): read $R/ref-s3lx-ex4 beside task #1124's base H3 reference and the twins under $R/twin (NOTES.md)"
  [ -s $R/told/DEADLINE ] && [ "$(date +%s)" -ge "$(cat $R/told/DEADLINE)" ] && echo "JUDGE deadline: nothing new since the deadline: see why (broker line, chains, seq.log)"
  return 0
}
new=""; for c in $C/*.mp4; do [ -e "$c" ] || continue; b=$(basename $c .mp4); [ -e $R/told/$b ] || new="$new $b"; done
if [ $PROBE = 1 ]; then
  j=$(judge)
  if [ -n "$new" ] || [ -n "$j" ]; then echo "task #1140: to tell:${new:- none}; $(echo "$j" | grep -c JUDGE) to judge"; exit 0; fi
  echo "task #1140 waits on blx04's line: chains alive: $(for c in s3mw s3aa s3ae s3me s3lx s3hf s3ln s3sw s3sr s3tf s3th; do { [ -e $D/$c.out ] || [ -e $D/spec-$c.txt ]; } && [ ! -e $D/$c.done ] && printf '%s ' $c; done); told $(ls $R/told | grep -c '^s3')"; exit 1
fi
mkdir -p $R/told
for b in $new; do
  extra=""
  case $b in
    s3hf-*) extra=" HyperFlow: it ran on the folder copy of Sulphur 3 with all its targets merged at strength 1 (targets merged, of 316: $(merged $R/out/s3hf.d/setup.jsonl)); its 4 time-embedder targets are merged onto base H3's time embedder, which Sulphur 3 keeps (its 8-wide table equals it within 2.14e-4)." ;;
    s3lx-*) extra=" LightX2V: merged in the tree onto the folder copy of Sulphur 3 at strength 1 (targets merged, of 312: $(merged $R/out/s3lx.d/setup.jsonl $R/out/s3lx/setup.jsonl))." ;;
  esac
  # the page's scene detector on the clip (cut1140.py, CPU, one process through fasth3-cpu): the cut's time or none, two stills
  mkdir -p $R/cut
  cut=$( (cd $R/tmp && timeout 270 /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $D/cut1140.py $C/$b.mp4 /home/smarton/fasth3/private/sulphur3/pages/cut) 2> $R/cut/$b.err | grep '^CUT ' | tail -1 | sed "s/^CUT $b: //")
  if [ -n "$cut" ]; then echo "$cut" > $R/cut/$b.txt; cut=" By script, ${cut}."; else cut=" The scene detector did not run on it ($R/cut/$b.err)."; fi
  case $b in s3-ex4s-10-f49-d-s44) ;; *-ex4s*-10-f49-*) cut="$cut For comparison: s3-ex4s-10-f49-d-s44 (our tree, seed 44, the case prompt as it was) cuts at 4.75 s." ;; esac
  M="task #1140: new Sulphur 3 clip, $(now): $C/$b.mp4 ($(what $b); $(row $b)). $(python3 -I $D/switch1140.py --line $b 2>/dev/null | sed 's/^s/S/').$extra$cut No person or model has looked at it yet; crops and the page follow."
  ttp note "$M" > /dev/null 2>&1; ttp notify --severity normal "$M" > /dev/null 2>&1; touch $R/told/$b; echo "TOLD $b: $M"
  ttp obligation progress o425 "$(now): clip kept and sent: $C/$b.mp4 ($(what $b)).$cut" > /dev/null 2>&1
done
if [ -s $D/clean1140.freed ]; then n=$(wc -l < $D/clean1140.freed); m=$(cat $R/told/FREED 2>/dev/null || echo 0)
  if [ "$n" -gt "$m" ]; then F="task #1140 disk: weight caches of finished legs deleted from /home/smarton/fasth3/data/t1140 (time, leg, path, size): $(tail -n +$((m + 1)) $D/clean1140.freed | tr '\n' ';') /home has $(df --output=avail -BG /home | tail -1 | tr -d ' ') free"
    ttp note "$F" > /dev/null 2>&1; echo $n > $R/told/FREED; echo "NOTED $F"; fi; fi
judge
