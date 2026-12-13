#!/bin/bash
# eq1736.sh [--after <sw1736 rc file>] <arm> ...: flicker and pulse on equal encodes (message id 5185). First+last case.
# Each raw export (crf 17, the delivered clip) of arm and stock is re-encoded with the same x264 line at crf 23 (about
# what Console delivers), then method.py (static_text, static_leaves) and pulse1432.py (still amp) read the crf 23 clip.
# Out: post/eq23/{clips,method,pulse}/ and the table post/eq23/EQ-<arm>.txt (as delivered beside crf 23). Resumes.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/flash-sol/post; E=$D/eq23
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; PULSE=$T/t1438/pulse1432.py; C=ex4s-n243-fx-e
X264="-c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') eq1736: $*"; }
AFTER=""; SWLOG=""
if [ "${1:-}" = --after ]; then AFTER=$2; SWLOG=${2%.rc}.log; shift 2; fi   # per arm: wait for its SW1736_TABLE line, or the chain's end
mkdir -p $E/clips $E/method $E/pulse $E/tmp
one() {   # <arm dir label> <clip label>: crf 23 clip, then the two reads
    local src=$D/fl1736-$1-vs-fl1736-stock/clips/fl1736-$2-$3-raw.mp4 n=fl1736-$2-$3 c
    c=$E/clips/$n-crf23.mp4
    [ -s "$src" ] || { say "MISSING $src"; return 1; }
    [ -s "$c" ] || { $CPU ffmpeg -v error -y -threads 4 -i "$src" $X264 -an "$E/tmp/$n.mp4" && mv "$E/tmp/$n.mp4" "$c"; } || { say "FAILED encode $n"; return 1; }
    [ -s "$E/method/$n.json" ] || { $CPU "$PY" -I "$CHAT/method.py" "$PIC" "$E/tmp/$n.json" "$c" > "$E/tmp/$n.method.out" 2>&1 && mv "$E/tmp/$n.json" "$E/method/$n.json"; } || { say "FAILED method $n"; return 1; }
    echo "$n|HyperFlow Flash $2|6|$c" > "$E/tmp/$n.list"
    [ -s "$E/pulse/$n.jsonl" ] || { $CPU "$PY" -I "$PULSE" read "$E/tmp/$n.jsonl" "$E/tmp/$n.list" > "$E/tmp/$n.pulse.out" 2>&1 && mv "$E/tmp/$n.jsonl" "$E/pulse/$n.jsonl"; } || { say "FAILED pulse $n"; return 1; }
}
bad=0
for a in "$@"; do
    f=0
    if [ -n "$AFTER" ]; then
        n=0; until grep -q "SW1736_TABLE $a " "$SWLOG" 2> /dev/null || [ -e "$AFTER" ] || [ $n -ge 240 ]; do sleep 30; n=$((n + 1)); done
        say "EQ1736_GO $a after $((n / 2)) min"
    fi
    for s in 42 43 44; do one "$a" stock "$C-s$s" || f=1; one "$a" "$a" "$C-s$s" || f=1; done
    "$PY" -I - "$a" > "$E/EQ-$a.txt" 2> "$E/tmp/EQ-$a.err" <<'PYEOF' || f=1
import json, sys
a = sys.argv[1]; D = "/home/smarton/fasth3/data/flash-sol/post"; C = "ex4s-n243-fx-e"
def m(path):
    j = json.load(open(path)); j = j[0] if isinstance(j, list) else j
    return j["static_text"], j["static_leaves"]
def p(path):
    return json.loads(open(path).readline())["still"]["amp"]
print(f"EQ fl1736-{a} against fl1736-stock, first+last, arm / stock per seed 42 | 43 | 44")
print("as delivered = the raw export, libx264 veryfast crf 17; crf 23 = that clip re-encoded with the same line at crf 23")
rows = {"flicker sign text": [], "flicker leaves": [], "pulse still amp": []}
for enc in ("as delivered (crf 17)", "re-encoded (crf 23)"):
    cells = {k: [] for k in rows}
    for s in (42, 43, 44):
        v = {}
        for l in (a, "stock"):
            n = f"fl1736-{l}-{C}-s{s}"
            if enc.startswith("as"):
                t, lv = m(f"{D}/fl1736-{a}-vs-fl1736-stock/method/{n}-raw.json"); am = p(f"{D}/fl1736-{a}-vs-fl1736-stock/pulse/{n}.jsonl")
            else:
                t, lv = m(f"{D}/eq23/method/{n}.json"); am = p(f"{D}/eq23/pulse/{n}.jsonl")
            v[l] = (t, lv, am)
        for i, k in enumerate(rows):
            cells[k].append(f"{v[a][i]:.3f} / {v['stock'][i]:.3f}")
    for k in rows:
        print(f"{k:20s} {enc:24s} " + " | ".join(cells[k]))
PYEOF
    say "EQ1736_ARM $a rc=$f: $(grep -c . "$E/EQ-$a.txt" 2> /dev/null) lines"; [ $f -eq 0 ] || bad=1
done
say "EQ1736_END bad=$bad"; exit $bad
