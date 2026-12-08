#!/bin/bash
# Task 1456, CPU only: the rows of RULE-port.txt and its addenda (/home/smarton/fasth3/private/flash/) from the clips
# of blx04 jobs 675 and 684 (arm S flashs2, arm O flasho2) against the author's clip of task 1445 (flasha1).
# One fasth3-cpu process at a time; writes only under /home/smarton/fasth3/data/t1456/post. A rerun skips what exists.
# Launch: ttp detach --cores 4 post1456 -- bash /home/smarton/fasth3/tt-metal/tt-project/t1456/post1456.sh
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg
M5=$T/t1345/measure1345.py
FR=/home/smarton/fasth3/data/t1444/frames
S=/home/smarton/fasth3/data/t1444/out/flashs2
O=/home/smarton/fasth3/data/t1444/out/flasho2
A=/home/smarton/fasth3/data/t1445/out/flasha1
R=/home/smarton/fasth3/data/t1456/post
E=ex4s-n243-f6-e-s44
mkdir -p "$R"/{clips,dark,steps,log,fr,tmp}
fail=0
log() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S') $*" | tee -a "$R/log/post.log"; }

# frames and sound of one clip under the name steps1429.py reads (<name>.yuv, <name>.aud.npy), as links in $R/fr
lnk() { ln -sf "$1/frames/$2.yuv" "$R/fr/$2.yuv"; ln -sf "$1/frames/$2.audio.npy" "$R/fr/$2.aud.npy"; }
lnk "$S" "flashs2-$E"; lnk "$O" "flasho2-$E"; lnk "$A" "flashA-$E"
for s in 44 42 43; do lnk "$S" "flashs2-mos-n243-f6-t-s$s"; done

# rule 5.2: the denoised video latent of O (and of S) against the author's
if [ ! -s "$R/latent.json" ]; then
    "$CPU" "$PY" -I - "$O/flasho2-$E.rows.npy" "$S/flashs2-$E.rows.npy" "$A/flashA-$E.rows.npy" > "$R/tmp/latent.json" 2>> "$R/log/latent.err" <<'EOF' \
        && mv "$R/tmp/latent.json" "$R/latent.json" || { log "FAILED latent"; fail=1; }
import json, sys
import numpy as np
o, s, a = (np.load(p).astype(np.float64).ravel() for p in sys.argv[1:4])
pcc = lambda x, y: round(float(np.corrcoef(x, y)[0, 1]), 5)
print(json.dumps({"shape": list(np.load(sys.argv[1], mmap_mode="r").shape), "pcc_O_vs_A": pcc(o, a), "pcc_S_vs_A": pcc(s, a),
                  "pcc_S_vs_O": pcc(s, o), "mean_O": round(float(o.mean()), 5), "mean_A": round(float(a.mean()), 5),
                  "std_O": round(float(o.std()), 5), "std_A": round(float(a.std()), 5)}))
EOF
fi
log "latent $(head -c 400 "$R/latent.json" 2>/dev/null)"

# rules 5.3, 5.4 (O against A), 5.5 (S against O), S against A, and row H (the text clips, each against itself)
steps() { # NAME FIRST.yuv ARM.yuv START LAST
    [ -s "$R/steps/$1.json" ] && return 0
    "$CPU" "$PY" -I "$T/t1429/steps1429.py" rows "$R/tmp/$1.json" "$2" "$3" "$4" "$5" >> "$R/log/steps.log" 2>&1 </dev/null \
        && mv "$R/tmp/$1.json" "$R/steps/$1.json" || { log "FAILED steps $1"; fail=1; }
}
steps O-vs-A "$R/fr/flashA-$E.yuv" "$R/fr/flasho2-$E.yuv" "$FR/ex4-first.png" "$FR/ex4-last.png"
steps S-vs-O "$R/fr/flasho2-$E.yuv" "$R/fr/flashs2-$E.yuv" "$FR/ex4-first.png" "$FR/ex4-last.png"
steps S-vs-A "$R/fr/flashA-$E.yuv" "$R/fr/flashs2-$E.yuv" "$FR/ex4-first.png" "$FR/ex4-last.png"
for s in 44 42 43; do
    y=$R/fr/flashs2-mos-n243-f6-t-s$s.yuv
    steps "S-mos-s$s" "$y" "$y" - -
done
log "steps done"

# row Y: mean luma at frames 8, 24 and 120 of the raw export, the way task 1445 read the author's clip
for n in "flashs2-$E" "flasho2-$E"; do
    c=$R/clips/$n-raw.mp4
    if [ ! -s "$c" ]; then
        "$CPU" "$PY" -I "$M5" export "$R/fr/$n.yuv" "$FR/ex4-first.png" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null \
            || { log "FAILED export $n"; fail=1; continue; }
    fi
    [ -s "$R/dark/$n-raw.txt" ] || { env T1419=1 "$CPU" "$PY" -I "$CHAT/dark.py" "$PIC" "$c" > "$R/tmp/$n.dark.txt" 2>> "$R/log/dark.err" </dev/null \
        && mv "$R/tmp/$n.dark.txt" "$R/dark/$n-raw.txt" || { log "FAILED dark $n"; fail=1; }; }
done
# the old head's arm S (flashs1, blx04 job 642, head 8dd303a1d6d0: the two times embedded on the host, as the author's
# code does) beside this head's: does the on-device mix move the clip, and was the old head as far from A
S1=/home/smarton/fasth3/data/t1444/out/flashs1
lnk "$S1" "flashs1-$E"
if [ ! -s "$R/latent1.json" ]; then
    "$CPU" "$PY" -I - "$S1/flashs1-$E.rows.npy" "$S/flashs2-$E.rows.npy" "$O/flasho2-$E.rows.npy" "$A/flashA-$E.rows.npy" > "$R/tmp/latent1.json" 2>> "$R/log/latent.err" <<'EOF' \
        && mv "$R/tmp/latent1.json" "$R/latent1.json" || { log "FAILED latent1"; fail=1; }
import json, sys
import numpy as np
s1, s2, o, a = (np.load(p).astype(np.float64) for p in sys.argv[1:5])
pcc = lambda x, y: round(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]), 5)
out = {"pcc_S1_vs_A": pcc(s1, a), "pcc_S1_vs_S2": pcc(s1, s2), "pcc_S1_vs_O": pcc(s1, o)}
# per-channel mean of each arm minus A's: a level shift shows here, noise does not
for k, x in (("S1", s1), ("S2", s2), ("O", o)):
    d = (x - a).mean(axis=0)
    out[f"chan_mean_diff_{k}_minus_A"] = {"abs_mean": round(float(np.abs(d).mean()), 5), "max": round(float(np.abs(d).max()), 5),
                                           "at": int(np.abs(d).argmax()), "all_mean": round(float((x - a).mean()), 5)}
d = (s2 - s1).mean(axis=0)
out["chan_mean_diff_S2_minus_S1"] = {"abs_mean": round(float(np.abs(d).mean()), 5), "max": round(float(np.abs(d).max()), 5)}
print(json.dumps(out))
EOF
fi
log "latent1 $(head -c 900 "$R/latent1.json" 2>/dev/null)"
steps S1-vs-A "$R/fr/flashA-$E.yuv" "$R/fr/flashs1-$E.yuv" "$FR/ex4-first.png" "$FR/ex4-last.png"
steps S2-vs-S1 "$R/fr/flashs1-$E.yuv" "$R/fr/flashs2-$E.yuv" "$FR/ex4-first.png" "$FR/ex4-last.png"
n=flashs1-$E; c=$R/clips/$n-raw.mp4
[ -s "$c" ] || "$CPU" "$PY" -I "$M5" export "$R/fr/$n.yuv" "$FR/ex4-first.png" "$R/clips" --arms raw >> "$R/log/export.log" 2>&1 </dev/null || { log "FAILED export $n"; fail=1; }
[ -s "$R/dark/$n-raw.txt" ] || { env T1419=1 "$CPU" "$PY" -I "$CHAT/dark.py" "$PIC" "$c" > "$R/tmp/$n.dark.txt" 2>> "$R/log/dark.err" </dev/null \
    && mv "$R/tmp/$n.dark.txt" "$R/dark/$n-raw.txt" || { log "FAILED dark $n"; fail=1; }; }
log "post1456 done fail=$fail"
exit $fail
