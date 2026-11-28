#!/bin/bash
# final900.sh: every read-out the judging wake needs, in one file (CPU only, minutes; run when chain900 and chain900s's
# device jobs have ended; post900 may still be scoring): /home/smarton/fasth3/data/t900/post/final.txt
#   speed tables and reconcile lines per cell (time900.py, fasth3_ab.py | fasth3-reconcile), the replay table
#   (rep900.py: #904's saving, #905's model check), #904's e2e pair (sol22 text clips on base against c1 kernels),
#   the VBench and audio tables, the chains' results, and the sheet rebuilt with the last speed table.
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t900; R=/home/smarton/fasth3/data/t900; H=$G/tt-project/harness/bin
PY="$G/python_env/bin/python -I"; F=$R/post/final.txt; mkdir -p $R/post
{
  echo "== final900 $(TZ=America/Los_Angeles date '+%F %H:%M PST')"
  echo "== chains"; cat $D/chain900.results $D/chain900h.results $D/chain900s.results 2>/dev/null; echo "done markers: chain900=$(cat $D/chain900.done 2>/dev/null) chain900h=$(cat $D/chain900h.done 2>/dev/null) chain900s=$(cat $D/chain900s.done 2>/dev/null)"
  ls $D/*.safety_stop 2>/dev/null; echo "gate: $(tail -1 $D/gate.txt 2>/dev/null)"
  echo "== speed"; $PY $D/time900.py > $R/post/time.tmp 2> $R/post/time.err && mv $R/post/time.tmp $R/post/time.txt; cat $R/post/time.txt 2>/dev/null; cat $R/post/time.err
  $PY $D/time900.py --json > $R/post/time.json 2>/dev/null
  echo "== fasth3-reconcile per cell and arm (dense against the arm; parts forwards,set-up)"
  for c in $R/out/f243_*/results.jsonl; do for a in sol22 sol10 sol10np; do
    grep -q "\"arm\": \"$a\"" $c || continue
    echo "-- $(basename $(dirname $c)) $a: $($PY $D/fasth3_ab.py table $c --reconcile dense $a forwards,set-up 2>&1 | $H/fasth3-reconcile 2>&1 | tail -1; echo "rc=${PIPESTATUS[1]}")"
  done; done
  echo "== replay"; $PY $D/rep900.py $R/rep --json $R/post/rep.json 2>&1
  echo "== #904 e2e pair: sol22 text clips, base kernels (f243_t2v) against c1 kernels (f243_t2v_c1)"
  $PY - <<'PYEOF'
import json, os
R = "/home/smarton/fasth3/data/t900/out/"
def rows(cell):
    p = R + cell + "/results.jsonl"
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
a = {r["seed"]: r for r in rows("f243_t2v") if r["arm"] == "sol22" and r.get("mp4_md5")}
b = {r["seed"]: r for r in rows("f243_t2v_c1") if r["arm"] == "sol22" and r.get("mp4_md5")}
if not b:
    print("no clip on c1 kernels (the e2e set did not run)")
for s in sorted(set(a) & set(b)):
    print("seed %s: clip %.2f s -> %.2f s; video %s, audio %s; jobs %s -> %s; host load %s -> %s" % (
        s, a[s]["wall_s"], b[s]["wall_s"], "identical" if a[s]["mp4_md5"] == b[s]["mp4_md5"] else "DIFFERS",
        "identical" if a[s]["audio_md5"] == b[s]["audio_md5"] else "DIFFERS", a[s]["job"], b[s]["job"], a[s]["load1"], b[s]["load1"]))
PYEOF
  echo "== VBench (seeds: $(cat $R/vb/seeds.txt 2>/dev/null || echo "0 1"); lines left: $($PY $D/vblist900.py --stage))"; $PY $D/vbsum900.py 2>&1
  # audio, look and corner images of every clip on disk, all seeds (each skips what it has; post900 may still be
  # scoring). An on_pass_cmd has 600 s: wait at most 420 s here; a longer run goes on by itself and ends with
  # post/cpu.done, then rerun this script.
  rm -f $R/post/cpu.done
  ( setsid nohup bash -c "t=$R/post/cpu.$$; $H/fasth3-cpu $PY $D/audio900.py > \$t.a 2>&1 && mv \$t.a $R/post/audio.log; $H/fasth3-cpu $PY $D/frames900.py > \$t.f 2>&1 && mv \$t.f $R/post/frames.log; $H/fasth3-cpu $PY $D/corner900.py > $R/post/corner.log 2>&1; rm -f \$t.a \$t.f; date +%s > $R/post/cpu.done" > /dev/null 2>&1 & )
  for i in $(seq 84); do [ -e $R/post/cpu.done ] && break; sleep 5; done
  [ -e $R/post/cpu.done ] && echo "CPU steps done" || echo "CPU STEPS STILL RUNNING: rerun final900.sh once $R/post/cpu.done exists"
  echo "== audio"; tail -60 $R/post/audio.log 2>/dev/null
  echo "== first pass"; tail -12 $R/post/frames.log 2>/dev/null
  echo "== post"; tail -3 $R/post/steps.rc 2>/dev/null; tail -14 $R/post/corner.log 2>/dev/null; $PY $D/sheet900.py > $R/post/sheet.log 2>&1; echo "sheet rc=$? /home/smarton/fasth3/private/sol10-sheet/index.html"
} > $F.tmp 2>&1
mv $F.tmp $F; echo "final900: $(wc -l < $F) lines in $F"
