#!/bin/bash
# t1597, model-free: once the tip check chain (chain1597t: the proof clip on ltx-rt 2b2e9aef9905 with build-a29b7b89691c,
# through f201's broker) has ended, write its one line into $D/TIP.txt, put READY again and commit the copy.
#   tipdone1597.sh [rc file]    exit 1 while the chain runs; else 0 (TIP_EQUAL, TIP_DIFFER or TIP_NOT_PROVEN on stdout)
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1597
RC=${1:-$P/state/runs/6172/chain1597t.rc}; LOG=${RC%.rc}.log; R=${T1597_ROWS:-$D/ROWS-tip.txt}
[ -s $RC ] || { echo "tip chain still runs"; exit 1; }
rc=$(head -c 8 $RC | tr -dc 0-9); now=$(TZ=America/Toronto date '+%H:%M EST %m-%d')
if [ "$rc" = 0 ] && grep -aq '^BYTES_EQUAL' $R 2> /dev/null; then
  v=TIP_EQUAL
  python3 - $R "$now" > $D/TIP.txt.new <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")][1:]
def one(d):
    st = d["step_t"]; h = d.get("host") or {}
    load = next((h[k] for k in ("load1", "load_1m", "load") if k in h), None)
    return "%s %.2f s a call, forwards %.3f s each%s" % (d["job"], d["call_s"], (st[-1] - st[0]) / (len(st) - 1),
                                                         "" if load is None else ", load %.2f" % load)
print("Device check of the tip build (judged %s): the proof clip (Flash 10 s first + last, seed 44) ran on it through f201's broker and" % sys.argv[2])
print("  is BYTES_EQUAL to the blx04 twin on noise, latent, frames and audio in each job: " + "; ".join(one(d) for d in rows) + ".")
print("  Rows: /home/smarton/fasth3/data/t1597/ROWS-tip.txt. The kernels of that build are compiled in cache/jit.")
EOF
elif grep -aq '^BYTES_DIFFER' $R 2> /dev/null; then
  v=TIP_DIFFER
  { echo "Device check of the tip build (judged $now): NOT equal to the blx04 twin on f201: $(grep -a '^BYTES_DIFFER' $R | head -n 1 | cut -c1-200)"
    echo "  Until a job at the tip matches its own twin here, jobs at the tip go to the other lanes. Rows: $R"; } > $D/TIP.txt.new
else
  v=TIP_NOT_PROVEN
  { echo "Device check of the tip build (judged $now): not proven on f201, the check chain ended rc=$rc: $(tail -n 1 $LOG | cut -c1-200)"
    echo "  Until a job at the tip matches its own twin here, jobs at the tip go to the other lanes. Log: $LOG"; } > $D/TIP.txt.new
fi
[ -n "${T1597_TIPDONE_DRY:-}" ] && { echo "$v (dry)"; cat $D/TIP.txt.new; rm -f $D/TIP.txt.new; exit 0; }
mv $D/TIP.txt.new $D/TIP.txt
cd $P/.. || exit 0
tt-project/t1597/ready1597.sh put > $D/tipdone.put 2>&1 || { echo "$v, READY not put again: $(tail -n 1 $D/tipdone.put | cut -c1-160)"; exit 0; }
tt-project/harness/bin/tp-commit "tt-project: t1597 READY with the tip check's line ($v)" tt-project/t1597/READY > $D/tipdone.commit 2>&1
tt-project/harness/bin/ttp note "f201 tip check: $(head -n 2 $D/TIP.txt | tr -s ' \n' ' ' | cut -c1-600)" > /dev/null 2>&1
echo "$v $(tail -n 1 $D/tipdone.put | cut -c1-100) $(tail -n 1 $D/tipdone.commit | cut -c1-80)"
exit 0
