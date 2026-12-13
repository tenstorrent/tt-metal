#!/bin/bash
# FastH3 task 1731, blx04 side, read-only on the records: the proof clip of yyz2-d35u02 against the same clip's records
# of trees that hold ltx-rt commit a3bcb6465a02 (the BALANCED all-gather matmul pins of this cell; blx04 job 343, the
# twin lane1731.sh compared with, is of a tree before it and differs by bytes for that reason). Each named record whose
# noise, latent, frames and sound hashes all equal both of the box's renders gets one BYTES_EQUAL_TIP row at the end of
# $D/PROOF.txt (once; a rerun adds nothing). Exit 0 with at least one row from each of the lanes yyz2-d30u08 and
# yyz2-c21u08, else 4 and nothing written.
set -u
D=/home/smarton/fasth3/data/t1731; X=/home/smarton/fasth3/data; C=ex4s-n243-f6-e-s44.json
grep -q '^BYTES_EQUAL_TIP' $D/PROOF.txt 2> /dev/null && { echo "tiptwin1731: rows already there"; exit 0; }
python3 -I - $D $D/out/flashon-d35p/flashon-d35p-$C $D/out/flashon-d35q/flashon-d35q-$C \
  yyz2-d30u08=$X/t1633/out/fl1633p/fl1633p-$C yyz2-c21u08=$X/t1633/out/fl1633l/fl1633l-$C \
  yyz2-d30u08=$X/t1652/lane-yyz2-d30u08/out/ss1652f0/ss1652f0-$C yyz2-d30u08=$X/t1661/out/fl1661w5/fl1661w5-$C <<'PY'
import json, os, sys
d, p, q, twins = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
def key(path):
    r = json.load(open(path))
    k = (json.dumps(r.get("noise_sha256"), sort_keys=True), r.get("latent_sha256"), r.get("frames_sha256"), r.get("audio_sha256"))
    assert all(k), path
    return k, r
kp, rp = key(p); kq, _ = key(q)
rows, lanes = [], set()
for t in twins:
    lane, path = t.split("=", 1)
    kt, rt = key(path)
    if kt == kp == kq:
        lanes.add(lane)
        rows.append("BYTES_EQUAL_TIP proof clip (both renders, tree %s) against %s (lane %s, tree %s, job %s): noise, latent %s, frames %s and sound %s all equal"
                    % (str(rp.get("tree"))[:12], path, lane, str(rt.get("tree"))[:12], rt.get("job"), kt[1][:16], kt[2][:16], kt[3][:16]))
if not {"yyz2-d30u08", "yyz2-c21u08"} <= lanes:
    print("tiptwin1731: no equal record from both lanes (%s)" % sorted(lanes)); sys.exit(4)
s = open(d + "/PROOF.txt").read()
open(d + "/PROOF.txt.new", "w").write(s.rstrip("\n") + "\n" + "\n".join(rows) + "\n")
os.rename(d + "/PROOF.txt.new", d + "/PROOF.txt")
print("tiptwin1731: %d rows written" % len(rows))
PY
