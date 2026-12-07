#!/bin/bash
# task 1424: wait for a detached chain's rc file, then the rows of its labels (rows1424.sh under fasth3-cpu). With
# label S it also posts the `ROWS olderos-regress paths` line: clip paths and start-noise hashes (records, no verdict).
# usage: after1424.sh <rc file> <rows1424.sh arguments>
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1424; R=/home/smarton/fasth3/data/t1424
rc=$1; shift
while [ ! -e "$rc" ]; do sleep 30; done
echo "AFTER1424 $(date) chain rc $(cat "$rc")"
cd $P || exit 3
harness/bin/fasth3-cpu bash $D/rows1424.sh "$@"
case " $* " in
  *" S "*)
    [ -s $R/out/S/renders.jsonl ] || { echo "AFTER1424 no S renders: no paths line"; exit 0; }
    ttp note "$(/home/smarton/fasth3/tt-metal/python_env/bin/python -I - $R/out/S/renders.jsonl <<'PY'
import json, sys
CL = "/home/smarton/fasth3/private/blur-olderos/regress/clips"
recs = {}
for line in open(sys.argv[1]):
    if line.strip():
        r = json.loads(line)
        recs[r["name"]] = r
parts = []
for name, r in recs.items():
    n = r.get("noise_sha256") or [{}]
    parts.append("%s/%s.mp4 (diff video %s-diff.mp4; blx04 job %s) video noise %s, audio noise %s" % (
        CL, name, name, r.get("job"), n[0].get("video"), n[0].get("audio")))
print("ROWS olderos-regress paths: old Eros as served (S: file q7a, one pass, 4 forwards, Euler; start picture ex4, "
      "1344x768) on today's ltx-rt https://github.com/tenstorrent/tt-metal/commit/74d30a3909cd , box blx04, rendered "
      "12-07 PST. Clips are the raw export (x264 veryfast crf 17 from the job's yuv420 frames, no filter). "
      + "; ".join(parts) + ". Each hash is the first 16 hex digits of sha256 over the float32 bytes of the drawn "
      "noise tensor (pipeline draw_request_latents), for task 1417's CPU twin. Lossless frames: "
      "/home/smarton/fasth3/data/t1424/out/S/<name>.yuv. No verdict in this line.")
PY
)" 2>&1 | tail -1 | cut -c1-160 ;;
esac
