#!/bin/bash
# fix1806.sh <run dir>: task 1806. The measure's ECAPA load reads the checkpoints through the Hugging Face cache
# (dl-ecapa/hyperparams.yaml: pretrained_path speechbrain/spkrec-ecapa-voxceleb); on yyz2-c31u02 that is the login's
# ~/.cache, which the copy did not carry. Build the same cache entry inside our folder on yyz2-c21u08 from dl-ecapa's
# own files (links, no download; sha256 equal to the cache on yyz2-c31u02), then run the proof clip with HF_HOME on it.
P=/home/smarton/fasth3/tt-metal/tt-project; TTP=$P/harness/bin/ttp
D=$1; R=/mnt/raid/smarton/fasth3-t1735; W=$R/proof-t1806
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
RECORD=0.7694; V=0f99f2d0ebe89ac095bcc5903c4dd8f72b367286
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S %Z') $*"; }
cd /home/smarton/fasth3/tt-metal || exit 2
l=$($SSH yyz2-c21u08 "cut -d' ' -f1 /proc/loadavg"); say "load on yyz2-c21u08 $l"
[ -n "$l" ] && [ "${l%.*}" -lt 48 ] || { say "load too high or no answer"; exit 75; }
t0=$(date +%s)
$TTP lock --cpu --timeout 240 yyz2-c21u08 -- timeout 600 $SSH yyz2-c21u08 "
M=$R/hf-home/hub/models--speechbrain--spkrec-ecapa-voxceleb; S=\$M/snapshots/$V
mkdir -p \$M/refs \$S && printf %s $V > \$M/refs/main || exit 7
for f in classifier.ckpt embedding_model.ckpt label_encoder.txt mean_var_norm_emb.ckpt; do ln -sfn $R/dl-ecapa/\$f \$S/\$f || exit 7; done
cd \$S && sha256sum -c - <<'EOF' || exit 7
fd9e3634fe68bd0a427c95e354c0c677374f62b3f434e45b78599950d860d535  classifier.ckpt
0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2  embedding_model.ckpt
e13c3a167bb4112685670ee896d20e2b565af16b3a4ceeaa8689fa4d22adb8b9  label_encoder.txt
cd70225b05b37be64fc5a95e24395d804231d43f74b2e1e5a513db7b69b34c33  mean_var_norm_emb.ckpt
EOF
rm -rf $W/work/ecapa-run $W/measures-proof.jsonl; mkdir -p $W/work && cd $W/work || exit 7
export HF_HOME=$R/hf-home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
nice -n 19 $R/venv/bin/python -I $R/scripts/measure1735.py clips $R/set $R/dl-ecapa $R/dl-whisper $W/work $W/clips/proof $W/measures-proof.jsonl > $W/measure-proof.log 2>&1; echo measure rc=\$?
tail -5 $W/measure-proof.log | cut -c1-400; ls -la $W/work/ecapa-run | cut -c1-200; find $R/hf-home | wc -l; cat /proc/loadavg"
rc=$?; say "measure took $(($(date +%s) - t0)) s (lock+ssh rc=$rc)"
$SSH yyz2-c21u08 "cat $W/measures-proof.jsonl" > "$D/measures-proof.jsonl" || exit 8
/usr/bin/python3 -I - "$D/measures-proof.jsonl" $RECORD <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rec = float(sys.argv[2])
r = rows[-1] if rows else {}
sa = r.get("sA")
ok = sa is not None and abs(sa - rec) <= 0.005
print("PROOF name=%s sA=%s record=%s diff=%s sB=%s sA_whole=%s wer_line=%s %s" % (
    r.get("name"), sa, rec, None if sa is None else round(sa - rec, 4), r.get("sB"), r.get("sA_whole"), r.get("wer_line"),
    "ok" if ok else "BAD"))
sys.exit(0 if ok else 9)
EOF
