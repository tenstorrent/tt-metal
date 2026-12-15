#!/bin/bash
# check1895c.sh <scene>: the hash check of the cohort clips made again on yyz2-c21u08 (the lossless frames of the
# frozen clips were lost with yyz2-d30u08; owner's word 2026-12-15, message id 6290). Per row clip of the scene
# (seeds 45, 46; dense d5 and arm d0): sha256 of the re-made frames/<clip>.yuv on the box against the frozen clip's
# record (frames_sha256), of the re-made mp4 against box-sha256.txt (the frozen delivered clip), and the re-made
# record's audio, noise and latent hashes against the frozen record's. Reads the box, copies the small records to
# a-fl-acceptance/remake/ (the frozen clips/ and jobs/ are not touched), writes remake/<scene>.check.
# Exit 0: every hash equal (the re-made clips are the frozen ones, bit for bit). 1: one differs or is missing
# (rows to ltx-rt-mac, which decides; the clips are not used). 2: the box was not read.
set -uo pipefail
sc=${1:?scene}; L=t1895$sc-served
A=/home/smarton/fasth3/data/flash-sol/a-fl-acceptance; M=$A/remake; B=yyz2-c21u08; K=/mnt/raid/smarton/fasth3-c21u08/t1895
E="ssh -o BatchMode=yes -o ConnectTimeout=12"
mkdir -p $M/clips $M/jobs
timeout 240 rsync -a -e "$E" --exclude frames --exclude '*.npy' --exclude noise --exclude '*.mp4' $B:$K/out/$L $M/clips/ || { echo "check1895c: the records of $L were not copied"; exit 2; }
timeout 240 rsync -a -e "$E" --exclude '*.yuv' $B:$K/jobs/ $M/jobs/ || { echo "check1895c: the job logs were not copied"; exit 2; }
timeout 280 $E $B "cd $K/out/$L && nice -n 19 ionice -c3 sha256sum frames/*.yuv *.mp4" > $M/$sc.box-sha256.tmp 2> /dev/null || { echo "check1895c: the hashes of $L were not read"; exit 2; }
mv $M/$sc.box-sha256.tmp $M/$sc.box-sha256.txt
python3 -I - "$sc" "$A" <<'PY' > $M/$sc.check.tmp
import json, re, sys
sc, A = sys.argv[1], sys.argv[2]; L = f"t1895{sc}-served"; M = f"{A}/remake"
box = {p: h for h, p in (l.split() for l in open(f"{M}/{sc}.box-sha256.txt") if l.strip())}
old_mp4 = {p: h for h, p in (l.split() for l in open(f"{A}/box-sha256.txt") if l.strip())}
bad = 0
for s in (45, 46):
    for d in ("d5", "d0"):
        tok = f"{sc}s-n243-f6-e-s{s}-{d}"; clip = f"{L}-{tok}"
        old = json.load(open(f"{A}/clips/{L}/{clip}.json"))
        try: new = json.load(open(f"{M}/clips/{L}/{clip}.json"))
        except OSError: new = {}
        yuv = [h for p, h in box.items() if re.search(r"(^|[/-])" + re.escape(tok) + r"\.yuv$", p)]
        r = {"yuv": "missing" if not yuv else "equal" if yuv[0] == old["frames_sha256"] else "DIFFERS",
             "mp4": "missing" if f"{clip}.mp4" not in box else "equal" if box[f"{clip}.mp4"] == old_mp4.get(f"{L}/{clip}.mp4") else "DIFFERS"}
        for k in ("frames_sha256", "audio_sha256", "noise_sha256", "latent_sha256"):
            r[k] = "missing" if k not in new else "equal" if new[k] == old[k] else "DIFFERS"
        bad += any(v != "equal" for v in r.values())
        print(clip, " ".join(f"{k}={v}" for k, v in r.items()), "frames", (yuv or ["-"])[0][:16], "frozen", old["frames_sha256"][:16])
print(f"CHECK1895C {sc}:", "all four clips equal to the frozen ones (frames, mp4, sound, noise, latent)" if not bad else f"{bad} of 4 clips DIFFER or are missing")
sys.exit(1 if bad else 0)
PY
rc=$?; mv $M/$sc.check.tmp $M/$sc.check; cat $M/$sc.check; exit $rc
