#!/bin/bash
# FastH3 task 1730, blx04 side: the NOT-USABLE marker of the yyz2-d26u08 lane (state, evidence, how to prove again, rules).
# Usage: notusable1730.sh show|put   (put: write it to the lane folder on the box and beside this script; never READY).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1730; BOX=yyz2-d26u08; T=/home/smarton/fasth3-d26u08
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
tail -n 3 $D/PROOF.txt 2>/dev/null | grep -q '^BYTES_DIFFER' || { echo "notusable1730: $D/PROOF.txt has no BYTES_DIFFER line: nothing written"; exit 4; }
TXT=$(cat <<EOT
NOT USABLE yyz2-d26u08 (host bh-glx-803-d26u08) for FastH3 device jobs: read 20:50 PST 12-12 by FastH3 task #1730,
  after Quad's release of 12-12. There is no READY file in this folder: no FastH3 job runs here until a proof clip
  equals its twin by bytes.
why: the box does not repeat its own output. Request: Flash 10 s 1344x768 first+last, seed 44, 6 forwards
  (clip ex4s-n243-f6-e-s44), tree ltx-rt ba296b215de6, build key f1d42f712847.
  proof job p1-044850 (20:48:55-20:50:41 PST, 109 s, 32 chips answered, the device opened, rc 0, clip 15.14 s at load 15.3):
    noise equal to the twin; latent 313793173aa364bd, frames 0ff16f8e516dd2d8, audio b8b0d9c66245ecaf
  twin, blx04 job 343 (blx04 gives these bytes in 7+ jobs, job 366 at this same commit):
    latent 9e4ba95f7a2ecf18, frames 0b9816e082610250, audio b0a8bb3af139fae6
  the four renders of this request in task #1730 (jobs c2-044643 and p1-044850, warm-up and row clip each) have four
    frame hashes: 72ba0b0de13f, dd46b408aba2, db66df1a3f25, 0ff16f8e516d. Same finding as task #1594 on 12-09.
  records: blx04 /home/smarton/fasth3/data/t1730/out/, PROOF.txt beside it; on the box $T/out/flashon-d26p/
to prove again after Quad's word (about 110 s on the device; the caches of this request are warm), from blx04 in the
  FastH3 project root:  T1730_PROOF_LABEL=flashon-d26q tt-project/t1730/lane1730.sh proof   then   tt-project/t1730/ready1730.sh put
  (a new label each time: a label with a record is not rendered again; the second writes READY and USABLE only when
  PROOF.txt ends with BYTES_EQUAL)
lane folder: $T (home folder, root disk). Nothing of ours is under /mnt/raid, and nothing goes there.
  tree ltx-rt ba296b215de6 at $T/tt-metal, Python at $T/venv: both from task #1594 (12-09), built and made on the box.
  Task #1730 installed and downloaded nothing on the box.
  weights there (sha256 equal to blx04's lists): HyperFlow Flash first+last (models/flash), base H3 with its transformer
  (models/minimax-h3), LightX2V 4-step fl2v and HyperFlow 8-step (models/lightx2v-h3-turbo).
  not there: the reference path (base H3 transformer_ref, LightX2V ref2v turbo, Flash ref2va), ErosMax v1t and its
  latent upscaler, Mystic.
rules on this box (a borrowed box; the owner's word of 12-12, message id 5096, and Quad's):
  - every device command under ttp lock $BOX (Quad takes the same lock); a device run lasts at most 600 s; never kill a job that is not yours
  - never reset, power-cycle or write to a chip; no sudo; no change to TDP, clock, PCIe caps (Quad's Gen4 cap stays), Vmin or
    the power bricks; a chip that does not read, a failed open or a hang goes to Quad by a note, with the evidence
  - no outside package or binary is brought onto the box: no apt, pip, conda, ffmpeg, static tool or other download run on the box;
    a tree and its Python come as FastH3's own built copy
  - no credential, key, token or login on the box
  - tree, env, caches, weights and results only under $T; nothing under /mnt/raid; Quad's folders (/mnt/raid/smarton/t15765, its tray-test
    files) and the bench folders /mnt/raid/smarton/ttp-bench-* are not touched
  - nothing is done to the data centre's telemetry pod (no stop, restart, exec or config change of any pod or container)
  - no encode on the box: compare clips by the hashes in the record; for an mp4 bring the frames off the box and encode on blx04 at nice 19
  - builds, copies and checksums at nice 19, never while a device job of ours holds the lock; write the box's 1-minute load beside every seconds row
EOT
)
echo "$TXT"
[ "${1:-show}" = put ] || exit 0
echo "$TXT" > $D/NOT-USABLE.txt.new && mv $D/NOT-USABLE.txt.new $D/NOT-USABLE.txt
cp $D/NOT-USABLE.txt $P/t1730/NOT-USABLE.new && mv $P/t1730/NOT-USABLE.new $P/t1730/NOT-USABLE
$SSH $BOX "test ! -e $T/READY" || { echo "notusable1730: a READY file is on the box: not mine to remove, stop"; exit 5; }
nice -n 19 rsync -a -e "$SSH" $D/NOT-USABLE.txt $BOX:$T/NOT-USABLE && echo "NOT_USABLE_PUT $BOX:$T/NOT-USABLE $(sha256sum < $D/NOT-USABLE.txt | cut -c1-12)"
