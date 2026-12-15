#!/bin/bash
# task 1870: stage the matched forward on yyz2-d26u08: the 19 arrays + meta.json + SHA256SUMS of device job 383's dump that
# ref1870.py --match-dump reads, a SHA256SUMS.staged over them, and the two scripts. Copies only; starts nothing.
# A rerun is safe (rsync skips what is there). Exit 75: the box did not answer or a copy did not end.
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1870; TTP=$R/tt-project/harness/bin/ttp
D=/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/job-dump/p1/dump; K=/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/stage-match
BOX=yyz2-d26u08; T=/home/smarton/fasth3-t1870; RS="ssh -o BatchMode=yes -o ConnectTimeout=15"
FILES="meta.json request-video-rows-v0.npy request-audio-rows-v0.npy cond-video-short-v0.npy R-in-v.npy R-in-a.npy
R-voice-consumed.npy R-voice-fed.npy prompt-embeds-v0.npy text-token-tags.npy layout-position_ids.npy layout-token_tags.npy
layout-video_indices.npy layout-audio_indices.npy layout-text_indices.npy D-vel-v.npy R-vel-v.npy D-vel-a.npy R-vel-a.npy"
rm -rf $K; mkdir -p $K/dump-p1 $K/bin
for f in $FILES SHA256SUMS; do [ -s $D/$f ] || { echo "STOP: $D/$f is missing"; exit 2; }; ln $D/$f $K/dump-p1/$f || cp $D/$f $K/dump-p1/$f; done
# the staged list: the dump's own lines for these files (the dump hashed 71 of 71 to it on this host), plus SHA256SUMS itself
: > $K/dump-p1/SHA256SUMS.staged
for f in $FILES; do
  l=$(grep -E "  (\./)?$f\$" $D/SHA256SUMS | sed 's|  \./|  |'); [ -n "$l" ] || { echo "STOP: $f is not in the dump's SHA256SUMS"; exit 2; }
  echo "$l" >> $K/dump-p1/SHA256SUMS.staged
done
(cd $K/dump-p1 && sha256sum SHA256SUMS >> SHA256SUMS.staged && nice -n 19 sha256sum -c --quiet SHA256SUMS.staged) || { echo "STOP: the staged files do not hash here"; exit 6; }
cp $C/ref1870.py $C/cpujob1870.sh $C/guard1870.sh $K/bin/
(cd $K/bin && sha256sum ref1870.py cpujob1870.sh guard1870.sh > ../BIN.sha256)
timeout 60 $RS $BOX "mkdir -p $T/dump-p1" || exit 75
timeout 100 $TTP copy -- rsync -a --timeout=60 -e "$RS" $K/bin/ $BOX:$T/bin/ || exit 75
timeout 100 $TTP copy -- rsync -a --timeout=60 -e "$RS" $K/BIN.sha256 $BOX:$T/BIN-match.sha256 || exit 75
timeout 1500 $TTP copy -- rsync -a --partial --timeout=120 --rsync-path="nice -n 19 rsync" -e "$RS" $K/dump-p1/ $BOX:$T/dump-p1/ || exit 75
timeout 200 $RS $BOX "cd $T/dump-p1 && nice -n 19 sha256sum -c --quiet SHA256SUMS.staged && cd $T/bin && sha256sum -c --quiet ../BIN-match.sha256 \
  && echo \"STAGED ok: \$(ls $T/dump-p1 | wc -l) files, \$(du -sm $T/dump-p1 | cut -f1) MB\"" || { echo "STOP: the box's copy does not hash"; exit 6; }
