#!/bin/bash
# blx04 side, run under `ttp lock --cpu yyz2-c21u08`: brings home what task 1764 keeps of its lane folder (the raw
# clips with sound, logs and small text files), checks the clips by sha256, writes the list of what goes, removes
# the lane folder (ledger entry 9952's undo) and closes the entry. Stops before the removal on any doubt.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
L=/mnt/raid/smarton/fasth3-c21u08/t1764
H=/home/smarton/fasth3/data/adapter-v12-scene2/lane-t1764
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
stop() {
  echo "CLEAN-STOP: $*"
  "$T/harness/bin/ttp" note "t1764 lane clean-up stopped before the removal: $*. Ledger entry 9952 stays open (lane folder $L on yyz2-c21u08); log tt-project/state/runs/7001/clean1764.log" || true
  exit 1
}
mkdir -p "$H" || stop "no home folder"
$SSH yyz2-c21u08 "test -d $L" || { r=$?; [ $r = 255 ] && stop "ssh to the lane failed"; echo "lane folder is gone already"; "$T/harness/bin/ttp" machines change close 9952; exit 0; }
$SSH yyz2-c21u08 "cd $L && find . -xdev \( -type f -o -type l \) -printf '%s %y %p\n' | sort -k3" > "$H/REMOVED-LIST.txt" || stop "the list failed"
$SSH yyz2-c21u08 "cd $L && sha256sum out/t1764v1[23]-served/*-lows-n*-f4-a-s4[23].mp4" > "$H/RAW-SHA256.txt" || stop "the sha256 of the raw clips failed"
[ "$(wc -l < "$H/RAW-SHA256.txt")" = 8 ] || stop "expected 8 raw clips, the lane has $(wc -l < "$H/RAW-SHA256.txt")"
timeout 900 rsync -a --partial --timeout=120 --max-size=60m --prune-empty-dirs --include='*/' \
  --include='*-lows-n*-f4-a-s4[23].mp4' --include='*.log' --include='*.txt' --include='*.json' --include='*.jsonl' \
  --include='*.sh' --include='*.py' --include='*.rc' --exclude='*' \
  -e "$SSH" "yyz2-c21u08:$L/" "$H/" || stop "the copy failed (rsync $?)"
(cd "$H" && sha256sum --quiet -c RAW-SHA256.txt) || stop "a raw clip at home differs from the lane's"
echo "COPIED: $(find "$H" -type f | wc -l) files, $(du -sx -BM "$H" | cut -f1) at $H; 8 raw clips match by sha256"
out=$($SSH yyz2-c21u08 bash -s < "$T/t1764/rmlane1764.sh" 2>&1); rc=$?
echo "$out"
[ $rc = 0 ] || stop "the removal refused or failed: $(echo "$out" | tail -1)"
"$T/harness/bin/ttp" machines change close 9952 || stop "the folder is removed but closing entry 9952 failed: close it by hand"
"$T/harness/bin/ttp" note "t1764 lane clean-up done: $(echo "$out" | tail -1); the raw clips with sound and the logs are at $H (8 clips match by sha256); ledger entry 9952 closed" || true
echo CLEAN-DONE
