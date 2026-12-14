#!/bin/bash
# copy1806.sh pull | push | sums <c31|c21|relay>: task 1806, the voice-likeness measure of task 1735 (venv, dl-ecapa,
# dl-whisper, scripts, set) from yyz2-c31u02 over a scratch folder on the project host to yyz2-c21u08, same folder
# path so the venv's absolute paths hold. Nice 19, idle I/O, at most 50 MB/s. No device, no sudo.
#   ttp lock --shared yyz2-c31u02 -- bash copy1806.sh pull      ttp lock --cpu yyz2-c21u08 -- bash copy1806.sh push
P=/home/smarton/fasth3/tt-metal/tt-project; TTP=$P/harness/bin/ttp
R=/mnt/raid/smarton/fasth3-t1735; S=/home/smarton/fasth3/data/t1806-relay
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
PARTS="venv dl-ecapa dl-whisper scripts set"
RS=(rsync -a -z --partial --timeout=300 --bwlimit=50000 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
SUMS='cd "$0" && for d in venv dl-ecapa dl-whisper scripts set; do find $d -type f ! -path "*/__pycache__/*" -print0; done | LC_ALL=C sort -z | nice -n 19 ionice -c3 xargs -0 sha256sum'
case "$1" in
pull) mkdir -p $S; src=(); for d in $PARTS; do src+=("yyz2-c31u02:$R/$d"); done
  nice -n 19 ionice -c3 $TTP copy -- "${RS[@]}" "${src[@]}" $S/ ;;
push) $SSH yyz2-c21u08 "mkdir -p $R" || exit 3
  nice -n 19 ionice -c3 $TTP copy -- "${RS[@]}" "${@:2}" $S/ yyz2-c21u08:$R/ ;;
sums) case "$2" in
  c31) $SSH yyz2-c31u02 "bash -c '$SUMS' $R" ;;
  c21) $SSH yyz2-c21u08 "bash -c '$SUMS' $R" ;;
  relay) bash -c "$SUMS" $S ;;
  *) exit 2 ;; esac ;;
*) exit 2 ;;
esac
