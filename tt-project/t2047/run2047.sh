#!/bin/bash
# Task 2047: the reader with the two new columns over task 2037's 12 clips and task 2003's 28 saved clips.
#   bash run2047.sh [pilot]      on yyz2-c31u02, CPU only (8 threads, nice 19). A rerun goes on from the rows it has.
# Writes $Q/read-t2037.jsonl, read-t2003.jsonl, read-t2003-long.jsonl and their .log files; prints one RUN line each.
R=/mnt/raid/smarton/fasth3-t1735; Q=$R/t2047
SHORT="The quick delivery arrives on Tuesday morning before the market opens."
LONG="The quick delivery arrives on Tuesday morning before the market opens, so please check the front door and sign for the boxes."
cd "$Q" || exit 3
one() {  # <out name> <line> <voice.wav> <label=path>...
  local name=$1 line=$2 voice=$3; shift 3
  T2003_LINE="$line" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 nice -n 19 "$R/venv/bin/python" -I "$Q/read2047.py" "$R" "$voice" \
    "$Q/read-$name.jsonl" "$@" >> "$Q/read-$name.log" 2>&1
  local rc=$?
  echo "RUN $name rc $rc rows $(grep -c . "$Q/read-$name.jsonl" 2>/dev/null) of $# $(date +%H:%M:%S)"
  [ $rc = 0 ] || tail -5 "$Q/read-$name.log" | cut -c1-300
  return $rc
}
spec() {  # <in dir> <labels...>: label=path with .npy or .wav, whichever is there (a missing one keeps .npy and fails in the reader)
  local d=$1 l; shift
  for l in "$@"; do if [ -s "$d/$l.wav" ]; then echo "$l=$d/$l.wav"; else echo "$l=$d/$l.npy"; fi; done
}
if [ "$1" = pilot ]; then
  one pilot "$SHORT" "$R/t2037/in/voice.wav" "voice-s42-plain=$R/t2037/in/voice-s42-plain.npy"; exit $?
fi
rc=0
a=(); for f in text voice; do for s in 42 43 44; do for k in plain cue; do a+=("$f-s$s-$k"); done; done; done
one t2037 "$SHORT" "$R/t2037/in/voice.wav" $(spec "$R/t2037/in" "${a[@]}") || rc=1
one t2003 "$SHORT" "$R/t2003/in/voice.wav" $(spec "$R/t2003/in" default fast lofi6 steve_raw voice_new voicepad voicerows \
  voicenofloor voicefix own43 own44 pad43 pad44 cv42 cv43 cv44 ct42 cf42 dn42 dn43 dn44 ct43 ct44 vf42 vf43 vf44) || rc=1
one t2003-long "$LONG" "$R/t2003/in/voice.wav" $(spec "$R/t2003/in" vl43 vl44) || rc=1
echo "RUN all rc $rc"
exit $rc
