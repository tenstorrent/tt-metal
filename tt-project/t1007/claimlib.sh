# t1007: a cell runs on one box only (coordinator 20:17 PST 11-28: "whichever box takes it first, never on both").
# Both chains source this. try-<label> is held while a box submits; taken-<label> names the box whose job was accepted.
#   take <label> <box>     0: ours to submit now; 1: the other box has it
#   took <label> <box>     the job was accepted      gave_up <label> <box>   the submit was refused
CL=/home/smarton/fasth3/tt-metal/tt-project/t1007
owner() { cat $CL/taken-$1 2>/dev/null; }
take() {
  local i o
  for i in $(seq 90); do
    o=$(owner $1); [ -z "$o" ] || { [ "$o" = "$2" ]; return; }
    [ "$(cat $CL/try-$1 2>/dev/null)" != "$2" ] || return 0
    ( set -C; echo $2 > $CL/try-$1 ) 2>/dev/null && return 0
    sleep 20
  done
  return 1
}
took() { echo $2 > $CL/taken-$1; rm -f $CL/try-$1; }
gave_up() { [ "$(cat $CL/try-$1 2>/dev/null)" != "$2" ] || rm -f $CL/try-$1; }
