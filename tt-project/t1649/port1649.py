#!/usr/bin/env python3
# t1649 one-off: port job1598.sh's proven stop loop into a lane job body. Usage: port.py <1588|1593|1594> <in> <out>
import re, sys
n, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(src).read()
ref = open("/home/smarton/fasth3/tt-metal/tt-project/t1598/job1598.sh").read().split("\n")
a = next(i for i, l in enumerate(ref) if l.startswith("ms() ")); b = next(i for i, l in enumerate(ref) if l.startswith("nap() "))
helpers = ref[a : b + 1]
assert len(helpers) == 6 and helpers[1].startswith("caught() "), helpers
helpers[5] = helpers[5].replace("the broker's SIGTERM", "a SIGTERM to this body")


def sub(old, new, count=1):
    global s
    assert s.count(old) == count, (old, s.count(old))
    s = s.replace(old, new)


sub(
    "# No reset, no chip write, no sudo. 570 s at most: the driver stops at its deadline (exit 7 = send it again,\n"
    "# the clips done and the caches stay), `timeout` ends it 25 s later, and only this job's own pid is ever signalled.\n",
    f"#   ... job{n}.sh stop <tag>  (stops that running job: SIGTERM to its job body only, which stops its driver)\n"
    "# No reset, no chip write, no sudo. 570 s at most: the driver stops at its deadline (exit 7 = send it again,\n"
    "# the clips done and the caches stay). Stop path (t1649; proven by task 1639 with job1598.sh, `STOPPATH: ok\n"
    "# ecd815daadbf`): a stop (a signal to this body, `stop <tag>`, the budget) goes to the driver as its stop file,\n"
    "# SIGTERM follows 4 s later, a stack dump (SIGUSR1) at 8 s, never SIGKILL: this body waits for the driver's own\n"
    "# device close. Only this job's own driver, and by `stop` its own job body, is ever signalled, by pid.\n",
)
if n == "1594":
    sub("MODE=${1:?flash, chips or holders}", "MODE=${1:?flash, stop, chips or holders}")
    usage_old, usage_new = '{ echo "flash, chips or holders"; exit 2; }', '{ echo "flash, stop, chips or holders"; exit 2; }'
else:
    sub("MODE=${1:?flash or holders}", "MODE=${1:?flash, stop or holders}")
    usage_old, usage_new = '{ echo "flash or holders"; exit 2; }', '{ echo "flash, stop or holders"; exit 2; }'
say = f"say() {{ echo \"job{n} $(TZ=America/Toronto date '+%H:%M:%S EST'): $*\"; }}\n"
sub(say, say + "\n".join(helpers) + "\n")
stop_mode = (
    "if [ $MODE = stop ]; then  # the caller's stop: SIGTERM to that job's body only; its loop below stops the driver\n"
    "  case $JOB in ''|*[!A-Za-z0-9_-]*) echo \"job tag: letters, digits, _ and - only\"; exit 2 ;; esac\n"
    "  p=$(cat $T/jobs/$JOB/pid 2> /dev/null); case $p in ''|*[!0-9]*) say \"stop $JOB: no such job\"; exit 3 ;; esac\n"
    "  c=$( { tr '\\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)\n"
    "  case $c in *\"${0##*/} flash $JOB \"*) ;; *) say \"stop $JOB: not running (pid $p is not that job)\"; exit 3 ;; esac\n"
    "  kill -TERM $p || exit 3\n"
    "  say \"stop $JOB: SIGTERM to its job body, pid $p; it ends once its driver has closed the device\"; exit 0\n"
    "fi\n"
)
sub("[ $MODE = flash ] || " + usage_old, stop_mode + "[ $MODE = flash ] || " + usage_new)
sub(
    "trap 'true' TERM HUP INT\n",
    "STOPF=$J/stop; rm -f $STOPF; echo $$ > $J/pid\n"
    "# SIGPIPE caught (children keep the default): with the caller's ssh gone this body still waits for the driver and cleans up.\n"
    "TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE\n"
    "# env execs nice, nice execs python: $! is the driver itself (no `timeout` in between: its -k was a SIGKILL).\n",
)
sub("  T1205_JOB=$JOB T1205_FIRST=flash \\\n", "  T1205_JOB=$JOB T1205_FIRST=flash T1205_STOP_FILE=$STOPF \\\n")
sub("  nice -n 5 timeout -s TERM -k 15 $((left + 25)) \\\n  $T/venv/bin/python", "  nice -n 5 $T/venv/bin/python")
loop = r"""# Stop path: the stop goes to the driver as a stop file, which it takes without a kernel signal; SIGTERM follows
# after 4 s, a stack dump (SIGUSR1) after 8 s. This body never sends SIGKILL: the driver closes the device itself
# and this body waits for that close, however long it takes (nobody may reset this box for us).
WHY=; SENT=0; TERMSENT=; DUMPED=; i=0
while kill -0 $PID 2> /dev/null; do
  nap 0.25; i=$((i + 1)); now=$(date +%s)
  if [ -z "$WHY" ]; then
    if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
    elif [ $now -ge $((START + BUDGET - 5)) ]; then WHY="STOPPED the budget of $BUDGET s"
    fi
    if [ -n "$WHY" ]; then SENT=$(ms); echo "$WHY" > $STOPF; say "stopping the driver by its stop file: $WHY; $(grep -E '^Sig(Blk|Ign|Cgt)' /proc/$PID/status 2> /dev/null | tr -s '\t\n' ' ')"; fi
    [ $((i % 240)) = 0 ] && say "running $((now - START)) s"
  elif [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
    say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
  elif [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
    say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
  fi
done
wait $PID; rc=$?
if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $rc: it closed the device itself"; fi
"""
sub("rc=0\nwhile kill -0 $PID 2> /dev/null; do wait $PID; rc=$?; done\n", loop)
p = "passed=$(grep -acE '^=+ 1 passed' $J/flash.log)\n"
sub(
    p,
    p + "# a stop that was there before the device open: the driver's gate skips the test, the device was never opened\n"
    "skipped=0; if grep -aqF 'T1205 stopped before the device open' $J/flash.log; then skipped=$(grep -acE '^=+ 1 skipped' $J/flash.log); fi\n",
)
sub("grep -aE 'T1205 load|T1205 stopped|T1205 clip", "grep -aE 'T1205 load|T1205 stop|T1205 gate|T1205 body|T1205 clip")
sub('[ $rc = 0 ] && [ "$passed" -ge 1 ]', "[ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]", 2)
sub('say "STOPPED on time, send it again: $(head', 'say "STOPPED on time, send it again: ${WHY:+$WHY; }$(head')
sub('say "FAILED rc $rc; first error lines', 'say "FAILED rc $rc${WHY:+ (after: $WHY)}; first error lines')
assert "timeout -" not in s and "KILL $" not in s and "kill -9" not in s
open(dst, "w").write(s)
