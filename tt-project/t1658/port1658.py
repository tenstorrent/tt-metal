#!/usr/bin/env python3
"""t1658: the stop path of commit 610bb9728a6a (task 1649's port1649.py, after t1598/job1598.sh) for the job bodies
that jobs really run and that still had `trap 'true' TERM HUP INT` and a `timeout -k` around the driver:
job1597.sh (f201), job1591.sh, job1612.sh, job1637.sh and arm1526d.sh (task 1467's lane on yyz2-d35u08).
Usage: port1658.py <1597|1591|1612|1637|1526d> <in> <out> [<job number>]   (writes <out> only when every anchor was found)
A body copied from one of these under another number: its family first, its own number last, e.g.
`port1658.py 1612 lane/job1660.sh out.sh 1660` (every anchor found on 12-09 in job1603.sh, job1622.sh, job1644.sh,
job1660.sh and job1661.sh; job1652.sh and job1653.sh have another shape and miss anchors: port those by hand)."""
import re
import sys

n, src, dst = sys.argv[1:4]
num = sys.argv[4] if len(sys.argv) > 4 else n  # the number in the body's say() line
assert n in ("1597", "1591", "1612", "1637", "1526d"), n
P = "/home/smarton/fasth3/tt-metal/tt-project"
s = open(src).read()
bad = []


def sub(old, new, count=1):
    global s
    if s.count(old) != count:
        bad.append(f"found {s.count(old)}, want {count}: {old[:90]!r}")
        return
    s = s.replace(old, new)


def rsub(pat, new, count=1, flags=0):
    global s
    out, k = re.subn(pat, lambda m: new, s, flags=flags)
    if k != count:
        bad.append(f"found {k}, want {count}: /{pat[:90]}/")
        return
    s = out


h = open(f"{P}/t1598/job1598.sh").read().splitlines(keepends=True)
a = next(i for i, l in enumerate(h) if l.startswith("ms() "))
b = next(i for i, l in enumerate(h) if l.startswith("nap() "))
assert b - a == 5, (a, b)
H = "".join(h[a:b + 1])
if n != "1597":  # f201's jobs come from its broker; the others are started over ssh or by task 1467's job script
    assert H.count("the broker's SIGTERM") == 1
    H = H.replace("the broker's SIGTERM", "a SIGTERM to this body")

HEAD = ("a stop (a signal to this body, `stop <tag>` or the\n"
        "# budget) goes to the driver as its stop file, SIGTERM follows 4 s later, a stack dump (SIGUSR1) at 8 s, never SIGKILL\n"
        "# (t1658: the stop path of commit 610bb9728a6a). The body waits for the driver's own device close; only this job's\n"
        "# own driver, and by `stop` its own job body, is ever signalled, by pid.")
STOPMODE = r'''if [ $MODE = stop ]; then  # the caller's stop: SIGTERM to that job's body only; its loop below stops the driver
  case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
  p=$(cat $T/jobs/$JOB/pid 2> /dev/null); case $p in ''|*[!0-9]*) say "stop $JOB: no such job"; exit 3 ;; esac
  c=$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)
  case $c in *"${0##*/} flash $JOB "*) ;; *) say "stop $JOB: not running (pid $p is not that job)"; exit 3 ;; esac
  kill -TERM $p || exit 3
  say "stop $JOB: SIGTERM to its job body, pid $p; it ends once its driver has closed the device"; exit 0
fi
'''
TRAP = r'''STOPF=$J/stop; rm -f $STOPF; echo $$ > $J/pid
# SIGPIPE caught (children keep the default): with the caller's ssh gone this body still waits for the driver and cleans up.
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
# nice execs python: $! is the driver itself (no `timeout` in between: its -k was a SIGKILL).
'''
LOOP = r'''# Stop path: the stop goes to the driver as a stop file, which it takes without a kernel signal; SIGTERM follows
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
'''
SKIP = r'''# a stop that was there before the device open: the driver's gate skips the test, the device was never opened
skipped=0; if grep -aqF 'T1205 stopped before the device open' $J/flash.log; then skipped=$(grep -acE '^=+ 1 skipped' $J/flash.log); fi
'''
PASSED = "passed=$(grep -acE '^=+ 1 passed' $J/flash.log)\n"
OLDLOOP = "rc=0\nwhile kill -0 $PID 2> /dev/null; do wait $PID; rc=$?; done\n"

if n == "1526d":
    # arm1526d.sh runs inside task 1467's job script (job1467.sh own): no stop mode and no budget of its own. Its stop
    # reasons: a signal to this script, or the driver still running 25 s past its deadline (the lanes' budget - 5 s).
    say = "say() { echo \"arm1526d $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*\"; }\n"
    sub(say, say + H)
    sub("# a TERM of the job's own timer reaches python as well: it stops by itself and this script reports how it ended\n"
        "trap 'true' TERM HUP INT\n",
        "# Stop path (t1658, commit 610bb9728a6a): a stop goes to the driver as its stop file, SIGTERM follows 4 s later, a\n"
        "# stack dump (SIGUSR1) at 8 s; this script never sends SIGKILL and waits for the driver's own device close. A TERM\n"
        "# of the job's own timer reaches python as well: outside the test body the driver only records it.\n"
        "STOPF=$J/stop; rm -f $STOPF\nTERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE\n")
    sub('env -i "${ENVV[@]}" ${TEL[@]+"${TEL[@]}"} \\\n  $T/venv/bin/python -u -m pytest',
        'env -i "${ENVV[@]}" T1205_STOP_FILE=$STOPF ${TEL[@]+"${TEL[@]}"} \\\n  $T/venv/bin/python -u -m pytest')
    L = LOOP.replace('elif [ $now -ge $((START + BUDGET - 5)) ]; then WHY="STOPPED the budget of $BUDGET s"',
                     'elif [ $now -ge $((DL + 25)) ]; then WHY="STOPPED 25 s past the driver\'s deadline"')
    L = L.replace('say "running $((now - START)) s"', 'say "running, $((DL - now)) s to the deadline"')
    assert "START" not in L and "BUDGET" not in L
    sub(OLDLOOP, L)
    sub(PASSED, PASSED + SKIP)
    sub("grep -aE 'T1205 load|T1205 stopped|T1500 '", "grep -aE 'T1205 load|T1205 stop|T1205 gate|T1205 body|T1500 '")
    sub('if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ "$bad" = 0 ]; then',
        'if [ $rc = 0 ] && { { [ "$passed" -ge 1 ] && [ "$bad" = 0 ]; } || [ "$skipped" -ge 1 ]; }; then')
    sub('say "STOPPED on time, send it again: $(head', 'say "STOPPED on time, send it again: ${WHY:+$WHY; }$(head')
else:
    rsub(r"`timeout` ends it 25 s later, and only this job's own pids? (?:is|are)(?:\n# | )ever signalled\.", HEAD)
    if n == "1597":
        sub("by pid. The verdict goes", "by pid.\n# The verdict goes")
        usage = ("flash, chips or holders", "flash, stop, chips or holders")
    else:
        usage = ("flash or holders", "flash, stop or holders")
    if n == "1637":
        sub("and 25 s before `timeout`.", "and 25 s before this body's stop file.")
    sub("MODE=${1:?%s}" % usage[0], "MODE=${1:?%s}" % usage[1])
    sub('[ $MODE = flash ] || { echo "%s"; exit 2; }\n' % usage[0],
        STOPMODE + '[ $MODE = flash ] || { echo "%s"; exit 2; }\n' % usage[1])
    say = f"say() {{ echo \"job{num} $(TZ=America/Toronto date '+%H:%M:%S EST'): $*\"; }}\n"
    sub(say, say + H)
    sub("trap 'true' TERM HUP INT\n", TRAP if n == "1597" else TRAP.replace("# nice execs", "# env execs nice, nice execs"))
    sub("T1205_JOB=$JOB T1205_FIRST=flash", "T1205_JOB=$JOB T1205_FIRST=flash T1205_STOP_FILE=$STOPF")
    sub("nice -n 5 timeout -s TERM -k 15 $((left + 25)) \\\n  $T/venv/bin/python", "nice -n 5 $T/venv/bin/python")
    sub(OLDLOOP, LOOP)
    sub(PASSED, PASSED + SKIP)
    sub("grep -aE 'T1205 load|T1205 stopped|T1205 clip", "grep -aE 'T1205 load|T1205 stop|T1205 gate|T1205 body|T1205 clip")
    old, new = '[ $rc = 0 ] && [ "$passed" -ge 1 ]', '[ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]'
    if n == "1597":
        # no `timeout` any more, so no rc 124 from it: a stop is rc 0 with 1 passed, or 1 skipped at the gate
        sub(f"if {old} && [ -e $ROOT/done ]; then", f"if {new} && [ -e $ROOT/done ]; then")
        rsub(r"# rc 124: `timeout` had to end[^\n]*\n#[^\n]*\nif \{ \[ \$rc = 0 \] \|\| \{ \[ \$rc = 124 \] && \[ -e \$ROOT/stopped \]; \}; \} && \[ \"\$passed\" -ge 1 \]; then\n",
             f"if {new}; then\n")
        sub('say "STOPPED on time (rc $rc), send it again: $(head', 'say "STOPPED on time (rc $rc), send it again: ${WHY:+$WHY; }$(head')
    else:
        if n == "1637":  # the two verdict lines only; the indented profile verdicts need a test that passed
            sub("\nif " + old, "\nif " + new, 2)
        else:
            sub(old, new, 2)
        sub('say "STOPPED on time, send it again: $(head', 'say "STOPPED on time, send it again: ${WHY:+$WHY; }$(head')
sub('say "FAILED rc $rc; first error lines', 'say "FAILED rc $rc${WHY:+ (after: $WHY)}; first error lines')
for w in ("timeout -", "KILL $", "kill -9", "trap 'true'"):
    if w in s:
        bad.append(f"still there: {w!r}")
if bad:
    print(f"port1658 {n}: NOT written:\n  " + "\n  ".join(bad))
    sys.exit(1)
open(dst, "w").write(s)
print(f"port1658 {n}: written {dst}")
