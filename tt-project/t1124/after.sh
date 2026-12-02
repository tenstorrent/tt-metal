#!/bin/bash
# after.sh <file> <command...>: wait until the file exists (a detached job's rc file), then run the command.
# Used only under ttp detach: the ex4 HyperFlow reference starts when R3 has ended (host memory holds three references).
F=${1:?file}; shift
while [ ! -e "$F" ]; do sleep 30; done
exec "$@"
