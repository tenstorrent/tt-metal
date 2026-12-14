#!/bin/bash
# usage: rm1800.sh check|remove <ssh alias> <lane folder> <allow regex or ''> <pattern>...
# Feeds guard-remote.sh to the box over ssh stdin (nothing is placed on the box).
set -u
here=$(cd "$(dirname "$0")" && pwd); mode=$1; alias=$2; shift 2
exec ssh -o BatchMode=yes -o ConnectTimeout=12 "$alias" "bash -s -- $(printf '%q ' "$mode" "$@")" < "$here/guard-remote.sh"
