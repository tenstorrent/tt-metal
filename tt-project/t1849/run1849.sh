#!/bin/bash
# usage: run1849.sh check|remove <abs path on yyz2-d35u02> [VAR=1 ...]
set -u
here=$(cd "$(dirname "$0")" && pwd)
mode=$1; path=$2; shift 2
exec timeout 280 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d35u02 "$* bash -s -- $mode '$path'" < "$here/rmcheck1849.sh"
