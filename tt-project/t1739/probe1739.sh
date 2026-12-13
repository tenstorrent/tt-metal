#!/bin/bash
# probe1739.sh: the wait check of task 1739's chain. Exit 0 once the chain ended (DONE or STOPPED), once its measures
# are 45 min old (scoring may still run), or once its detached job left a return code; else one fixed line and exit 1.
C=/home/smarton/fasth3/data/t1739/chain
[ -e $C/DONE ] || [ -e $C/STOPPED ] && exit 0
[ -e $C/MEASURED ] && [ -n "$(find $C/MEASURED -mmin +45 2>/dev/null)" ] && exit 0
[ -n "${1:-}" ] && [ -e "$1" ] && exit 0
echo "task 1739: the chain on yyz2-c21u08 still runs"; exit 1
