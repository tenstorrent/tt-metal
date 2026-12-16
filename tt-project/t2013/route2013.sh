#!/bin/bash
# task 2013 wait probe (read-only): exit 0 once the ssh route to yyz2-c21u08 answers, 1 while it does not.
if timeout 50 ssh -o BatchMode=yes -o ConnectTimeout=30 yyz2-c21u08 true > /dev/null 2>&1; then
  echo "ROUTE yyz2-c21u08 answers"; exit 0
fi
echo "WAIT the ssh route to yyz2-c21u08 is down (task 2013 removes nothing until it answers)"; exit 1
