#!/bin/bash
# t697: run the arguments in a login shell on blx06 (tt-device-mcp is only on the login PATH there).
ssh -o BatchMode=yes -o ConnectTimeout=20 g14blx06 "bash -lc $(printf '%q' "$*")" 2>&1 | grep -v '^Terminated'
exit ${PIPESTATUS[0]}
