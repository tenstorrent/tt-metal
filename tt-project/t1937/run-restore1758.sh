#!/bin/bash
# task 1937: runs restore1758.sh on yyz2-c21u08 (CPU only); log restore1758.log beside this file.
cd "$(dirname "$0")" || exit 2
timeout 1500 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-c21u08 bash -s < restore1758.sh 2>&1 | tee -a restore1758.log
exit ${PIPESTATUS[0]}
