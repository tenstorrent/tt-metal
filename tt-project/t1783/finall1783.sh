#!/bin/bash
# finall1783.sh: the labels of fin1783.sh one after the other (one fasth3-cpu process at a time for the task).
H=$(cd "$(dirname "$0")" && pwd); rc=0
bash $H/fin1783.sh em-sv1783 sv1:em-ex4fl-10-f2r2-2p sv1:em-ex4fl-10-f2r2-2p-va "2 small + 2 full plain" "2 small + 2 full with a voice" || rc=1
bash $H/fin1783.sh em-svc1783 sv1:em-ex4fl-10-f4-eu-va sv1:em-ex4fl-10-f2r2-2p-va "one pass of 4 with a voice as served" "2 small + 2 full with a voice" em-sv1783 || rc=1
bash $H/fin1783.sh em-svd1783 sv1:em-ex4fl-10-f2r2-2p sv2:ec-ex4fl-10-f2r2-2p-va "served file 2 small + 2 full plain" "card file 2 small + 2 full with a voice" em-sv1783 || rc=1
exit $rc
