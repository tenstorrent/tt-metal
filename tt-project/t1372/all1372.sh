#!/bin/bash
# all1372.sh: task #1372's three chains, one after another on blx04's broker (each is chain1372.sh: 600 s preemptable
# jobs, one model load per job). b = ErosMax v1t 4-step two-pass arms; lx / hf = the full ErosMax + Mystic 0.25 folder
# (h3-layout/v1nm025, built on CPU by hybrid1372.sh) with LightX2V 4 or HyperFlow 8 merged at load: the first job of
# each writes the label's cached weights and ends with exit 7, the next ones render.
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1372
export T1372_CAP=${T1372_CAP:-10}
S=ex4s-10
B=$S-f4-2m-s43,$S-f4-2m-s42,$S-f4-2m-s44,$S-f4-2e-s43,$S-f4-2e-s42,$S-f4-2e-s44,$S-f6-2p-s43,$S-f6-2p-s42,$S-f6-2p-s44
LX=$S-f4-eu-s43,$S-f4-eu-s42,$S-f4-eu-s44,$S-f4-2p-s43,$S-f4-2p-s42,$S-f4-2p-s44
LXOPT=$S-f4-2m-s43,$S-f4-2m-s42,$S-f4-2m-s44
# the last hf clip asks the two-pass recipe of a file with step endpoints: the tree refuses it, and the refusal is kept
HF=$S-f8-eu-s43,$S-f8-eu-s42,$S-f8-eu-s44,$S-f8-2p-s44
[ -e $D/b.done ] || bash $D/chain1372.sh b v1t "$B" - 2
for i in $(seq 1 90); do [ -e $R/h3-layout/v1nm025/SOURCE.json ] && break; sleep 30; done
[ -e $R/h3-layout/v1nm025/SOURCE.json ] || { echo "ALL1372 no v1nm025 folder: the Mystic chains do not start"; exit 4; }
[ -e $D/lx.done ] || bash $D/chain1372.sh lx v1nm025lx "$LX" "$LXOPT" 4
[ -e $D/hf.done ] || bash $D/chain1372.sh hf v1nm025hf "$HF" - 4
echo "ALL1372 chains ended $(TZ=America/Los_Angeles date '+%H:%M PST')"
