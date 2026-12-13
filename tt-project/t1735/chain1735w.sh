#!/bin/bash
# t1735: female scene (LightX2V ref2v, voice B + both controls) then the tag-prompt arm, on blx04.
D=/home/smarton/fasth3/data/t1735/job
PW=anc-s42,vb-s42,va-s42,anc-s43,vb-s43,va-s43,anc-s44,vb-s44,va-s44
PT=wanc-s42,wvw-s42,nva-s42,nvb-s42,anc-s42,nva-s43,nvb-s43,anc-s43,nva-s44,nvb-s44,anc-s44
exec bash $D/chain1735.sh chain-w "lx-w:ref:$PW:run1735w.sh" "lx-tag:ref:$PT:run1735t.sh"
