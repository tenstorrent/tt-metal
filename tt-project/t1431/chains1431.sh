#!/bin/bash
# chains1431.sh: task #1431's three chains, one after the other (at most one job of this task in blx04's line).
# ja (ErosMax v1t): S as served (8 LCM at 2/3 + learned upscaler + 3 LCM, arm 2p), P one pass of 8 LCM at full size
#    (lc), A the small pass at 5/6 size (2m); seeds 44, 42, 43, each arm a block, its seed-44 clip first (untimed).
# jb (ErosMax v1t, own load): S of seed 44 again, B1 the first-latent hold under LCM (2k), B2 the clean full-size
#    encode of the start picture put back at latent frame 0 before the refine (2f).
# jc (Mystic v1tm025): the two-pass test recipe (2p), its served one pass of 8 Euler forwards (eu), P (lc);
#    optional A (2m) if time is left.
# A chain that ends on a failed test, a failed input check or a device fault stops the ones after it.
# all.done is written last.
D=$(cd "$(dirname "$0")" && pwd)
rm -f $D/all.done
arm() { local p= s; for s in 44 42 43; do p="$p,ex4s-10-f8-$1-s$s"; done; echo "${p#,}"; }
go() {
  T1431_NEWG="$5" bash $D/chain1431.sh $1 $2 "$3" "$4" 2 || true
  case "$(cat $D/$1.done 2>/dev/null)" in 0 | 16) return 0 ;; *) return 1 ;; esac
}
go ja v1t "$(arm 2p),$(arm lc),$(arm 2m)" - "ErosMax S, P and A (5/6 small pass) on seeds 44 42 43 from one start noise: dip rows R1 and seconds R8" &&
  go jb v1tb "ex4s-10-f8-2p-s44,$(arm 2k),$(arm 2f)" - "ErosMax B1 (first-latent hold under LCM) and B2 (clean start latent put back before the refine) on seeds 44 42 43" &&
  go jc mys "$(arm 2p),$(arm eu),$(arm lc)" "$(arm 2m)" "Mystic: two-pass test recipe, served one pass (Euler 8) and P on seeds 44 42 43"
echo "ja=$(cat $D/ja.done 2>/dev/null) jb=$(cat $D/jb.done 2>/dev/null) jc=$(cat $D/jc.done 2>/dev/null)" > $D/all.done
