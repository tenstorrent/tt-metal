#!/bin/bash
# t748: stage the profiling-only tree on blx06 for its broker jobs. CPU and disk only, FastH3's own folders only.
# worktrees/t748 there = #702's staged built tree (ledger #5604, f54355e39aa; its C++ and kernels equal the landing
# head f4651b30096) as hardlinks, with this task's 8 edited or new kernel files copied over (rsync replaces a file by
# rename, so #702's files are never written). The kernel sources are then checked against this worktree by git blob id.
# #702's tree is only read. Run on blx04 from anywhere.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal; WT=$P/tt-project/worktrees; D=$P/tt-project/t748; R=/home/smarton/fasth3/data/t748
M=$WT/t748; S="ssh -o BatchMode=yes -o ConnectTimeout=20 g14blx06"
[ "$(git -C $M rev-parse HEAD)" = f4651b300963c0528e14bceaed4a00034667ed1d ] || { echo "worktree is not at f4651b30096"; exit 1; }
[ "$($S cat $WT/t702/T702_COMMIT)" = f54355e39aa6aa8753644b306cf8cf01d3c5c517 ] || { echo "t702 tree stamp is not f54355e39aa6"; exit 1; }
[ -z "$(git -C $M diff --name-only f54355e39aa6 HEAD -- ttnn tt_metal tests/nightly)" ] || { echo "the head changes C++ or tests against the t702 tree"; exit 1; }
cd $M
git ls-files -m -o --exclude-standard | sort > $D/.edited
n=$(wc -l < $D/.edited); [ "$n" = 8 ] || { echo "expected 8 edited or new files, found $n:"; cat $D/.edited; exit 1; }
grep -vE '^(tt_metal/hw/inc/api/|ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/)' $D/.edited && { echo "an edited file is outside the kernel sources"; exit 1; }
$S "mkdir -p $WT/t748 $D $R/tmp && ionice -c3 nice -n 19 rsync -a --link-dest=$WT/t702/ --exclude=/.git --exclude=/generated \
  --exclude=/built --exclude=__pycache__ --exclude=.pytest_cache --exclude='test_t7*_drive.py' --exclude=/T702_COMMIT \
  $WT/t702/ $WT/t748/"
rsync -aR -e "ssh -o BatchMode=yes -o ConnectTimeout=20" $(cat $D/.edited) g14blx06:$WT/t748/
# check: the kernel sources on blx06 against this worktree's files, by git blob id
{ git ls-files -s -- tt_metal/hw ttnn/cpp/ttnn/operations/transformer/sdpa \
    ttnn/cpp/ttnn/operations/experimental/ccl/ring_attention_all_gather_async tests/nightly/blackhole/sdpa \
    | awk -F'\t' '$1 ~ /^100/ {print $2}'; git ls-files -o --exclude-standard; } | sort -u > $D/.paths
git hash-object --no-filters --stdin-paths < $D/.paths | paste - $D/.paths > $D/.want
$S "cd $WT/t748 && git hash-object --no-filters --stdin-paths" < $D/.paths | paste - $D/.paths > $D/.have
n=$(wc -l < $D/.want)
if ! diff -q $D/.want $D/.have >/dev/null; then echo "staged tree differs from the worktree:"; diff $D/.want $D/.have | head; exit 1; fi
stamp="f4651b30096+$(sha256sum < $D/.want | cut -c1-16)"
rm -f $D/.want $D/.have $D/.paths $D/.edited
echo $stamp > $D/STAGED
rsync -a --exclude='chain748.*' --exclude='*.log' --exclude='*.rc' --exclude='*.done' --exclude=NOTES.md \
  -e "ssh -o BatchMode=yes -o ConnectTimeout=20" $D/ g14blx06:$D/
$S "echo $stamp > $WT/t748/T748_STAGED; ls $WT/t748/build_Release/lib/_ttnncpp.so $WT/t748/runtime/sfpi/compiler/bin/riscv-tt-elf-g++ >/dev/null && \
  stat -c '%h links %n' $WT/t748/build_Release/lib/_ttnncpp.so; df -h /home | tail -1"
echo "staged: $n kernel source files on blx06 match the worktree; stamp $stamp"
