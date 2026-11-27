#!/bin/bash
# fh-sync.sh (exabox login node, no device): bring tree $F/trees/<name> to <commit> plus an optional patch.
#   fh-sync.sh <name> <commit> [<bundle>|-] [<patch>|-]
# The tree is a git worktree of $F/t48. Code arrives as a git bundle (ref HEAD) and a binary patch of the
# uncommitted changes; unchanged files keep their mtime, so the next build is incremental.
# Refuses to change a tree while one of our Slurm jobs uses it (a tree already in the wanted state is left as it is). Writes $F/trees/.<name>.want (the state a build must match).
set -o pipefail
. "$(dirname "$(readlink -f "$0")")/fh-lib.sh"
NAME=${1:?name}; SHA=${2:?commit}; BUNDLE=${3:--}; PATCH=${4:--}; REPO=$F/t48; W=$F/trees/$NAME
case $NAME in *[!A-Za-z0-9._-]*|.*) echo "[fh-sync] bad tree name $NAME"; exit 5;; esac
mkdir -p $F/trees; exec 9> $F/trees/.$NAME.lock; flock -w 120 9 || { echo "[fh-sync] tree $NAME is locked"; exit 4; }
# Already in the wanted state (same commit, same patch, same build key): nothing changes, so a second run may be
# submitted on a tree that a queued or running job of ours uses. No "b" copy of a tree is needed for that.
pm=none; [ "$PATCH" = - ] || [ ! -s "$PATCH" ] || pm=$(md5sum < "$PATCH" | cut -d' ' -f1)
wv() { sed -n "s/^$1=//p" $F/trees/.$NAME.want 2>/dev/null; }
if [ -e $W/.git ] && [ "$(wv commit)" = "$SHA" ] && [ "$(wv patch)" = "$pm" ] && [ "$(git -C $W rev-parse HEAD 2>/dev/null)" = "$(git -C $REPO rev-parse -q --verify "$SHA^{commit}" 2>/dev/null)" ] \
  && [ -n "$(wv build_key)" ] && [ "$(fh_build_key $W)" = "$(wv build_key)" ]; then
  echo "[fh-sync] tree $NAME is already at ${SHA:0:12} patch=$pm: unchanged built=$(cmp -s <(grep build_key $F/trees/.$NAME.want) <(grep build_key $F/trees/.$NAME.built 2>/dev/null) && echo yes || echo no)"; exit 0
fi
if fh_slurm squeue -h -u $USER -o '%i %k' | grep -E "trees=([^ ]*,)?$NAME(,|$)"; then echo "[fh-sync] a job of ours uses tree $NAME: not changing it"; exit 4; fi
if [ "$BUNDLE" != - ]; then git -C $REPO fetch -q "$BUNDLE" "+HEAD:refs/fh/$NAME" || { echo "[fh-sync] bundle fetch failed"; exit 3; }; fi
git -C $REPO cat-file -e "$SHA^{commit}" 2>/dev/null || { echo "[fh-sync] commit $SHA is not on exabox: send a bundle"; exit 3; }
if [ ! -e $W/.git ]; then git -C $REPO worktree add -q --detach $W $SHA || exit 3
else git -C $W reset -q --hard && git -C $W checkout -q --detach $SHA || { echo "[fh-sync] checkout failed"; exit 3; }; fi
if [ "$PATCH" != - ] && [ -s "$PATCH" ]; then git -C $W apply --index --binary "$PATCH" || { echo "[fh-sync] patch does not apply"; exit 3; }; fi
subs="tt_metal/third_party/tracy tt_metal/third_party/umd tt_metal/third_party/tt-cluster-descriptors"
if git -C $W submodule status -- $subs | grep -q '^[-+]'; then
  for s in $subs; do git -C $W submodule update -q --init --depth 1 -- $s || { echo "[fh-sync] submodule $s failed"; exit 3; }; done
fi
{ echo "commit=$SHA"; echo "patch=$([ "$PATCH" != - ] && [ -s "$PATCH" ] && md5sum < "$PATCH" | cut -d' ' -f1 || echo none)"; echo "build_key=$(fh_build_key $W)"; } > $F/trees/.$NAME.want
echo "[fh-sync] tree $NAME at $(git -C $W rev-parse --short=12 HEAD) $(sed -n 2p $F/trees/.$NAME.want) built=$(cmp -s <(grep build_key $F/trees/.$NAME.want) <(grep build_key $F/trees/.$NAME.built 2>/dev/null) && echo yes || echo no)"
