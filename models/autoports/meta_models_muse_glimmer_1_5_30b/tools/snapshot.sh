#!/bin/bash
# snapshot.sh [COMMIT]: a frozen copy of the model folder at COMMIT (default HEAD) inside a tree of links to this checkout, next
# to it: servers and evals run from there while the working tree changes. Prints the path; an existing one is reused.
# Only the model folder is frozen: changes to tt-metal itself reach every snapshot.
set -eu
M=$(cd "$(dirname "$0")/.." && pwd -P); CK=$(git -C "$M" rev-parse --show-toplevel); R=${M#"$CK"/}
C=$(git -C "$CK" rev-parse --short=11 "${1:-HEAD}"); S=$(dirname "$CK")/snap-$C
if [ ! -d "$S" ]; then
  T=$S.tmp.$$; mkdir -p "$T"
  link() { for f in "$CK/$1"* "$CK/$1".[!.]*; do b=$(basename "$f"); [ -e "$f" ] && [ "$b" != .git ] && [ "$b" != "$2" ] && ln -s "$f" "$T/$1$b"; done; true; }
  link "" models; mkdir "$T/models"; link models/ autoports; mkdir "$T/models/autoports"; link models/autoports/ "$(basename "$M")"
  git -C "$CK" archive "$C" "$R" | tar -x -C "$T"
  # the compiler looks for "models/..." in this checkout: point the kernels at the snapshot's own headers
  find "$T/$R/tt/kernels" -type f -exec sed -i "s|#include \"$R/|#include \"$S/$R/|" {} +
  echo "$C" > "$T/SNAP_COMMIT"  # no .git: git must not take the links for a work tree
  mv "$T" "$S"
fi
echo "$S"
