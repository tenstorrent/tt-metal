#!/bin/bash
# fetch.sh <dest> <sub>: fetch one folder of VideoRebirthAI/hyperflow-h3-flash at a pinned revision into
# <dest>/<sub>, check size and sha256 against what Hugging Face lists, write SHA256SUMS.<sub> and DONE-<tag>.
# No token is read or sent. Resumable (curl -C -). Files are data: nothing in <dest> is ever executed.
set -euo pipefail
DEST=$1 SUB=$2
REPO=VideoRebirthAI/hyperflow-h3-flash
REV=6834923e1a9ca4d15a2349a622b6677bea1404cb
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$DEST/$SUB"
MAN="$DEST/.manifest.$SUB"
python3 -I "$HERE/fetch-manifest.py" "$REPO" "$REV" "$SUB" > "$MAN.tmp" && mv "$MAN.tmp" "$MAN"
while read -r oid size path; do
  out="$DEST/$path"
  if [ ! -f "$out" ] || [ "$(stat -c %s "$out")" != "$size" ]; then
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN curl -fsSL --retry 8 --retry-delay 5 -C - \
      -o "$out.part" "https://huggingface.co/$REPO/resolve/$REV/$path"
    [ "$(stat -c %s "$out.part")" = "$size" ] || { echo "size mismatch $path" >&2; exit 3; }
    mv "$out.part" "$out"
  fi
  echo "fetched $path $size"
done < "$MAN"
SUMS="$DEST/SHA256SUMS.$SUB"
: > "$SUMS.tmp"
while read -r oid size path; do
  got=$(sha256sum "$DEST/$path" | cut -d' ' -f1)
  if [ "$oid" != "-" ] && [ "$got" != "$oid" ]; then echo "sha256 mismatch $path: $got != $oid" >&2; exit 4; fi
  echo "$got  $path" >> "$SUMS.tmp"
  echo "sha256 ok $path $([ "$oid" = "-" ] && echo '(no hash listed by HF: small git file)')"
done < "$MAN"
mv "$SUMS.tmp" "$SUMS"
cat "$DEST"/SHA256SUMS.* > "$DEST/SHA256SUMS"
touch "$DEST/DONE-${SUB%_bf16}"
echo "DONE $SUB"
