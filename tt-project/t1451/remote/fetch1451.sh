#!/bin/bash
# fetch1451.sh <dest dir> <sha list>: HyperFlow Flash fl2va_bf16 from the public Hugging Face repo
# VideoRebirthAI/hyperflow-h3-flash, with no token (plain curl, no netrc). Weights and two json files only: the
# repo's .py files are not fetched. A file is kept only when its sha256 equals the one of blx04's copy (the list).
# Runs at the exabox login node, niced; a rerun resumes (-C -) and skips what is checked.
set -u
D=${1:?dest dir}; S=${2:?sha list}
cd "$D" || exit 2
B=https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/resolve/main/fl2va_bf16
rc=0
while read -r sha name; do
  [ -n "$name" ] || continue
  if [ -f "$name.sha256ok" ] && [ -f "$name" ]; then echo "have $name"; continue; fi
  t0=$(date +%s)
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN curl -q -fL --retry 3 --retry-delay 5 -C - -sS -o "$name.part" "$B/$name" \
    || { echo "FAIL curl $name"; rc=1; continue; }
  got=$(sha256sum "$name.part" | cut -d' ' -f1)
  if [ "$got" = "$sha" ]; then
    mv "$name.part" "$name"; echo "$sha $(stat -c %s "$name")" > "$name.sha256ok"
    echo "ok $name $(stat -c %s "$name") B $(( $(date +%s) - t0 )) s"
  else echo "BAD sha256 $name: got $got, blx04 has $sha"; rc=1; fi
done < "$S"
echo "END rc=$rc $(date -u +%FT%TZ)"
exit $rc
