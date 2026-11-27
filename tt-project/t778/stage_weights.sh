#!/bin/bash
# t778 (exabox login node, no device): fetch the H3 weights the 10Eros-Max run reads straight from Hugging Face
# (MiniMaxAI/MiniMax-H3 and TenStrip/10Eros-Max, both public: no login) into /data/smarton/fasth3/models, and
# check every file's sha256 against blx04's copy (weights.sha256: "<sha256>  <path under models/>").
# The tunnel from blx04 moves 2 MB/s, Hugging Face from here about 180 MB/s, so nothing is copied from blx04.
# Resumable: a file whose .ok marker exists is skipped. Ends with "WEIGHTS_RC=<rc>" in weights.done.
set -o pipefail
F=/data/smarton/fasth3; M=$F/models; T=$F/t778; L=$T/weights.sha256
rm -f $T/weights.done
trap 'echo "WEIGHTS_RC=$? $(date -u +%FT%TZ)" > $T/weights.done' EXIT
avail=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); echo "[w778] /data free ${avail}G"
[ "$avail" -ge 600 ] || { echo "[w778] /data too full"; exit 5; }
mkdir -p $M
fetch() {
  local sha=$1 rel=$2 url out=$M/$2
  case $rel in
    minimax-h3/*) url=https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/main/${rel#minimax-h3/} ;;
    10eros-max/*) url=https://huggingface.co/TenStrip/10Eros-Max/resolve/main/${rel#10eros-max/} ;;
    *) echo "[w778] no source for $rel"; return 3 ;;
  esac
  [ -f "$out.ok" ] && [ -f "$out" ] && return 0
  mkdir -p "$(dirname "$out")"
  curl -fsSL --retry 8 --retry-delay 10 --retry-all-errors -C - -o "$out.part" "$url" || { echo "[w778] download failed: $rel"; return 4; }
  got=$(sha256sum "$out.part" | cut -d' ' -f1)
  [ "$got" = "$sha" ] || { echo "[w778] sha256 mismatch: $rel got $got want $sha"; return 6; }
  mv "$out.part" "$out" && echo "$sha" > "$out.ok" && echo "[w778] ok $rel $(stat -c %s "$out")"
}
export -f fetch; export M
# big files first, 4 at a time
sort -k2 $L | xargs -P 4 -L 1 nice -n 19 bash -c 'fetch "$@"' _
rc=$?
n_ok=$(while read -r sha rel; do [ -f "$M/$rel.ok" ] && [ "$(cat "$M/$rel.ok")" = "$sha" ] && echo x; done < $L | wc -l)
echo "[w778] verified $n_ok of $(wc -l < $L) files, xargs rc=$rc"
[ "$n_ok" = "$(wc -l < $L)" ] || exit 7
f=$M/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
echo "$(cat $f.ok)  $(basename $f)" > $f.sha256ok
du -sh $M | tail -1
echo "[w778] weights staged"
