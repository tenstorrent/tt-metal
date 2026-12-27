#!/bin/bash
# Media smoke window v1: boot the B=8/K=3 spec server and run one request of each media mix
# (text, image, video, image+video, two images) through the served API.  The window owns the
# claim, the boot, the smoke step and the SIGTERM-only stop; the lib is the unchanged v27 one.
: "${T:?set T explicitly to the runtime tree}"
: "${SPEC:?set SPEC explicitly to the isolated experimental spec}"
: "${SB:?set SB explicitly: 4|8|16}"
: "${SK:?set SK explicitly to the spec K}"
export T SPEC SB SK
case $SB in 4|8|16) ;; *) echo "SB=4|8|16"; exit 8;; esac
HERE=$(cd "$(dirname "$0")" && pwd); EXP=$(cd "$HERE/.." && pwd)
WIN=mediasmoke; CLAIM_MIN=${CLAIM_MIN:-300}; STRICT=${STRICT:-0}
. "${V27_HARNESS:-$HERE}/serve_spec_lib_v27.sh"  # the v27 lib: the experiment harness dir (V27_HARNESS) or the script's own dir
O=${O:-$EXP/device/mediasmoke_$(date -u +%m%d_%H%MZ)}
start_window
boot_server
mark booted
# the smoke: one request of each mix; every one HTTP 200 with a non-empty answer
CLIENT=${MEDIA_SMOKE_CLIENT:-$HERE/media_smoke_client_v1.py}
runc mediasmoke 900 "$O" REQ_S=600 -- "$VENV/bin/python" "$CLIENT" --url "$URL" --out "$O/mediasmoke.json"
python3 -I - "$O" "$SLOG" <<'EOF'
import json, re, sys
out, slog = sys.argv[1], sys.argv[2]
v = json.load(open(f"{out}/mediasmoke.json"))
print("VERDICT:", "PASS" if v["pass"] else "FAIL")
for c in v["cases"]:
    print(f"  {c['case']:12s} http={c.get('http')} prompt_tokens={c.get('prompt_tokens')} answer={str(c.get('answer', c.get('error','')))[:60]!r}")
# the vision lines: every media case must have gone through the encoder (img_tokens > 0)
lines = [l for l in open(slog, errors="replace") if "[qwen4] vision" in l]
print(f"vision lines: {len(lines)}")
for l in lines:
    print("  ", l.strip()[:200])
media = [c for c in v["cases"] if c["case"] != "text"]
sys.exit(0 if v["pass"] and len(lines) >= len(media) else 1)
EOF
rc=$?
[ $rc = 0 ] || stop_window 1 "the media smoke failed (see the verdict above)"
say "MEDIA SMOKE WINDOW PASS"
exit 0
