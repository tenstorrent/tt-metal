#!/bin/bash
# serve_spec_prefill_trace_window_v4.sh (D-782 follow-up; v3 stays frozen): ONE boot of the B=4 K=7 spec server with QWEN4_PREFILL_TRACE=1 (a spec copy + sidecar with that env var added), then
# serve_spec_prefill_trace_client_v4.py (cold ~66k x2 tail-only off, x2 on via /tmp/qwen4_tail_only, mid-size prefix-hit pairs), then the 4-concurrent image smoke.  Server log carries 'prefill trace' lines per chunk.
#   bash serve_spec_prefill_trace_window_v4.sh      (4 chips, claim qwen4-ss; boot ~20 min warm)
HERE=$(cd "$(dirname "$0")" && pwd); WIN=ptrace; CLAIM_MIN=${CLAIM_MIN:-150}; STRICT=${STRICT:-1}; SB=4
BASE_SPEC=/home/ttuser/ssinghal/qwen4_program/b7/b7-serving/s4/serve_spec/b4_1m_e4m3_tip_k7_vlm_l1s6144.spec.json
O=${O:-/home/ttuser/ssinghal/qwen4_program/b7/b7-serving/serve_spec/ptrace_b4_$(date -u +%m%d_%H%MZ)}; mkdir -p -m 700 $O
python3 -I - <<PY
import hashlib, json
s = json.load(open("$BASE_SPEC")); s["device_model_spec"]["env_vars"]["QWEN4_PREFILL_TRACE"] = "1"
b = (json.dumps(s, indent=2) + "\n").encode(); open("$O/trace.spec.json", "wb").write(b)
g = json.load(open("$BASE_SPEC.gen.json")); g["spec_sha256"] = hashlib.sha256(b).hexdigest(); json.dump(g, open("$O/trace.spec.json.gen.json", "w"), indent=2)
PY
export SPEC=$O/trace.spec.json
. $HERE/serve_spec_lib_v2.sh
STEPS="ptrace"; B=$SB; TIER=1048576
POST=""
start_window
rm -f /tmp/qwen4_tail_only
boot_server
runc ptrace 5400 $O REQ_S=1800 -- $VENV/bin/python $TS/serve_spec_prefill_trace_client_v4.py $URL $O/ptrace.json 66000
cat $O/client_ptrace.out | tee -a $W
grep -a "prefill trace\|prefix call\|prefill phases\|draft hook" $SLOG > $O/trace_lines.txt 2>/dev/null
mkdir -p $O/image
runc imgsmoke4 600 $O/image REQ_S=600 -- $VPY $TS/serve_spec_imgsmoke_v3.py $URL $O/image/imgsmoke4.json 4
cat $O/image/client_imgsmoke4.out | tee -a $W
grep -naE "ValueError|$FORBID" $SLOG | head -n 3 | grep -q . && say "ValueError/forbidden in server log: $(grep -naE "ValueError|$FORBID" $SLOG | head -n 1 | cut -c1-200)"
grep -a "prefill trace\|prefix call\|prefill phases\|draft hook\|\] round " $SLOG > $O/trace_lines.txt 2>/dev/null
mark end
exit 0
