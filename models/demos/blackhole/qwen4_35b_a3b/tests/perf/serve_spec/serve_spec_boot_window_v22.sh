#!/bin/bash
# serve_spec_boot_window_v22.sh = v16 copy (v16 frozen): the B=8 K=7 first-boot gates G1-G5 (+ text / prefix pair / image smoke) for the interleave spec (T = wt/qwen4_spec_il, ..._k7int3_pin_il, lib_v3), run dir boot22_b*.
# serve_spec_boot_window_v16.sh = v15 copy (v15 frozen) for the B=8 K=7 64-row verify (wt/qwen4_k7_int): T and (SB=8) SK=7 + the _k7int spec default; run dir boot22_b*.
# serve_spec_boot_window_v15.sh = v14 copy (v14 frozen): accepts the _qsarows_serialgdn spec (SPEC env), run dir boot22_b*.
# serve_spec_boot_window_v14.sh = v12 copy for the B=16 first boot (D-792; v12 frozen). Same script; only the run dir name (boot22_b*).
# serve_spec_boot_window_v12.sh = v2 + the _qsarows spec forced (D-792, B=8 first boot with the K-H rows scorer on; v2 stays frozen).
# serve_spec_boot_window_v2.sh (K-S, KS_B8_B16_SERVE.md, D-759; v1 stays frozen): the FIRST-BOOT window of the Dflash2 spec server at B = SB (4: K 7 | 8: K 3, W = 4 | 16: K 1, W = 2 via QWEN4_DFL_DRAFTER=1), 1M tier, e4m3 pool, the mesh drafter, image-capable class, prefix cache on).  NOT RUN by the builder: the coordinator schedules it.
#   SB=8 bash serve_spec_boot_window_v2.sh        (queue: SB=8 queue_serve_spec_v2.sh boot)      4 chips (claim ``qwen4-ss`` on 0 1 2 3; that name is also the JIT cache dir cache/qwen4-ss: the eval window uses the same one)
# Steps: preflight (spec sha / tree / load) -> claim -> health_1x4 -> TIS run.py boot (SIGTERM-only stop, early stop on a dead engine) -> textn (SB concurrent greedy chats (one per lane)) -> prefix (the same ~2K-token prompt twice: cold, then a prefix-cache hit)
#        -> image (b8 eval_client smoke, UNCHANGED: 5 sequential image requests, one per benchmark) -> stop the server -> serve_spec_facts_v2.py collect: ONE JSON (first_boot.json) + the gates.
# Gates (serve_spec_facts_v2.py): G1 facts (pool layers 10, pages = the spec's, all five boot milestones logged) | G2 every answer non-empty (textn, prefix pair, image smoke) | G3 AL > 1 on each of the SB text requests (server round log)
#        | G4 the second prefix request is a server-side hit | G5 AL(hit) >= 0.95 x AL(cold) (a restored ring; a cold ring would be ~0.83) | window-level: no hang (rc 9), no dead server (rc 6), clean SIGTERM stop.
#        Restore equality: INFO (content / acceptance-sequence common prefix of the cold and the hit run); the bitwise ring check is K-E's tests/perf/draft/draft_restore_cell.py (window v6 chain).  Forbidden strings are WARN here (STRICT=0), not a stop.
# Cost [E]: cold boot 60-90 min (no JIT cache applies to T = wt/qwen4_serve_spec: the kernel path is part of the cache key; D-691 0 / 10627 hits, 47 min for a small diff; + the K=7 verify / chunk GDN / drafter programs + the vision tower), requests ~10 min,
#        stop 3 min: ~1.5-2 h of 4 chips.  CLAIM_MIN default 210.  A boot that times out (rc 2) is not lost: the JIT cache keeps what compiled.
# env: T (default wt/qwen4_serve_spec), SPEC, TASK (qwen4-ss), CLAIM_MIN (210), RUN_TO (7200 s boot timeout), N (192 tokens per text request), STRICT (0), LOAD_MAX (4), REQ_S (600 s per request).
# exit: 0 PASS | 1 a gate FAILED | 2 boot failed | 3 retryable (claim / preflight / load) | 6 server died / forbidden (STRICT=1) | 7 health | 8 client | 9 HANG.   Do not edit while it runs (fixes go in v2).
: ${T:=/home/ttuser/ssinghal/wt/qwen4_spec_il}; export T
[ "${SB:-}" = 8 ] && [ -z "${SPEC:-}" ] && export SK=${SK:-7} SPEC=/home/ttuser/ssinghal/qwen4_program/b7/b7-serving/s4/serve_spec/b8_1m_e4m3_tip_k7_vlm_l1s6144_qsarows_k7int3_pin_il.spec.json
HERE=$(cd "$(dirname "$0")" && pwd); WIN=boot; CLAIM_MIN=${CLAIM_MIN:-210}; STRICT=${STRICT:-0}; N=${N:-192}
: ${SB:?SB=4|8|16}; case $SB in 4|8|16) ;; *) echo "SB=4|8|16"; exit 8;; esac
. $HERE/serve_spec_lib_v3.sh
case $SPEC in *_qsarows*.spec.json) ;; *) SPEC=${SPEC%.spec.json}_qsarows.spec.json;; esac  # v12 (D-792): force the _qsarows spec (QWEN4_QSA_SCORE_ROWS=1; the lib default wins otherwise)
O=${O:-$B7/serve_spec/boot22_b${SB}_$(date -u +%m%d_%H%MZ)}
start_window
EVAL=$P/b8/b8-vision/eval
post() {
  python3 -I $TS/serve_spec_facts_v2.py collect --lanes $SB --log $O/server.log --marks $O/marks.txt --spec $SPEC --dir $O --boot-s $(python3 -I -c "import json;print(json.load(open('$O/boot_cold.json'))['boot_s'])" 2>/dev/null || echo 0) --out $O/first_boot.json 2>&1 | tee $O/facts.txt | tee -a $W
  return ${PIPESTATUS[0]}
}
POST=post
boot_server
runc textn 900 $O REQ_S=${REQ_S:-600} -- $VPY $TS/serve_spec_client_v2.py textn --lanes $SB --url $URL --out $O/client_textn.json --n $N
runc prefix 1200 $O REQ_S=${REQ_S:-600} -- $VPY $TS/serve_spec_client_v2.py prefix --url $URL --out $O/client_prefix.json --n $N
runc image 900 $O REQ_S=${REQ_S:-600} -- $VENV/bin/python $EVAL/eval_client.py smoke --sub $EVAL/subsets --url $URL --out $O/eval_smoke.json
runc metrics 120 $O -- $VPY $TS/serve_spec_client_v2.py metrics --url $URL --out $O/vllm_metrics.json
mark end
exit 0  # the EXIT trap stops the server (SIGTERM), then post() scores the run and its rc becomes the window's
