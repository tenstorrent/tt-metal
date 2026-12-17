#!/bin/bash
# serve_spec_eval_window_v22.sh = v20 copy (v20 frozen) for the B=8 K=7 spec server WITH prefill/decode interleave: T = wt/qwen4_spec_il, SPEC = ..._k7int3_pin_il (QWEN4_CHUNKED_PREFILL=1 + QWEN4_SPEC_CHUNKED_PREFILL=1, chunked8k keys, kernel path = the pin tree: warm JIT), lib_v3 (preflight accepts the sidecar kp), run dir eval22_b*.  Use: SB=8 STEPS=agentx.
# serve_spec_eval_window_v20.sh = v16 copy (v16 frozen) for the PLE-pin AgentX re-run: T = wt/qwen4_k7_pin, SB=8 spec = ..._k7int3_pin (QWEN4_PLE_HOST_PIN=1 + STEP_TIMING(_RAW)), run dir eval22_b*, AgentX arm waits up to 1800 s for load1 <= 4.  Use: SB=8 STEPS=agentx.
#!/bin/bash
# serve_spec_eval_window_v16.sh = v15 copy (v15 frozen) for the B=8 K=7 64-row verify (wt/qwen4_k7_int): T and (SB=8) SK=7 + the _k7int spec default; run dir eval16_b*.
# serve_spec_eval_window_v15.sh = v14 copy (v14 frozen): accepts the _qsarows_serialgdn spec (SPEC env), run dir eval16_b*.
# serve_spec_eval_window_v14.sh = v13 copy for the B=16 eval (D-792; v13 frozen): run dir eval16_b*, default STEPS "image gpqa tau agentx".
# serve_spec_eval_window_v13.sh = v12 + the imgsmoke4 guard skips the benign 'APC loss ... recompute' line (v12 B=8 window stopped on it, 03:16Z; the lib guard already excludes it), default STEPS "image agentx gpqa", run dir eval13_b*.
# serve_spec_eval_window_v12.sh = v11 with STEPS default "gpqa tau image agentx" and run dir eval12_b* (D-792 B=8/16 full eval; v11 stays frozen).
# serve_spec_eval_window_v11.sh (scorer-on GPQA + image recheck, D-788; v3 stays frozen): v3 with SPEC forced to the _qsarows spec (QWEN4_QSA_SCORE_ROWS=1) and STEPS default "image gpqa" (imgsmoke4, eval smoke, 950 images, GPQA 198; no tau/agentx).  SB=4 only.
# serve_spec_eval_window_v2.sh (K-S, KS_B8_B16_SERVE.md, D-759; v1 stays frozen): GPQA Diamond + tau2 airline + the image suite + the AgentX served run through the Dflash2 SPEC server in ONE server session (B = SB lanes, client concurrency c = SB), the existing harnesses UNCHANGED.
# SB = 4 | 8 | 16 (K 7 | 3 | 1).  STEPS (default "gpqa tau image agentx") picks the steps: the accuracy steps are the same gates at every B; agentx is E6 (>= 1.10 x the AR run of the same B: W-B0 69.85 tok/s/user at c = 4, the 173 tok/s total of c = 8, 224.7 total of c = 16).  NOT RUN by
# the builder: the coordinator schedules it after the first-boot window (same spec file, same TASK / JIT cache -> a warm ~26 min boot) and after K-A's accuracy verdict.
#   SB=8 bash serve_spec_eval_window_v2.sh        (queue: SB=8 queue_serve_spec_v2.sh eval)       4 chips (claim ``qwen4-ss``)
# Harness (reused, not edited; the AR numbers came from the same files):  GPQA  b7-serving/s4/eval_think/eval_think_client.py smoke | gpqa (198 rows, greedy, thinking high, max_tokens 15400, --B 4)   [eval_final_v3.sh gpqa, B = 8 there]
#   tau2  eval_think_client.py toolsmoke, tau_run_v2.py (50 airline tasks, agent thinking high, max_tokens 15400, simulator = the served model, --B 4)      image  b8/b8-vision/eval/eval_client.py smoke | run (the fixed 950-sample order, greedy, thinking off, --B 4)
# Reports: eval_think_report_v4.py (gpqa / tau) and b8 eval_report.py (image), then serve_spec_gate_v2.py (v1's E1-E5 for the steps that ran + E6): E1 GPQA >= 153 / 198 | E2 tau2 >= 31 / 50 | E3 image no more than 1.5 pp below the AR run on the same 950 samples | E4 every eval ran to the end | E5 clean stop,
# no forbidden string.  AR vs spec on the same prompts: serve_spec_compare_v1.py (gpqa, image text identity), eval_think_compare_v2.py (gpqa / tau class flips), eval_report.py --host <AR image dir> --device <this> (paired McNemar).
# Cost [E] (at c = 4, AL ~3): warm boot ~26 min + GPQA ~30 min (AR B = 8: 1341 s; 27 of 198 rows run to 15400 tokens at ~125 tok/s) + tau ~20 min (AR 626 s) + image ~15 min (AR 730 s) + stop 3 min = ~1.7 h of 4 chips; a COLD boot adds 35-65 min.  CLAIM_MIN default 300.
# env: STEPS ("gpqa tau image"), T, SPEC, TASK (qwen4-ss: the boot window's cache), CLAIM_MIN (300), RUN_TO (7200), GPQA_BUDGET_S (5400), TAU_BUDGET_S (9000), IMG_BUDGET_S (2700), LOAD_MAX (4), STRICT (1: a forbidden string stops the window).
# Stop rule: FORBID guard every 2 s during a client step -> SIGTERM only, claim released by the trap, no reset tool.  exit: as serve_spec_lib_v3.sh (0 PASS | 1 a gate FAILED | 2 boot | 3 retryable | 6 | 7 | 8 | 9 HANG | 10 partial).  Do not edit while it runs (v3).
: ${T:=/home/ttuser/ssinghal/wt/qwen4_spec_il}; export T
[ "${SB:-}" = 8 ] && [ -z "${SPEC:-}" ] && export SK=${SK:-7} SPEC=/home/ttuser/ssinghal/qwen4_program/b7/b7-serving/s4/serve_spec/b8_1m_e4m3_tip_k7_vlm_l1s6144_qsarows_k7int3_pin_il.spec.json
HERE=$(cd "$(dirname "$0")" && pwd); WIN=eval; CLAIM_MIN=${CLAIM_MIN:-300}; STRICT=${STRICT:-1}
: ${SB:?SB=4|8|16}; case $SB in 4|8|16) ;; *) echo "SB=4|8|16"; exit 8;; esac
. $HERE/serve_spec_lib_v3.sh  # v2 lib is frozen and unchanged: sourced as is
case $SPEC in *_qsarows*.spec.json) ;; *) SPEC=${SPEC%.spec.json}_qsarows.spec.json;; esac  # force the qsarows spec (lib default wins otherwise)
O=${O:-$B7/serve_spec/eval22_b${SB}_$(date -u +%m%d_%H%MZ)}; STEPS=${STEPS:-"image gpqa tau agentx"}; B=$SB; DUR=${DUR:-1800}; TIER=1048576; AXC=$S4/agentx_window/agentx_client_v4.py
GPQA_BUDGET_S=${GPQA_BUDGET_S:-5400}; TAU_BUDGET_S=${TAU_BUDGET_S:-9000}; IMG_BUDGET_S=${IMG_BUDGET_S:-2700}
CSV=$S4/gpqa_data/gpqa_diamond.csv; EVAL=$P/b8/b8-vision/eval
REF_GPQA=$S4/gpqa_data/runs/w1v4_gpqa1m_1212_2200Z; REF_TAU=$EV/runs/w2v4_tau1m_1213_0108Z; REF_IMG=$B7/agentx_imgeval2_1213_0652Z  # the AR runs on the final config (D-645 / D-649 / D-657)
start_window
# GPQA terms: rows and answers of the real csv live ONLY under s4/gpqa_data/ (eval_think_build.py refuses another path): the gpqa run dir is there, $O/gpqa a symlink to it
GD=$S4/gpqa_data/runs/serve_spec_$(basename $O)_gpqa
case " $STEPS " in *" gpqa "*) mkdir -p -m 700 $GD; ln -s $GD $O/gpqa;; esac
for k in $STEPS; do mkdir -p -m 700 $O/$k; printf '{"kind": "%s", "tier": 16000, "serving_tier": 1048576, "B": %s, "tip": "wt/qwen4_serve_spec %s, K=$SK spec server", "steps": "smoke", "synthetic": false, "dry": false}\n' $k $B "$(git -C $T rev-parse --short=11 HEAD)" > $O/$k/meta.json; done
case " $STEPS " in *" gpqa "*)  # host-only data build (the rows of the AR run: same csv, same shuffle seed)
  mkdir -p $O/gpqa/smoke_data; python3 -I $EV/eval_think_build.py --synthetic 3 --out $O/gpqa/smoke_data > $O/gpqa/smoke_build.txt 2>&1 || { say "smoke rows build failed"; exit 5; }
  python3 -I $EV/eval_think_build.py --csv $CSV --expect 198 --out $GD/data > $O/gpqa/build.txt 2>&1 || { say "GPQA rows build failed: $(tail -n 2 $O/gpqa/build.txt)"; exit 5; }; cp $O/gpqa/data/build.json $O/gpqa/build.json;; esac
post() {
  for k in gpqa tau; do case " $STEPS " in *" $k "*)
    ln -f $O/server.log $O/$k/server_cold.log 2>/dev/null || cp -p $O/server.log $O/$k/server_cold.log; cp $O/boot_cold.json $O/shutdown.txt $O/$k/
    python3 -I $EV/eval_think_report_v4.py $k $O/$k > $O/$k/report.txt 2>&1; grep -E "^(GATE |GPQA REPORT|TAU REPORT|RESULT)" $O/$k/report.txt | tee -a $W
    ref=$([ $k = gpqa ] && echo $REF_GPQA || echo $REF_TAU); python3 -I $EV/eval_think_compare_v2.py $k $O/$k $ref 2>&1 | tee $O/$k/compare_ar.txt | tee -a $W;; esac; done
  case " $STEPS " in *" gpqa "*) python3 -I $TS/serve_spec_compare_v1.py gpqa $O/gpqa/gpqa.json.jsonl $REF_GPQA/gpqa.json.jsonl 2>&1 | tee $O/gpqa/compare_text.txt | tee -a $W;; esac
  case " $STEPS " in *" image "*)
    ln -f $O/server.log $O/image/server_cold.log 2>/dev/null || cp -p $O/server.log $O/image/server_cold.log; cp $O/boot_cold.json $O/image/
    python3 -I $EVAL/eval_report.py --device $O/image --sub $EVAL/subsets > $O/image/image_report.txt 2>&1; grep -E "^  (ALL|MMMU|MathVista|RealworldQA|OCRBench|ChartQA) " $O/image/image_report.txt | tee -a $W
    python3 -I $EVAL/eval_report.py --host $REF_IMG --device $O/image --sub $EVAL/subsets > $O/image/image_paired.txt 2>&1; grep -E "^  (ALL|DECISION)" $O/image/image_paired.txt | tee -a $W
    python3 -I $TS/serve_spec_compare_v1.py image $O/image/eval_run.json.jsonl $REF_IMG/eval_run.json.jsonl 2>&1 | tee $O/image/compare_text.txt | tee -a $W;; esac
  case " $STEPS " in *" agentx "*) python3 -I $TS/serve_spec_agentx_v1.py report $O/agentx/agentx.json --B $B 2>&1 | tee $O/agentx/agentx_report.txt | tee -a $W;; esac
  python3 -I $TS/serve_spec_gate_v2.py $O --B $B 2>&1 | tee $O/eval_gates.txt | tee -a $W; return ${PIPESTATUS[0]}
}
POST=post
boot_server
for k in $STEPS; do case $k in
  gpqa) runc gpqa_smoke 600 $O/gpqa REQ_S=600 -- $VPY $EV/eval_think_client.py smoke --rows $O/gpqa/smoke_data/rows.jsonl --url $URL --out $O/gpqa/smoke.json
        grep -q '"verdict": "FAIL"' $O/gpqa/smoke.json 2>/dev/null && stop_window 1 "gpqa smoke FAILED: no GPQA score through a broken request path"
        say "gpqa: client budget $GPQA_BUDGET_S s, 198 rows, c=$B"
        runc gpqa $(( GPQA_BUDGET_S + 900 )) $O/gpqa REQ_S=900 -- $VPY $EV/eval_think_client.py gpqa --rows $O/gpqa/data/rows.jsonl --B $B --tier 16000 --budget-s $GPQA_BUDGET_S --url $URL --out $O/gpqa/gpqa.json;;
  tau)  runc tau_smoke 1500 $O/tau REQ_S=900 -- $VPY $EV/eval_think_client.py toolsmoke --url $URL --out $O/tau/toolsmoke.json
        grep -q '"verdict": "FAIL"' $O/tau/toolsmoke.json 2>/dev/null && stop_window 1 "toolsmoke FAILED: no tau score through a broken tool-result path"
        say "tau: client budget $TAU_BUDGET_S s, 50 tasks, c=$B"
        runc tau $(( TAU_BUDGET_S + 1500 )) $O/tau REQ_S=900 -- $TPY -I $EV/tau_run_v2.py --B $B --budget-s $TAU_BUDGET_S --url $URL --out $O/tau/tau.json;;
  image) runc imgsmoke4 600 $O/image REQ_S=600 -- $VPY $TS/serve_spec_imgsmoke_v3.py $URL $O/image/imgsmoke4.json 4
        cat $O/image/client_imgsmoke4.out | tee -a $W
        grep -naE "ValueError|$FORBID" $SLOG | grep -v "prefix_cache.py.*APC loss" | head -n 3 | grep -q . && stop_window 1 "imgsmoke4: ValueError / forbidden string in the server log: $(grep -naE "ValueError|$FORBID" $SLOG | grep -v "prefix_cache.py.*APC loss" | head -n 1 | cut -c1-200)"
        grep -q '"verdict": "PASS"' $O/image/imgsmoke4.json || stop_window 1 "imgsmoke4 FAILED"
        runc image_smoke 600 $O/image REQ_S=600 -- $VENV/bin/python $EVAL/eval_client.py smoke --sub $EVAL/subsets --url $URL --out $O/image/eval_smoke.json
        say "image: 950 samples, c=$B, budget $IMG_BUDGET_S s"
        runc image_run $(( IMG_BUDGET_S + 1800 )) $O/image REQ_S=600 -- $VENV/bin/python $EVAL/eval_client.py run --sub $EVAL/subsets --B $B --budget-s $IMG_BUDGET_S --url $URL --out $O/image/eval_run.json;;
  agentx) l=$(cut -d' ' -f1 /proc/loadavg); n=0; while awk -v l=$l 'BEGIN{exit !(l>4)}' && [ $n -lt 1800 ]; do sleep 30; n=$((n+30)); l=$(cut -d' ' -f1 /proc/loadavg); done
        awk -v l=$l 'BEGIN{exit !(l>4)}' && say "WARN CONTAMINATED: load1 $l > 4 at the AgentX timing arm (waited $n s)" || say "load1 $l <= 4 at the AgentX timing arm"
        runc agentx_probe 1200 $O/agentx REQ_S=900 -- $VENV/bin/python $AXC probe --tier $TIER --words 9000 --url $URL --out $O/agentx/probe.json
        runc agentx_ie 1200 $O/agentx REQ_S=900 -- $VENV/bin/python $AXC ie --url $URL --out $O/agentx/ie.json
        say "agentx: c=$B, DUR $DUR s, tier $TIER, --fresh-cache (the AR runs: the same client, DUR 1800)"
        runc agentx $(( DUR + 10800 + 900 )) $O/agentx REQ_S=900 -- $VENV/bin/python $AXC run --B $B --tier $TIER --duration $DUR --fresh-cache --url $URL --out $O/agentx/agentx.json;;
  *) say "unknown step $k"; exit 3;;
esac; done
mark end
exit 0  # the EXIT trap stops the server (SIGTERM), then post() scores what ran and its rc becomes the window's
