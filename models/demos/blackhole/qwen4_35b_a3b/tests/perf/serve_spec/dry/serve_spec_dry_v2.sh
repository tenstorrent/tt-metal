#!/bin/bash
# serve_spec_dry_v2.sh [boot|eval] (K-S, D-759; SB=4|8|16, default 8; v1 stays): CPU-only dry run of the two serve-spec windows against a mock server (fake chips.sh / run.py, the REAL clients, collector, reports and gates).  Needs port 8000 free; touches no chip, no real claim.
#   bash serve_spec_dry_v1.sh boot   -> the first-boot window must end rc 0 with every gate PASS (AL 3, a prefix hit, the facts)
#   bash serve_spec_dry_v1.sh eval   -> the eval window (STEPS "gpqa image": tau needs the tau venv) must reach the gate script: the mock answers 'Answer: A' to everything, so E1 / E3 FAIL (rc 1) is the expected verdict
HERE=$(cd "$(dirname "$0")" && pwd); TS=$(dirname $HERE); WHAT=${1:-boot}; SB=${SB:-8}; SK=$(case $SB in 4) echo 7;; 8) echo 3;; 16) echo 1;; esac); REAL=/home/ttuser/ssinghal/qwen4_program
curl -s -m 2 http://127.0.0.1:8000/health > /dev/null && { echo "port 8000 is in use: not starting"; exit 3; }
D=$(mktemp -d ${CLAUDE_JOB_DIR:-/tmp}/serve_spec_dry_XXXXXX); mkdir -p $D/P/bin $D/venv/bin; ln -s $REAL/b7 $D/P/b7; ln -s $REAL/b8 $D/P/b8; ln -s /usr/bin/python3 $D/venv/bin/python
cat > $D/P/bin/chips.sh <<'EOS'
#!/bin/bash
case $1 in acquire) echo "CLAIMED chips 0 1 2 3 for $2";; renew) echo RENEWED;; release) echo RELEASED;; run) shift 2; [ "$1" = "--" ] && shift; exec "$@";; esac
EOS
echo 'print("HEALTH all_gather ring 1x4 ok = True")' > $D/P/bin/health_1x4.py; chmod +x $D/P/bin/chips.sh
cp $HERE/fake_run_py_v2.py $D/run.py; cp $HERE/mock_server_v2.py $D/
PYENV=/home/ttuser/ssinghal/main/tt-metal/python_env/bin
( cd /home/ttuser/ssinghal/wt/qwen4_serve_spec && PYTHONPATH=. TT_METAL_MOCK_CLUSTER_DESC_PATH=/home/ttuser/ssinghal/main/tt-metal/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml nice -n 19 taskset -c 4-7,12-15 $PYENV/python $TS/make_spec_runtime_v2.py gen --B $SB --k $SK --out $D/spec.json 2>&1 | tail -n 1 )
export P=$D/P TIS=$D VENV=$D/venv VPY=$D/venv/bin/python TPY=$D/venv/bin/python SPEC=$D/spec.json DRY_DIR=$D O=$D/dry${WHAT}_$$ LOAD_MAX=100 CLAIM_MIN=5 RUN_TO=120 N=48 SB=$SB SK=$SK MOCK_B=$SB MOCK_PAGES=$(python3 -I -c "import json;print(json.load(open('$D/spec.json.gen.json'))['pages'])")
export REAL_P=$REAL
case $WHAT in boot) bash $TS/serve_spec_boot_window_v2.sh; rc=$?;; eval) STEPS="gpqa image" bash $TS/serve_spec_eval_window_v2.sh; rc=$?;; esac
echo "DRY $WHAT window rc=$rc dir $D"; tail -n 14 $O/window.out | cut -c1-240
curl -s -m 2 http://127.0.0.1:8000/health > /dev/null && { echo "DRY: the mock server is STILL ALIVE after the window (stop rule broken)"; exit 9; }
rm -rf $REAL/b7/b7-serving/s4/gpqa_data/runs/serve_spec_dry${WHAT}_$$_gpqa  # the eval dry builds the real csv's rows under gpqa_data (GPQA terms): nothing of the dry stays there
exit $rc
