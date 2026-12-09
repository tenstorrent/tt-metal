#!/bin/bash
# usage: run.sh <out.jsonl> <extra env...> -- <test ids>
S=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip3
OUT=$1; shift
cd /localdev/pmilojevic/rec13/pin
flock $TT_DEVICE_LOCK_FILE timeout 900 env PYTHONPATH=/localdev/pmilojevic/rec13/pin:/localdev/pmilojevic/rec13/shim13:$S/ttnn:$S:$S/tools G6_SHIM=1 G6_SHIM_NOFB=1 G6_SHIM_STRICT=1 G6_SHIM_OPS=${OPS-fill} G6_TESTS_OUT=$OUT $S/python_env/bin/python -m pytest -p g6_ttnn_tests_plugin -c /localdev/pmilojevic/rec13/pin/pytest.ini --rootdir /localdev/pmilojevic/rec13/pin -q -p no:cacheprovider "$@" 2>&1 | grep -E "passed|failed|PASS|FAIL|Error|error" | tail -30
