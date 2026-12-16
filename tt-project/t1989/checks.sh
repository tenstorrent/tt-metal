#!/bin/bash
# fix round of #1989: the revised patch's tests on base, on the patch, with a mode set and with a mistyped value
C=/home/smarton/fasth3/data/t1989/ltx-server; F=/home/smarton/fasth3/data/t1989/fix1; BASE=ea56d04505b55ebc3d857885b340047fa7302616
HEAD=$(git -C $C rev-parse HEAD)
rm -rf $F/base $F/flip $F/typo; mkdir -p $F/base $F/flip $F/typo
git -C $C archive $BASE | tar -x -C $F/base; cp $C/tests/test_audio_export_step.py $F/base/tests/
for d in flip typo; do git -C $C archive $HEAD | tar -x -C $F/$d; done
sed -i 's|^AUDIO_EXPORT_STEP: dict\[str, str\] = {}$|AUDIO_EXPORT_STEP: dict[str, str] = {"h3-10eros-max": "side_cut"}|' $F/flip/ltx_server/h3.py
sed -i 's|^AUDIO_EXPORT_STEP: dict\[str, str\] = {}$|AUDIO_EXPORT_STEP: dict[str, str] = {"h3-10eros-max": "side cut"}|' $F/typo/ltx_server/h3.py
grep -n "^AUDIO_EXPORT_STEP" $F/flip/ltx_server/h3.py $F/typo/ltx_server/h3.py $C/ltx_server/h3.py
run() { # name dir files...
  local n=$1 d=$2; shift 2
  (cd $d && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. $C/.venv/bin/python -m pytest -q -p no:cacheprovider -rfE "$@" > $F/$n.log 2>&1; echo "$n rc=$? $(tail -1 $F/$n.log | cut -c1-200)")
  grep -E "^(FAILED|ERROR) " $F/$n.log | cut -c1-200 | head -8
}
echo "patch head $HEAD"
run base-newtest $F/base tests/test_audio_export_step.py
run patched $C tests/test_audio_export_step.py tests/test_audio_limit.py
run flip $F/flip tests/test_audio_export_step.py tests/test_audio_limit.py
run typo $F/typo tests/test_audio_export_step.py tests/test_audio_limit.py
(cd $F/flip && PYTHONPATH=. $C/.venv/bin/python -c "import ltx_server, sys; from ltx_server import h3; print('flip imports', ltx_server.__file__, h3.audio_export_step('h3-10eros-max'))")
# the two existing test files the patch adds lines to: same failures on base, patch and with a mode set
run base-h3 $F/base tests/test_h3.py tests/test_h3_swap.py
run patched-h3 $C tests/test_h3.py tests/test_h3_swap.py
run flip-h3 $F/flip tests/test_h3.py tests/test_h3_swap.py
for n in base-h3 patched-h3 flip-h3; do grep -E "^(FAILED|ERROR) " $F/$n.log | sed 's/ - .*//' | sort > $F/$n.fail; echo "$n failures: $(wc -l < $F/$n.fail)"; done
diff $F/base-h3.fail $F/patched-h3.fail > /dev/null && echo "h3 files: base and patched fail the same tests" || echo "h3 files: DIFFER base vs patched"
diff $F/base-h3.fail $F/flip-h3.fail > /dev/null && echo "h3 files: base and flip fail the same tests" || echo "h3 files: DIFFER base vs flip"
