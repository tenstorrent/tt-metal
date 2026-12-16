T=/mnt/raid/smarton/fasth3-t1895; . $T/box.env
echo "host=$(hostname -s) manifest=$(sha256sum $T/MANIFEST.sha256 | cut -c1-64) lines=$(wc -l < $T/MANIFEST.sha256)"
echo "ref1517=$(sha256sum $T/bin/ref1517.py | cut -c1-64) job=$(sha256sum $T/bin/job1895a.sh | cut -c1-64)"
echo "src_commit=$(git -C $SRC rev-parse HEAD 2>/dev/null || echo none) python=$($VENV/bin/python -I -V 2>&1)"
echo "freeze=$($VENV/bin/python -I -m pip freeze 2>/dev/null | sort | sha256sum | cut -c1-64) torch=$($VENV/bin/python -I -c 'import torch;print(torch.__version__, torch.__config__.parallel_info().split(chr(10))[1:3])' 2>&1 | tail -1 | cut -c1-200)"
echo "cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs) kernel=$(uname -r)"
