T=/mnt/raid/smarton/fasth3-t1895; . $T/box.env
SP=$(ls -d $VENV/lib/python3.10/site-packages)
echo "host=$(hostname -s) dists=$(cd $SP && ls -d *.dist-info | sort | sha256sum | cut -c1-64) n=$(cd $SP && ls -d *.dist-info | wc -l)"
echo "libtorch_cpu=$(sha256sum $SP/torch/lib/libtorch_cpu.so | cut -c1-64) libgomp=$(ls $SP/torch/lib/ | grep -iE 'gomp|omp' | tr '\n' ',') $(cd $SP/torch/lib && sha256sum libgomp*.so* 2>/dev/null | cut -c1-64 | tr '\n' ' ')"
echo "src_py=$(cd $SRC && find . -name '*.py' -type f | sort | xargs sha256sum | sha256sum | cut -c1-64) n=$(cd $SRC && find . -name '*.py' -type f | wc -l) srcc=$(cd ${SRCC:-/nonexistent} 2>/dev/null && find . -name '*.py' -type f | sort | xargs sha256sum | sha256sum | cut -c1-64)"
echo "weights=$(cd $T && grep -E 'weights/|model/' MANIFEST.sha256 | sort -k2 | sha256sum | cut -c1-64) n=$(cd $T && grep -cE 'weights/|model/' MANIFEST.sha256) seed_ex2=$(sha256sum $T/SEED-ex2.sha256 | cut -c1-64) noise45=$(sha256sum $T/noise-s45.sha256 | cut -c1-64) noise46=$(sha256sum $T/noise-s46.sha256 2>/dev/null | cut -c1-64)"
