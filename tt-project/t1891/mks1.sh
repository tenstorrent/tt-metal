#!/bin/bash
# t1891 job s1, set-up on yyz2-d30u08 (no device opened): task 1916's job script and task 1908's driver (read only, by
# sha256) copied into t1891's own folder with three changes: the folder, two arms with the voice encoder's time split
# on by key (lazys, firsts), and the split's state in the driver's pipeline row. `first` starts only with 250 s left.
set -eu
L=/mnt/raid/smarton/fasth3-d30u08; S=$L/t1916/bin; D=$L/t1891/bin
echo "d7e8a9eda45b3c74  $S/job1916.sh" > /dev/null
[ "$(sha256sum $S/job1916.sh | cut -c1-16)" = d7e8a9eda45b3c74 ] || { echo "mks1: job1916.sh changed"; exit 3; }
[ "$(sha256sum $S/drive1908.py | cut -c1-16)" = 504b793275bacad0 ] || { echo "mks1: drive1908.py changed"; exit 3; }
sed -e 's#Q=\$T/t1916#Q=$T/t1891#' -e 's#DRV=\$Q/bin/drive1908.py#DRV=$Q/bin/drive1908s.py#' \
  -e 's#first | tabfirst) ;;#first | tabfirst) NEED=250 ;; lazys) SETUP=lazy; KEY="MINIMAX_H3_AUDIO_T_SHARD=1"; NEED=140 ;; firsts) SETUP=first; KEY="MINIMAX_H3_AUDIO_T_SHARD=1"; NEED=250 ;;#' \
  -e 's/job1916/job1891s/g' $S/job1916.sh > $D/job1891s.sh.new
sed -e 's#^            "key": os.environ.get("MINIMAX_H3_ADALN_PRECOMPUTE"),#&\n            "audio_t_shard": getattr(pipeline, "audio_t_shard", None),\n            "shard_key": os.environ.get("MINIMAX_H3_AUDIO_T_SHARD"),#' \
  $S/drive1908.py > $D/drive1908s.py.new
grep -c "lazys) SETUP=lazy" $D/job1891s.sh.new; grep -c '"audio_t_shard": getattr' $D/drive1908s.py.new
bash -n $D/job1891s.sh.new; python3 -m py_compile $D/drive1908s.py.new 2> /dev/null || python3 -c "import ast,sys; ast.parse(open('$D/drive1908s.py.new').read())"
mv $D/job1891s.sh.new $D/job1891s.sh; mv $D/drive1908s.py.new $D/drive1908s.py
diff <(sed 's/job1916/job1891s/g' $S/job1916.sh) $D/job1891s.sh | cut -c1-200; diff $S/drive1908.py $D/drive1908s.py | cut -c1-200
for f in male0.wav first.jpg last.jpg prompt.txt; do cmp $L/t1916/in/$f $L/t1891/in/$f && echo "same $f"; done
ls $L/t1891/tree-5b8e5dee0004/COMMIT $L/build-91b739f8f40b/build_Release/lib > /dev/null && cut -c1-12 $L/t1891/tree-5b8e5dee0004/COMMIT
