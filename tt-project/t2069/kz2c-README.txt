kz2c: kernel-zone split of sparse_ring_sdpa as forward 4 of C2S mode full calls it (t840's tool, lightly adapted)

Files (this folder):
  kz2c-prof.py   prof840.py with the streaming table re-picked (688 dropped; 748 closes slot 22 = S2 + S2b, both "math")
  kz2c-mask.py   rebuilds forward 4's local plan on CPU from the tree's own functions; asserts full1's mask hash
  kz2c_drv.py    t840/test_t840_profile.py imported unchanged + block_counts added to every sparse_ring_sdpa call
  kz2c-job.sh    the device job: unit prof (profiled), then unit plain (unprofiled reference), exit 0 / 7 / 6

CPU prep (done 12-17, redo only if land2d's kernels or the tree change):
  K=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels; X=/home/smarton/fasth3/data/t2069/tmp/kz2c
  git -C /home/smarton/fasth3/data/t2069/land2d archive ce7d111b5cdd $K | tar x -C $X/base
  cp -r /home/smarton/fasth3/data/builds/91b739f8f40b/$K $X/target/$K
  fasth3-cpu python -I kz2c-prof.py $X/target $X/base /home/smarton/fasth3/tt-metal/tt-project/t840/t767_prof.hpp
    -> reader 37 marks, streaming 27, sparse_ring_sdpa.cpp 1: all apply
  PYTHONPATH=<tree>:<build>/ttnn fasth3-cpu python kz2c-mask.py $X/kz2c-mask.npz   -> hash matches full1: True

Submit (one blx04 job; send again on exit 7):
  Q=/home/smarton/fasth3/data/t2069; T=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2069/tt-project/t2069
  printf '%s\n' ID=kz2c-t2069-1 TASK=t2069 CONFIG=kz2c-t2069-1 TIMEOUT=600 WORKDIR=$Q ENV=$T/env2069.yaml \
    "CMD=bash $T/kz2c-job.sh 570" "# blx04 reason: <why>" > $Q/kit/job-kz2c-1.spec
  FASTH3_BLX04_REASON="<why>" bash $T/blx04-submit.sh $Q/kit/job-kz2c-1.spec

Reduce (CPU, after exit 0):
  O=/home/smarton/fasth3/data/t2069/out/kz2c; P=/home/smarton/fasth3/tt-metal/tt-project
  $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python $P/t840/reduce840.py $O/prof > $O/prof/reduce.log 2>&1
  $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python $P/t840/table840.py $O/prof \
    --unprof $O/plain/results.jsonl --json $O/prof/table.json --chips 10240 > $O/prof/table.txt
  Buckets: 1 compute, 2 ring K/V (reader slot 16 wait), 3 mask pass, 4 sync waits, 5 rest; profiler cost = profiled
  op_ms - plain op_ms (table840 scale(): taken out of loop code first).
