#!/bin/bash
# [DROP] qsr_gn_modes.sh SUITE: run Quasar group_norm SUITE (oft | t1) four times -- plain, lightweight kernel asserts,
# watcher, watcher + asserts -- with the same variables .github/actions/setup-job exports for its enable-watcher and
# enable-lightweight-kernel-asserts inputs, then print each run's kernel code-segment sizes (tests/pipeline_reorg/elf_regions.py).
# A fresh TT_METAL_CACHE per mode keeps the sizes of one mode apart from the next. Exits non-zero if any run fails.
SUITE=$1
OFT=models/experimental/ops/quasar/tests/oft_ops/test_group_norm.py
T1="models/experimental/ops/quasar/tests/tier1_ops/single_device/test_group_norm.py models/experimental/ops/quasar/tests/tier1_ops/single_device/test_dit_fused_distributed_groupnorm.py"
WATCH="TT_METAL_WATCHER=2 TT_METAL_WATCHER_APPEND=1 TT_METAL_WATCHER_NOINLINE=1 TT_METAL_WATCHER_DISABLE_ETH=1"
LWA="TT_METAL_LIGHTWEIGHT_KERNEL_ASSERTS=1"
fail=0
for MODE in plain lwa watcher both; do
  case $MODE in plain) X="";; lwa) X="$LWA";; watcher) X="$WATCH";; both) X="$WATCH $LWA";; esac
  C=/tmp/qsr_gn_cache_${SUITE}_${MODE}
  rm -rf "${C:?}"
  echo "QSR_GN_MODE ${SUITE} ${MODE} start: ${X:-(none)}"
  if [ "$SUITE" = oft ]; then
    env $X TT_METAL_CACHE=$C TT_METAL_LOG_KERNELS_COMPILE_COMMANDS=1 TTNN_GRAPH_OPS_UINT32_AS_INT32=1 TTNN_GRAPH_OPS_BF8_AS_BF16=1 \
      TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="3,2" pytest -v -n 0 -m emulator $OFT > /tmp/qsr_gn_${SUITE}_${MODE}.log 2>&1
  else
    env $X TT_METAL_CACHE=$C TT_METAL_LOG_KERNELS_COMPILE_COMMANDS=1 pytest -v -n 0 $T1 > /tmp/qsr_gn_${SUITE}_${MODE}.log 2>&1
  fi
  rc=$?
  [ $rc = 0 ] || fail=1
  L=/tmp/qsr_gn_${SUITE}_${MODE}.log
  echo "QSR_GN_MODE ${SUITE} ${MODE} rc=${rc} | $(grep -aE '(passed|failed|skipped|error|no tests ran).* in [0-9.]+s' $L | tail -1 | tr -d '=') | overflow lines: $(grep -ac 'overflows region' $L)"
  grep -aE '^(FAILED|ERROR) ' $L | head -20 | sed "s/^/QSR_GN_MODE ${SUITE} ${MODE} /"
  grep -a 'overflows region' $L | head -5 | sed "s/^/QSR_GN_MODE ${SUITE} ${MODE} /"
  [ $rc = 0 ] || tail -40 $L | sed "s/^/QSR_GN_MODE ${SUITE} ${MODE} tail: /"
  # The compile commands name each kernel through their -o path (.../kernels/<kernel>/<hash>/<trisc|dm>N/...).
  for K in groupnorm groupnorm_sharded_v2 welford_groupnorm_metal2; do
    echo "QSR_GN_FLAGS ${SUITE} ${MODE} ${K}: $(grep -a 'compile cmd' $L | grep -aE "/kernels/${K}/[0-9]+/trisc" | grep -aoE ' -O[0-3s] | -DLIGHTWEIGHT_KERNEL_ASSERTS | -DWATCHER_ENABLED ' | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
  done
  python3 tests/pipeline_reorg/elf_regions.py $C --tsv /tmp/qsr_gn_regions_${SUITE}_${MODE}.tsv | sed "s/^ELF_REGIONS/ELF_REGIONS ${SUITE} ${MODE}/"
  # Every build's code segment, for the group_norm compute kernels: kernel, processor, bytes.
  awk -F'\t' -v s="${SUITE}" -v m="${MODE}" '$3=="region0" && $1 ~ /groupnorm/ && $2 ~ /^trisc/ {print "QSR_GN_BUILD", s, m, $1, $2, $4}' /tmp/qsr_gn_regions_${SUITE}_${MODE}.tsv | sort
  rm -rf "${C:?}"
done
exit $fail
