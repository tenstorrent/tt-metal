#!/bin/bash
# usage: stack_headroom.sh <kernel cache dir...>: per kvd3 TRISC ELF, local-memory headroom = stack top - kernel .bss/.data end
#   - (firmware main frame + sum of every sp decrement in the kernel ELF: an upper bound on the kernel's stack)
B=/home/pjosipovic/tt-metal-worktrees/kvd-strip/runtime/sfpi/compiler/riscv-tt-elf/bin
frames() { $B/objdump -d $1 | awk '/addi\tsp,sp,-[0-9]+/{split($NF,a,","); s+=-a[3]} END{print s+0}'; }
for C in "$@"; do
  for t in trisc0 trisc1 trisc2; do fwf[$t]=$(frames $C/../firmware/$t/$t.elf 2>/dev/null); done
  for k in kvd3_txr_trisc kvd3_worker_trisc; do
    for h in $C/$k/*/; do
      st=$(grep -c KVD_STATS $h/defines_generated.h 2>/dev/null)
      for t in trisc0 trisc1 trisc2; do
        e=$h/$t/$t.elf; [ -f $e ] || continue
        read va ms < <($B/readelf -lW $e | awk '$1=="LOAD" && $3 ~ /0xffb/ {print $3, $6}')
        top=$($B/nm $C/../firmware/$t/$t.elf | awk '/__stack_top/{print "0x"$1}')
        fr=$(frames $e)
        echo "$k stats=$st $t data_end=$(printf %x $((va+ms))) stack_need<=$((fr+fwf[$t])) headroom=$((top-(va+ms)-fr-fwf[$t]))"
      done
    done
  done
done | sort | uniq -c
