# Variant sets for ../p2_coordinator/ab.sh (source this file, then: G6_VARIANTS="$V_READS" AB_LOGDIR=... ab.sh <tag> <case>).
RBS_PD=/localdev/pmilojevic/campaign/bh-lb-18/slots/chip2/ttnn/ttnn/operations/g6_to_layout/perf_experiments/row_bank_stagger/g6_to_layout_program_descriptor.py
mk() { # name reads writes
  printf '{"name":"%s","pd":"%s","knobs":{"ROW_STAGGER_READS":%d,"ROW_STAGGER_WRITES":%d}}' "$1" "$RBS_PD" "$2" "$3"
}
V_READS="[{\"name\":\"base\"},$(mk r_xy 1 0),$(mk r_lin 2 0),$(mk r_g 3 0)]"
V_WRITES="[{\"name\":\"base\"},$(mk w_xy 0 1),$(mk w_lin 0 2),$(mk w_g 0 3)]"
mke() { # name reads writes abl_defines
  printf '{"name":"%s","pd":"%s","knobs":{"ROW_STAGGER_READS":%d,"ROW_STAGGER_WRITES":%d},"env":{"G6_ABL_DEFINES":"%s"}}' "$1" "$RBS_PD" "$2" "$3" "$4"
}
# Reads only (no writes, no compute) and writes only (no reads, no compute), off vs on.
V_RONLY="[$(mke ro_off 0 0 ABL_NO_WRITES,ABL_NO_COMPUTE),$(mke ro_lin 2 0 ABL_NO_WRITES,ABL_NO_COMPUTE),$(mke ro_xy 1 0 ABL_NO_WRITES,ABL_NO_COMPUTE),$(mke ro_g 3 0 ABL_NO_WRITES,ABL_NO_COMPUTE)]"
V_WONLY="[$(mke wo_off 0 0 ABL_NO_READS,ABL_NO_COMPUTE),$(mke wo_lin 0 2 ABL_NO_READS,ABL_NO_COMPUTE),$(mke wo_xy 0 1 ABL_NO_READS,ABL_NO_COMPUTE),$(mke wo_g 0 3 ABL_NO_READS,ABL_NO_COMPUTE)]"
# Recommended candidate (split-order core index, reads and writes) vs the op, both orders.
V_RW="[{\"name\":\"base\"},$(mk rw_lin 2 2)]"
V_RW_REV="[$(mk rw_lin 2 2),{\"name\":\"base\"}]"
mkd() { # name reads writes  (DRAM only)
  printf '{"name":"%s","pd":"%s","knobs":{"ROW_STAGGER_READS":%d,"ROW_STAGGER_WRITES":%d,"ROW_STAGGER_DRAM_ONLY":true}}' "$1" "$RBS_PD" "$2" "$3"
}
V_RWD="[{\"name\":\"base\"},$(mkd rwd_lin 2 2)]"
V_RWD_REV="[$(mkd rwd_lin 2 2),{\"name\":\"base\"}]"
