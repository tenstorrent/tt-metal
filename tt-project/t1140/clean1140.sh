#!/bin/bash
# clean1140.sh: frees the converted-weight caches of task #1140's finished legs (coordinator's disk order of 05:05 PST
# 12-02). CPU only, reads no clip. A cache goes only when every clip that reads it has its record and the chains that
# read it have ended; a leg that failed keeps its cache for the worker to judge. Each target is listed and sized
# first; every rm names its literal path under this task's own data folder. Freed G: clean1140.freed (one line each).
# Launch: ttp detach --step none --idle-ok "waits on the blx04 broker" clean1140 -- bash clean1140.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1140
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
log() { echo "$(now) $*" >> $D/clean1140.log; }
rec() { local l=$1 t; shift; for t in "$@"; do [ -e $R/out/$l/${l%%.*}-$t.json ] || return 1; done; }
over() { local c; for c in "$@"; do [ -e $D/$c.done ] || return 1; done; }
size() { timeout 120 du -xs --block-size=1G "$1" 2>/dev/null | cut -f1; }
freed() {  # <key> <path> <G>: the record the worker's note is written from
  echo "$(now) $1 $2 ${3:-?} G" >> $D/clean1140.freed
  log "freed $2: ${3:-?} G; /home has $(df --output=avail -BG /home | tail -1 | tr -d ' ') free"
  ttp progress report result --key "clean.$1" "task #1140 freed ${3:-?} G: $2 (its legs' clips are kept)" >> $D/clean1140.log 2>&1 || true
}
log "cleaner starts"
tick=0; left=4
while [ $left -gt 0 ]; do
  left=0
  if ls $D/*.safety_stop > /dev/null 2>&1; then log "a device fault is recorded: nothing more is deleted"; break; fi
  # 1. Sulphur 3's published file as converted for our tree: read by the full-steps legs s3da, s3de, s3aa, s3ae (ended;
  # the cleaner freed it at 05:40 PST) and, written again, by the cut check of the 05:50 PST update: seeds 42 and 43
  # and seed 44 with the prompt in base H3's own format (chains s3sw, s3sr)
  if [ -d /home/smarton/fasth3/data/t1140/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln ]; then
    left=$((left + 1))
    if rec s3 alley-10-f49-a-s6 ex4s-10-f49-a-s44 && rec s3.d alley-10-f49-d-s6 ex4s-10-f49-d-s44 ex4s-10-f49-d-s42 ex4s-10-f49-d-s43 ex4so-10-f49-d-s44 && over s3aa s3ae s3sw s3sr; then
      ls /home/smarton/fasth3/data/t1140/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln >> $D/clean1140.log 2>&1
      g=$(size /home/smarton/fasth3/data/t1140/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln)
      rm -rf /home/smarton/fasth3/data/t1140/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln
      freed s3-file /home/smarton/fasth3/data/t1140/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln "$g"
    fi
  elif [ ! -e $D/s3sw.done ] || [ ! -e $D/s3sr.done ]; then left=$((left + 1)); fi
  # 2. tt-metal main's converted Sulphur 3 folder: read by s3mw and, if s3mw did not keep the hedgehog, s3me
  if [ -d /home/smarton/fasth3/data/t1140/dit_cache-main-s3h/minimax-h3/transformer_resident_adaln ]; then
    left=$((left + 1))
    if rec s3h.e alley-10-f49-e-s6 ex4s-10-f49-e-s44 && over s3mw && { [ ! -e $D/s3me.out ] || over s3me; }; then
      ls /home/smarton/fasth3/data/t1140/dit_cache-main-s3h/minimax-h3/transformer_resident_adaln >> $D/clean1140.log 2>&1
      g=$(size /home/smarton/fasth3/data/t1140/dit_cache-main-s3h/minimax-h3/transformer_resident_adaln)
      rm -rf /home/smarton/fasth3/data/t1140/dit_cache-main-s3h/minimax-h3/transformer_resident_adaln
      freed s3-main /home/smarton/fasth3/data/t1140/dit_cache-main-s3h/minimax-h3/transformer_resident_adaln "$g"
    fi
  fi
  # 3. the folder + HyperFlow leaf: read by s3hf only (not written yet at the cleaner's start: counted as left until s3hf ends)
  if [ -d /home/smarton/fasth3/data/t1140/dit_cache-s3h/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 ]; then
    left=$((left + 1))
    if rec s3hf.d ex4s-10-f8-d-s44 c4-10-f8-d-s42 && over s3hf; then
      ls /home/smarton/fasth3/data/t1140/dit_cache-s3h/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 >> $D/clean1140.log 2>&1
      g=$(size /home/smarton/fasth3/data/t1140/dit_cache-s3h/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0)
      rm -rf /home/smarton/fasth3/data/t1140/dit_cache-s3h/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0
      freed s3-hyperflow /home/smarton/fasth3/data/t1140/dit_cache-s3h/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 "$g"
    fi
  elif [ ! -e $D/s3hf.done ]; then left=$((left + 1)); fi
  # 4. the folder + LightX2V leaf: read by s3lx and by the landing head's device run s3ln
  if [ -d /home/smarton/fasth3/data/t1140/dit_cache-s3h/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 ]; then
    left=$((left + 1))
    if rec s3lx.d ex4s-10-f4-d-s44 c4-10-f4-d-s42 && rec s3lx ex4s-10-f4-a-s44 && over s3lx s3ln; then
      ls /home/smarton/fasth3/data/t1140/dit_cache-s3h/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 >> $D/clean1140.log 2>&1
      g=$(size /home/smarton/fasth3/data/t1140/dit_cache-s3h/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0)
      rm -rf /home/smarton/fasth3/data/t1140/dit_cache-s3h/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0
      freed s3-lightx2v /home/smarton/fasth3/data/t1140/dit_cache-s3h/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 "$g"
    fi
  elif [ ! -e $D/s3lx.done ] || [ ! -e $D/s3ln.done ]; then left=$((left + 1)); fi
  tick=$((tick + 1)); [ $tick -le 900 ] || { log "15 h: stops with $left caches left"; break; }
  [ $left = 0 ] || sleep 60
done
log "cleaner done: $left caches left"
