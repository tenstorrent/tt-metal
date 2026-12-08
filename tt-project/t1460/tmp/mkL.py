import re, sys
src = open("run1460.sh").read().split("\n")
out = []
i = src.index("set -o pipefail")
head = """#!/bin/bash
# runL1460.sh L <budget s, at most 570>|check <plan> [<optional plan>|-]
# One blx04 broker job of task #1460 (update of 15:22 PST 12-07): task 1442's arms L and L3 as four chained first+last
# clips each (drive_t1460L.py), one model load, 1344x768, lossless yuv420p frames. Label L is task 1442's load of the
# full-steps ErosMax file (layout v1n) with the LightX2V adapter folded in at strength 1.0 and the speed defaults on,
# exactly as tt-project/t1442/run1442.sh sets it: MINIMAX_H3_QKV_MM_FIDELITY=hifi2, MINIMAX_H3_AGMM_MODE=balanced,
# MINIMAX_H3_FF_UP_MM_FIDELITY=lofi, MINIMAX_H3_SDPA_MM_FIDELITY=lofi, H3_VAE_TILE_OVERLAP=32, H3_SOL_ATTN=0,
# MINIMAX_H3_DYNAMIC_LENGTH=0. Arm L = 4 forwards (tokens f4-eu), arm L3 = 3 forwards (f3-eu), both in this process.
# Read only here: task 1442's build worktree, model folder and weights cache (a weights cache miss raises: nothing is
# converted or written there). The kernel cache is this task's own copy (data/t1460/jitL) of task 1442's.
# Per request the driver sets the sampler, MINIMAX_H3_LOWRES_STEPS=0, MINIMAX_H3_PROMPT_KEYFRAMES and MINIMAX_H3_PROMPT_REUSE=0.
# exit: 0 the plan is kept, 7 stopped by the clock or a signal (resumable), 6 the test failed, 2/3 bad input.""".split("\n")
out += head
j = i
def sub1(line, a, b):
    assert a in line, (a, line)
    return line.replace(a, b)
skip_to = None
n = 0
k = i
while k < len(src):
    l = src[k]
    if l.startswith("LABEL=${1:?label}"):
        out.append(l)
        out.append('[ "$LABEL" = L ] || { echo "T1460_INPUT unknown label $LABEL"; exit 2; }')
    elif l.startswith("P=/home/smarton/fasth3/tt-metal/tt-project; R="):
        out.append(l + "; R2=/home/smarton/fasth3/data/t1442")
    elif l.startswith("B=$P/worktrees/t1140-land"):
        out.append("B=$P/worktrees/t1442-build; BUILD=$(cat $P/t1442/COMMIT.build 2>/dev/null); JIT=$RO/jitL")
    elif "build1140.done" in l:
        out.append('[ "$(cat $P/t1442/build1442.done 2>/dev/null)" = 0 ] && [ -n "$BUILD" ] || { echo "T1460_INPUT task 1442\'s build is not finished clean"; exit 3; }')
    elif l.startswith("export TT_METAL_HOME=$B"):
        out.append(l)
        out.append("# As run1442.sh: the kernel cache was filled under the root of task 1140's worktree name, now a link to this build.")
        out.append("OLD=$P/worktrees/t1140-land")
        out.append('if [ -L $OLD ] && [ "$(readlink -f $OLD)" = "$B" ]; then export TT_METAL_RUNTIME_ROOT=$OLD; else echo "T1460 note: no link $OLD -> $B: kernels compile cold under the new root"; fi')
    elif l.startswith("export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3"):
        # replace through the second esac
        e = k
        seen = 0
        while seen < 2:
            e += 1
            if src[e].strip() == "esac":
                seen += 1
        out += """export MINIMAX_H3_MODEL_PATH=$R2/h3-layout/v1n MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \\
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R2/dit_cache-v1n
export T1460_ADAPTER=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
export H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
export T1460_LOAD_KEYS="H3_SOL_ATTN MINIMAX_H3_DYNAMIC_LENGTH MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY H3_VAE_TILE_OVERLAP\"""".split("\n")
        k = e
    elif l.startswith("LEAF=$E/comfy_pruned_"):
        out.append("LEAF=$E/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json")
    elif l.startswith("for f in $H3_TRANSFORMER_FILE $LEAF"):
        out.append(sub1(l, "$H3_TRANSFORMER_FILE $LEAF", "$T1460_ADAPTER $MINIMAX_H3_MODEL_PATH/SOURCE.json $LEAF"))
    elif l.strip() == "$ENC $MINIMAX_H3_LOWRES_UPSCALER \\":
        out.append("  $ENC $O/fa-first.png $O/fa-last.png $O/fa-pictures.json \\")
    elif l.startswith('[ "$BUDGET" != check ] ||'):
        out.append(sub1(l, "file $H3_TRANSFORMER_FILE", "adapter $T1460_ADAPTER, model $MINIMAX_H3_MODEL_PATH, kernels $TT_METAL_CACHE root ${TT_METAL_RUNTIME_ROOT:-$TT_METAL_HOME}"))
    elif l == "DRIVER=$D/drive_t1460.py":
        out.append("DRIVER=$D/drive_t1460L.py")
    elif "drive_t1460_${LABEL}_" in l:
        out.append(sub1(l, "drive_t1460_${LABEL}_", "drive_t1460L_${LABEL}_"))
    elif l.startswith("printf '%s=%s\\n' LABEL"):
        out.append(sub1(l, 'file "$H3_TRANSFORMER_FILE"', 'adapter "$T1460_ADAPTER" model "$MINIMAX_H3_MODEL_PATH"'))
    else:
        out.append(l)
    k += 1
open("runL1460.sh.tmp", "w").write("\n".join(out))
