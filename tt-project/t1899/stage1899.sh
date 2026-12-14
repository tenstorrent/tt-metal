#!/bin/bash
# stage1899.sh: task 1899: put on yyz2-d30u08, under /mnt/raid/smarton/fasth3-d30u08, what arms S and M need.
#   stage1899.sh tip   the Python tree of the ltx-rt tip (hard links against the lane's tree-0ef5cfaa8ead)
#   stage1899.sh main  tt-metal main ef845e9eb28a (build + tree, from worktrees/t1205-main), main's two VAE leaves
#                      (their names differ from ltx-rt's), links to the lane's leaves main reads under the same name
#   stage1899.sh kit   tt-project/t1899's drivers, plans and box scripts, with the broker kit
# Copies run at nice 19 on both ends. Nothing outside /mnt/raid/smarton is written on the box.
T=/mnt/raid/smarton/fasth3-d30u08; B=yyz2-d30u08; SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
G=/home/smarton/fasth3/tt-metal; M=$G/tt-project/worktrees/t1205-main; L=/home/smarton/fasth3/data/t1899
C60=/home/smarton/fasth3/data/t1108/dit_cache/minimax-h3; K=$G/tt-project/t1899; X=$G/tt-project/harness/templates/broker-box
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
set -e
t0=$(date +%s)
case ${1:?part} in
  tip)
    C=c1386094baad; rm -rf $L/tree-$C.new; mkdir -p $L/tree-$C.new
    git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $L/tree-$C.new
    echo $C > $L/tree-$C.new/COMMIT; rm -rf $L/tree-$C; mv $L/tree-$C.new $L/tree-$C
    "${RS[@]}" -c --link-dest=$T/tree-0ef5cfaa8ead $L/tree-$C/ $B:$T/tree-$C/
    $SSH $B "cat $T/tree-$C/COMMIT; touch $T/t1899.tip.staged" ;;
  main)
    [ "$(git -C $M rev-parse --short=12 HEAD)" = ef845e9eb28a ]
    [ -z "$(git -C $M status --porcelain --untracked-files=no -- models ttnn tt_metal)" ]
    $SSH $B "mkdir -p $T/main-ef845e9eb28a $T/cache/dit-main/minimax-h3 $T/cache/jit-main"
    "${RS[@]}" --exclude=/.git --exclude=/.cpmcache --exclude=/tech_reports --exclude=/docs --exclude=/tt-train \
      --exclude=/tt-project --exclude=/build_Release/_deps --exclude=/build_Release/CMakeFiles --exclude='__pycache__' \
      --exclude='.pytest_cache' --exclude='drive_main1205*' $M/ $B:$T/main-ef845e9eb28a/
    echo "main tree copied in $(($(date +%s) - t0)) s"
    for leaf in vae_decoder_t7_h16_w16_pxdenorm vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44; do
      $SSH $B "mkdir -p $T/cache/dit-main/minimax-h3/$leaf"
      "${RS[@]}" -L $C60/$leaf/TP1_0_mesh4x8_fp32 $B:$T/cache/dit-main/minimax-h3/$leaf/
    done
    $SSH $B "set -e; D=$T/cache/dit; N=$T/cache/dit-main
      for p in text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 \
               transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0/TP4_0_SP8_1_mesh4x8_bf16; do
        [ -d \$D/minimax-h3/\$p ]; mkdir -p \$N/minimax-h3/\$(dirname \$p); ln -sfn \$D/minimax-h3/\$p \$N/minimax-h3/\$p
      done
      echo ef845e9eb28a > $T/main-ef845e9eb28a/COMMIT; ls \$N/minimax-h3/*; touch $T/t1899.main.staged" ;;
  kit)
    $SSH $B "mkdir -p $T/t1899/home $T/t1899/out $T/t1899/jobs"
    "${RS[@]}" -c $K/drive1899s.py $K/drive1899m.py $K/plan-*.json $K/box/r1899.sh $K/rows1899.py \
      $X/job.sh $X/quiet.sh $X/stage_marks.py $B:$T/t1899/
    (cd $K && sha256sum drive1899s.py drive1899m.py plan-*.json rows1899.py; cd box && sha256sum r1899.sh) | $SSH $B "cd $T/t1899 && sha256sum -c --quiet - && chmod +x r1899.sh job.sh quiet.sh && echo kit ok" ;;
  *) echo "unknown part $1"; exit 2 ;;
esac
echo "stage1899 $1 done in $(($(date +%s) - t0)) s"
