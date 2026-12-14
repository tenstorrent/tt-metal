#!/bin/bash
# Task 1840, on yyz2-c21u08: the lane folder t1840 (task 1811's kit under a new folder name). The Python tree is hard
# links against task 1801's tree-79d8c58b378a (only read), with task 1811's patched attention file swapped in by a
# rename; the private kernel root is mkroot840.py's symlink farm over build a29b7b89691c. Run at nice 19, no device.
set -e
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1840
[ -e $T/READY ] && [ ! -e $T/HOLD ]
cd $Q
mkdir -p out jobs stop cache tasks reads
chmod +x job1840.sh
[ -d tree-79d8c58b378a ] || cp -al $T/t1801/tree-79d8c58b378a tree-79d8c58b378a
A=models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py
cp stage/attention_minimax_h3.py tree-79d8c58b378a/$A.new1840 && mv -f tree-79d8c58b378a/$A.new1840 tree-79d8c58b378a/$A
echo "pack lines in my tree: $(grep -c T1811_PACK_TILES tree-79d8c58b378a/$A); in task 1801's tree: $(grep -c T1811_PACK_TILES $T/t1801/tree-79d8c58b378a/$A || true)"
if [ ! -e root/ROOT.ok ]; then
  rm -rf root
  nice -n 19 $T/venv/bin/python mkroot840.py $T/build-a29b7b89691c $Q/root \
    ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels=$Q/src/sdpa_kernels \
    ttnn/cpp/ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/kernels=$Q/src/ag_kernels \
    tt_metal/hw/firmware/src/tt-1xx=$Q/src/fw_tt-1xx
  touch root/ROOT.ok
fi
echo "skip-max lines in the root's kernel: $(grep -c SDPA_DEBUG_SKIP_MAX root/ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/compute_streaming.hpp)"
echo "COMMIT $(cat tree-79d8c58b378a/COMMIT)"; ls $Q | tr '\n' ' '; echo; df -h /mnt/raid | tail -1; cat /proc/loadavg
echo SETUP1840 OK
