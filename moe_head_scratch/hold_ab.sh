#!/bin/bash
cd "$(dirname "$0")/.."; F=ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/dataflow/shared_expert_column_dataflow.cpp
mkdir -p moe_head_scratch/h1 moe_head_scratch/h0
sed -i 's/^#define LOCAL_HOLD [01]/#define LOCAL_HOLD 1/' $F; moe_head_scratch/prof.sh moe_head_scratch/h1 "kimi_k3-xy4-sp1-5120-packed" | grep rc=
sed -i 's/^#define LOCAL_HOLD [01]/#define LOCAL_HOLD 0/' $F; moe_head_scratch/prof.sh moe_head_scratch/h0 "kimi_k3-xy4-sp1-5120-packed" "kimi_k3-xy4-sp1-10240-packed" | grep rc=
sed -i 's/^#define LOCAL_HOLD [01]/#define LOCAL_HOLD 1/' $F
echo DONE
