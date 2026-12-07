#!/bin/bash

set -eo pipefail

if [[ -z "$TT_METAL_HOME" ]]; then
  echo "Must provide TT_METAL_HOME in environment" 1>&2
  exit 1
fi

if [[ -z "$ARCH_NAME" ]]; then
  echo "Must provide ARCH_NAME in environment" 1>&2
  exit 1
fi
# Execute TT Eager unit and sweep tests here
env pytest $TT_METAL_HOME/tests/tt_eager/python_api_testing/unit_testing/ -xvvv
env pytest $TT_METAL_HOME/tests/tt_eager/python_api_testing/sweep_tests/pytests/ -xvvv

# Execute python model tests here
./tests/scripts/run_python_model_tests.sh

env pytest \
  $TT_METAL_HOME/tests/ttnn/unit_tests \
  $TT_METAL_HOME/tests/ttnn/integration_tests/bert/test_tracer_bert.py \
  $TT_METAL_HOME/tests/ttnn/integration_tests/deepseek_moe \
  $TT_METAL_HOME/tests/ttnn/integration_tests/deepseek_v3_b1/deepseek_pipeline_tests \
  $TT_METAL_HOME/tests/ttnn/integration_tests/deepseek_v3_d_p/test_sparse_kv_dispatch.py \
  $TT_METAL_HOME/tests/ttnn/integration_tests/kda/test_kda_test_utils.py \
  $TT_METAL_HOME/tests/ttnn/integration_tests/prefetcher/test_prefetcher_BH.py \
  $TT_METAL_HOME/tests/ttnn/integration_tests/prefill \
  $TT_METAL_HOME/tests/ttnn/integration_tests/resnet50/test_graph_report_resnet50.py \
  $TT_METAL_HOME/tests/ttnn/integration_tests/sampling/test_tiebreak_input_adjust.py \
  $TT_METAL_HOME/tests/ttnn/integration_tests/wan2_2 \
  -xvvv
