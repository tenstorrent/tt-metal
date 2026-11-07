#!/usr/bin/env bash
set -euo pipefail

BASE=models/demos/qwen38_flash_next/tests

echo "=== TEN-64: Planning and chunk boundaries ==="
pytest -x -v \
  "$BASE/test_execution_plan.py" \
  "$BASE/test_chunk_padding.py" \
  "$BASE/test_chunk_dispatch.py" \
  --tb=short

echo "=== TEN-64: Trace lifecycle ==="
pytest -x -v \
  "$BASE/test_trace_controller.py" \
  "$BASE/test_trace_inputs.py" \
  "$BASE/test_trace_registry.py" \
  --tb=short

echo "=== TEN-64: Sparse MoE and persistent prefill ==="
pytest -x -v \
  "$BASE/test_sparse_trace.py" \
  "$BASE/test_persistent_prefill.py" \
  "$BASE/test_prefill_runtime.py" \
  "$BASE/test_model_controller.py" \
  "$BASE/test_sequence_dispatch.py" \
  --tb=short

echo "TEN-64 validation completed."
