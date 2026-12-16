#!/bin/bash
set -eo pipefail

# Both entry points below are still called by name from CI
# (tests/pipeline_reorg/t3k_integration_tests.yaml); the TT-NN tests they ran were removed.

run_t3000_tteager_tests() {
  echo "LOG_METAL: run_t3000_tteager_tests skipped - TT-NN distributed layernorm test was removed"
}

run_t3000_trace_stress_tests() {
  echo "LOG_METAL: run_t3000_trace_stress_tests skipped - TT-NN multi-device trace test was removed"
}

run_t3000_tests() {
  run_t3000_tteager_tests
  run_t3000_trace_stress_tests
}

fail=0
main() {
  # For CI pipeline - source func commands but don't execute tests if not invoked directly
  if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
    echo "Script is being sourced, not executing main function"
    return 0
  fi

  if [[ -z "$TT_METAL_HOME" ]]; then
    echo "Must provide TT_METAL_HOME in environment" 1>&2
    exit 1
  fi

  if [[ -z "$ARCH_NAME" ]]; then
    echo "Must provide ARCH_NAME in environment" 1>&2
    exit 1
  fi

  # Run all tests
  cd $TT_METAL_HOME
  export PYTHONPATH=$TT_METAL_HOME

  run_t3000_tests

  if [[ $fail -ne 0 ]]; then
    exit 1
  fi
}

main "$@"
