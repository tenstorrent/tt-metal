#!/bin/bash

run_tg_tests() {

  if [[ "$1" == "unit" ]]; then
    # Kept because CI (tests/pipeline_reorg/galaxy_integration_tests.yaml) calls "--model unit".
    # The TG distributed/multi-device tests it ran were TT-NN tests, removed with ttnn.
    echo "LOG_METAL: run_tg_frequent_tests unit skipped - TT-NN TG distributed tests were removed"
  else
    echo "LOG_METAL: Unknown model type: $1"
    return 1
  fi

  if [[ $fail -ne 0 ]]; then
    echo "LOG_METAL: run_tg_frequent_tests failed"
    exit 1
  fi

}

main() {
  if [[ -z "$TT_METAL_HOME" ]]; then
    echo "Must provide TT_METAL_HOME in environment" 1>&2
    exit 1
  fi

  # Parse the arguments
  while [[ $# -gt 0 ]]; do
    case $1 in
      --model)
        model=$2
        shift
        ;;
      *)
        echo "Unknown option: $1"
        exit 1
        ;;
    esac
    shift
  done

  # Run all tests
  cd $TT_METAL_HOME
  export PYTHONPATH=$TT_METAL_HOME

  run_tg_tests "$model"
}

main "$@"
