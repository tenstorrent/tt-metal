#!/bin/bash

set -eo pipefail

if [[ -z "$ARCH_NAME" ]]; then
  echo "Must provide ARCH_NAME in environment" 1>&2
  exit 1
fi

if [[ -z "$TT_METAL_SLOW_DISPATCH_MODE" ]]; then
    # Enable this on BH after #14613
    if [[ "$ARCH_NAME" == "wormhole_b0" ]]; then
        TT_METAL_GTEST_ETH_DISPATCH=1 ./build/test/tt_metal/unit_tests_dispatch
    fi
fi

./build/test/tt_metal/unit_tests_legacy --gtest_shuffle --gtest_filter=-*NIGHTLY_*
