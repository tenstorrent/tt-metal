#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Shared by the Blackhole post-commit and multi-card sanity jobs.
pytest \
  models/demos/deepseek_v3_b1/tests/unit_tests/test_ccl_broadcast.py::test_ccl_broadcast \
  models/demos/deepseek_v3_b1/tests/unit_tests/test_ccl_all_reduce.py::test_ccl_all_reduce \
  models/demos/deepseek_v3_b1/tests/unit_tests/test_reduce_to_one_b1.py::test_reduce_to_one_2d
