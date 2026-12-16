# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# The TT-Eager C++ tests (tests/tt_eager) were removed together with TT-NN.
# This entry point is kept because CI (tests/pipeline_reorg/runtime_unit_tests.yaml)
# still invokes it by name; it now only reports that there is nothing to run.

if __name__ == "__main__":
    print("run_tt_eager.py: skipped - TT-Eager C++ tests (tests/tt_eager) were removed")
