#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# Compiles the LLK tests written in Rust without running them: the quick check after an edit.
#
#   build.sh            every test crate, for every TRISC and every SFPU operation
#   build.sh --check    the Rust's formatting
#
# pytest needs neither: the test harness compiles the crates a run uses by itself and links them into the tests'
# ELFs (tests/python_tests/helpers/rust_kernels.py, which is also what this script runs). The toolchain is the one
# tests/rust-version pins; tests/install_rust.sh installs it. The libraries go to _out/build/ here.

set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec python3 "$here/../../tests/python_tests/helpers/rust_kernels.py" "$@"
