#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
python3 /tests/score.py /logs/verifier/reward.json
