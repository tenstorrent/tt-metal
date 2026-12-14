# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill reference package.

golden.py          the REFERENCE SEAM: every golden a test compares against comes from here.
weights_source.py  the WEIGHTS SEAM: synthetic (seed 51) vs real checkpoint, chosen by env.
thresholds.py      per-check, per-weights-mode gates.
m4ref/             today's torch-from-config reference + synthetic weights (vendored shared contract).
"""
