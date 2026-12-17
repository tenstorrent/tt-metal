# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""CoT sampling settings of Alpamayo 2 Edge, the official model's `sample_trajectories_from_data` defaults.

The device draws the CoT with them (`tt/text/sampling.py`); the capture passes them to the official model.
"""

# Upstream `sample_trajectories_from_data` defaults; MAX_NEW_TOKENS is max(256, tokens_per_future_traj) with the
# checkpoint's 128 future tokens.
TEMPERATURE = 0.6
TOP_P = 0.98
MAX_NEW_TOKENS = 256
