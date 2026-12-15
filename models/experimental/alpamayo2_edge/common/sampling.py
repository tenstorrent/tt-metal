# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CoT sampling settings of Alpamayo 2 Edge, from NVlabs `Alpamayo2Edge.sample_trajectories_from_data`.

The device draws the CoT with them (`tt/text/sampling.py`); the capture passes them to the official model.
"""

# Upstream `sample_trajectories_from_data` defaults; MAX_NEW_TOKENS is max(256, tokens_per_future_traj) with the
# checkpoint's 128 future tokens.
TEMPERATURE = 0.6
TOP_P = 0.98
MAX_NEW_TOKENS = 256
