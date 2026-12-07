# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

# models/tt_dit/tests/conftest.py gives torch every CPU. On Galaxy hosts where a few cores are busy with other
# processes, the many-threaded CPU references (MoE layer, MoE op tests) then spin for many minutes: cap torch at 32
# threads for the MAGI-2 tests.
import os

import torch

torch.set_num_threads(min(32, os.cpu_count() or 1))
