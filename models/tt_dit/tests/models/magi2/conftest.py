# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

# models/tt_dit/tests/conftest.py gives torch every CPU. On Galaxy hosts where a few cores are busy with other
# processes, the 64-thread CPU references (MoE layer, MoE op tests) then spun for 10+ minutes instead of ~1 (stage 4
# session 23). Cap torch's threads for the MAGI-2 tests: MAGI2_TORCH_THREADS (default 32).
import os

import torch
from loguru import logger

_threads = int(os.environ.get("MAGI2_TORCH_THREADS", str(min(32, os.cpu_count() or 1))))
torch.set_num_threads(_threads)
logger.info(f"MAGI-2 tests: torch num_threads {_threads}")
