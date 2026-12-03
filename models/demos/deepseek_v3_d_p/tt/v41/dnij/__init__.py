# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""dnij port (DS41F-0183): dnijemcevic's DeepSeek-V4.1-Flash prefill (models/demos/deepseek_v41_flash_d_p) writing OUR decode
ring's KV contract (tt/v41/kv_export.py). ``runtime.py``: the shim runtime; ``adapter.py``: the ``deepseek_v41_flash_dnij``
prefill adapter; ``rm_writer.py``: the export's ROW_MAJOR writer (TtCSA._write_rm without TtCSA). Plan: tt-metal-ssport
models/demos/deepseek_v3_d_p/tt/v41/dnij/STUDY.md section 5(a)-(d)."""
