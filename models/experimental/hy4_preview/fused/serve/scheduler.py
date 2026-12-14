# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Moved to the plugin: ``vllm_tt_plugin.hy4.scheduler`` (the serving loop: admission, prefix reuse, the prefill
queue, the rows, the pass queued ahead). This name IS that module (``_plugin.py``: where the plugin is found, and why
the serving loop is not tt-metal's)."""

from models.experimental.hy4_preview.fused.serve import _plugin

_plugin.moved(__name__, "scheduler")
