# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Moved to the plugin: ``vllm_tt_plugin.hy4.server`` (the standalone OpenAI-compatible server of the serving loop).
This name IS that module (``_plugin.py``: where the plugin is found, and why the serving loop is not tt-metal's)."""

from models.experimental.hy4_preview.fused.serve import _plugin

_plugin.moved(__name__, "server")
