# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""TTNN action expert.

Modules do not consume their input, except the decoder layer, which adds its attention and MLP into
its input in place and returns it. ``TtActionExpert.velocity`` owns the action tokens that run through
the layers and frees them; it does not consume the actions.
"""
