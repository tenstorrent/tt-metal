# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Numerical policy of the text path: fast (default) or precise.

The precise policy backs the short-span twin (tt/precise.py): fp32 residual, bf16 weights and activations, HiFi4
everywhere, exact-softmax matmul attention and the unfused, unfolded GDN / norm path. Modules read PRECISE at import,
and the twin is a second import of the package with PRECISE set, so the fast model's modules are never touched.
"""

PRECISE = False


def pick(fast, precise):
    """The value of a policy-dependent constant."""
    return precise if PRECISE else fast
