# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Heavyweight golden generators: block-by-block models of the hardware pipeline.

A golden here does not compute its operation. It declares the sequence of
transfers the hardware performs (L1 to src register, src to Dest, Dest to L1)
and the result is whatever falls out of the end, with precision lost at each
boundary because that is where silicon loses it.

Two subpackages, each with a README:

* :mod:`.operations`: the pipelines, and the engine that runs them.
* :mod:`.data_transfer_blocks`: what each transfer does to a buffer.

:mod:`.mismatch` sits alongside them and is only used on failures. It adds
what a plain value dump is missing: *how far off* each value is, in lattice
steps rather than absolute error, and the golden's pre-pack Dest next to the
packed result. Use it with ``passed_test``, which prints the failing tiles.

Writing a test only involves the first one. Name the operation and the
architecture, then hand it tensors::

    from helpers.golden_generator.heavyweight.operations import (
        QUASAR,
        Op,
        get_golden,
    )

    result = get_golden(Op.DataCopy, QUASAR).run(stimuli, in_format, out_format)
"""
