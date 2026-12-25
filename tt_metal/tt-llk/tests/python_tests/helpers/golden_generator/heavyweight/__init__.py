# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Heavyweight golden generators: block-by-block models of the hardware pipeline.

A golden here does not compute its operation. It declares the transfers the
hardware performs (L1 to src register, src to Dest, Dest to L1) and the result
is whatever falls out of the end, losing precision at each boundary because
that is where silicon loses it.

Two subpackages, each with a README:

* :mod:`.operations`: the pipelines, and the engine that runs them.
* :mod:`.data_transfer_blocks`: what each transfer does to a buffer.

:mod:`.mismatch` sits alongside them and is used on failures, reporting how
far off each value is in lattice steps.

Writing a test only involves the first one::

    from helpers.golden_generator.heavyweight.operations import (
        QUASAR,
        DataCopySpec,
        get_golden,
    )

    result = get_golden(DataCopySpec(), QUASAR).run(stimuli, in_format, out_format)
"""
