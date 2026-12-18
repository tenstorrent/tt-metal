# SPDX-License-Identifier: Apache-2.0
"""Schedule the original arithmetic and inherited VC before a split expert experiment."""

from itertools import product


def controls(args):
    requested = list(product(args.expert_vc, args.phases, args.slot_reuse, args.reader_store))
    if args.dual and len(args.expert_vc) == 1 and len(args.phases) <= 2:
        baseline = ("inherit", 4, 0, 0)
        if requested[0] != baseline and baseline not in requested:
            # A joint control is essential here. Reuse of both planes is
            # specialized to two phases and may not run with four phases.
            requested.insert(0, baseline)
            # Repeating the inherited VC across arithmetic controls is still
            # a single VC, including on rows below the VC sweep threshold.
            args.expert_vc = list(dict.fromkeys(x[0] for x in requested))
            args.phases = [x[1] for x in requested]
    return requested
