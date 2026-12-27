# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Fused decode kernels over ``ttnn.generic_op``.

``program`` builds and runs one program from Python; ``registry`` names each fused kernel with the composed ttnn chain
it replaces. Each registered kernel is a sub-package ``<name>/`` with its ``kernels/*.cpp`` and registers itself on
import; ``gr_fold``, ``gdn_pre_rows``, ``gdn_post_rows`` and ``untilize_rows`` are programs the kernels use and register
nothing. Add new ones to the import list below.
"""

from . import program
from .registry import (
    ALL,
    BITWISE,
    COMPONENT,
    DEFAULT_ON,
    ENV,
    OFF_ENV,
    TOLERANCE_CLASSES,
    ULP,
    AdmittedStep,
    FusedKernel,
    GateSpec,
    default_names,
    enabled,
    enabled_names,
    kernel,
    kernels,
    register,
    resolve,
    resolve_admitted,
)
from . import (
    gdn_post_rows,
    gdn_pre_rows,
    gdn_rows_wrap,
    gdn_step,
    gr_read,
    gr_write,
    greedy_tail,
    moe_post,
    mtp_accept,
    ple,
    position_derive,
    qsa_block,
    router_tail,
    sampler_tail,
    shared_expert,
    split_routed,
)
from . import transient_l1
from . import gr_fold  # the TP line transport library (it reads gr_read's constants)
from . import halfprog  # the half-program framework (in-kernel exchanges, point-to-point sync, stamps)
from . import gdn_in  # on halfprog
from . import gdn_out  # on halfprog, gdn_in's worker kernels
from . import lm_head  # on halfprog
from . import lm_tail  # on halfprog
from . import lm_sample  # after lm_head and lm_tail
from . import gr_recip_last  # after gr_fold: it runs gr_read's read over gr_fold's line transports
from . import gr_head  # after gr_recip_last: rows > 1 fall back to its read
from . import final_mixer_gr  # after gr_recip_last: the final mixer runs on its read
from . import row_gather  # after gr_fold: it uses its line transport
from . import row_reduce  # after gr_fold: it uses its line transport
from . import moe_dense  # after router_tail, shared_expert and gr_read: it hosts their kernels and untilize_rows'
from . import qsa_rows  # after qsa_block: it composes its score merge over the verify tile's rows
from . import qsa_lanes  # after qsa_block: the lanes pass runs its main tail with the lanes' KV stage
from . import qsa_attend  # after qsa_block: its composed chain ends in qsa_block's post-attention
from . import gdn_rows_scan  # after gdn_rows_wrap and gdn_step: the verify rows' fold composes both
from . import lanes_head  # after lm_head and gr_span: the lanes' head beside the final mixer
from . import lane_ccl  # after gr_fold: the lanes pass's collectives on its line
from . import vocab_argmax
from . import row_linear
from . import lane_history
from . import lane_move  # the state of a request between the prefill chain and a lane (registers nothing)
from . import lane_ids
from . import gdn_lanes  # after gdn_step: the lanes' rows solved together
from . import gdn_core  # after gdn_in, gdn_out and gdn_step: the S2 half program composes their phases
from . import gdn_state_layout  # the GDN state between the tile layout and gdn_step's slice order (registers nothing)
from . import expert_rows  # after halfprog and split_routed: the MoE half of up to 16 rows
from . import row_ccl  # after gr_fold: its collectives run on gr_fold's link-0 transport core
from . import gdn_rows_solve  # after gdn_rows_scan and gdn_in: the four-row form of the fold
from . import qsa_rows_attend  # after gdn_rows_solve: its out-projection workers
from . import mtp_mix  # after row_ccl, whose slots it uses
from . import draft_glue
from . import host_rows  # after gr_fold, whose line of devices it goes along
from . import greedy_rows  # after row_ccl, whose slots it uses
from . import gr_span  # after row_ccl and gdn_in: the verify's layer-half boundaries on row_ccl's core
from . import sampled_rows  # after greedy_rows and lanes_head: a sampled pass's rows end in it
from . import ple_rows  # after gr_span: the verify's PLE injection on its workers
from . import lanes_ahead  # after expert_rows and gdn_rows_solve: their inputs, read in gr_span's program

__all__ = [
    "ALL",
    "BITWISE",
    "COMPONENT",
    "DEFAULT_ON",
    "ENV",
    "OFF_ENV",
    "TOLERANCE_CLASSES",
    "ULP",
    "FusedKernel",
    "GateSpec",
    "default_names",
    "enabled",
    "enabled_names",
    "gdn_post_rows",
    "gdn_pre_rows",
    "gdn_rows_scan",
    "gdn_rows_solve",
    "qsa_rows_attend",
    "gdn_rows_wrap",
    "gdn_step",
    "gr_read",
    "gr_head",
    "gr_recip_last",
    "gr_span",
    "draft_glue",
    "greedy_rows",
    "host_rows",
    "mtp_mix",
    "gr_write",
    "greedy_tail",
    "kernel",
    "kernels",
    "moe_dense",
    "moe_post",
    "ple",
    "ple_rows",
    "position_derive",
    "program",
    "qsa_block",
    "qsa_rows",
    "register",
    "resolve",
    "router_tail",
    "row_ccl",
    "sampled_rows",
    "sampler_tail",
    "shared_expert",
    "AdmittedStep",
    "resolve_admitted",
]
