# SPDX-License-Identifier: Apache-2.0
"""Same-weight decode trials. Keys identify the layer symbol and its local scheduling attribute."""

import sys
from contextlib import chdir, contextmanager, redirect_stdout
from copy import copy
from pathlib import Path

import torch

from .batch.mixed import TRIALS

GDP_SPARE = ("gdp_spare", "gdp_spare_unmarked")

MODES = (
    *GDP_SPARE,
    "expert_tail",
    "expert_tail_unmarked",
    "b1_input",
    "b1_input_unmarked",
    "b1_input_tail",
    "b1_input_tail_unmarked",
    "parallel_gains",
    "parallel_gains_unmarked",
    "early_qk",
    "early_qk_unmarked",
    "gdp_relay",
    "gdp_relay_unmarked",
    "em_notify",
    "em_release",
    "dsa_output",
    "dsa_output_direct",
    "dsa_output_unmarked",
    "keys",
    "tp_history",
    "tp_packets",
    "tp_balance",
    "tp_channels",
    "tp_unmarked",
    "scan",
    "index_lead",
    "index_lead_unmarked",
    "index_lead_waves",
    "index_lead_waves_unmarked",
    "dsa_return",
    "batch_index",
    "batch_index_unmarked",
    "dsa_tall",
    "dsa_unmarked",
    "batch",
    "single",
    "ahead",
    "prior",
    "next_input",
    "stagger",
    "tail_delays",
    "tail_early",
    "sparse_ahead",
    "sparse_waves",
    "sparse_waves_unmarked",
    "projection_ahead",
    "paired_leads",
    "direct_notify",
    "gdp_release",
    "direct_ahead",
    "paired_direct",
    "paired_late_unmarked",
    "sparse_unmarked",
    "late",
    "networks",
    "route_input",
    "batch_idle",
    "batch_idle_unmarked",
    "batch_startup",
    "batch_startup_unmarked",
    "batch_front_unmarked",
    "batch_transfer",
    "batch_transfer_unmarked",
    "batch_rank",
    "batch_rank_unmarked",
    "batch_lead",
    "batch_lead_unmarked",
    "batch_lanes",
    "batch_lanes_unmarked",
    "gdp_sender",
    "gdp_sender_unmarked",
    "batch_startup_staged",
    "shared_depth",
    "shared_unmarked",
    "exchange",
    "expansion",
    "mixer",
    "mixed",
    "row_depth",
    "row_tall",
    "batch_next",
    "batch_next_unmarked",
    "joint",
    "batched_ahead",
    "route_stage",
    "batch_residual",
    "instrumentation",
    "sampler",
    "vocabulary",
)


def check_route_shapes(folder, batch, contexts, trials, steps):
    """Fail before device allocation for missing or incompatible recorded trajectories."""
    shape = (trials * steps, 28, batch, 10)
    for context in contexts:
        for phase in ("forward", "feedback"):
            file = folder / f"{phase}_b{batch}_c{context}_routes.pt"
            routes = torch.load(file, map_location="cpu", weights_only=True)
            if not isinstance(routes, torch.Tensor) or tuple(routes.shape) != shape:
                raise ValueError(f"Expected route shape {shape} in {file}, got {getattr(routes, 'shape',type(routes))}")


def plan(mode, batch, contexts):
    if mode in ("b1_input", "b1_input_unmarked", "b1_input_tail", "b1_input_tail_unmarked"):
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Input schedule trials require standard B1")
        if "tail" in mode:
            return [
                (name, {"W.b1_input": mix, "E.parallel_tail": tail})
                for name, mix, tail in (
                    ("control", 0, 0),
                    ("split96", 0, 96),
                    ("scale96", 1, 96),
                    ("fold96", 2, 96),
                    ("gate96", 3, 96),
                    ("fold94", 2, 94),
                    ("gate94", 3, 94),
                    ("repeat", 0, 0),
                )
            ]
        return [
            (name, {"W.b1_input": mix})
            for name, mix in (("control", 0), ("scale", 1), ("fold", 2), ("gate", 3), ("repeat", 0))
        ]
    if mode in ("expert_tail", "expert_tail_unmarked"):
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Expert residual trials require standard B1")
        return [
            ("control", {}),
            *((f"split{t}", {"E.parallel_tail": t}) for t in (100, 98, 96, 94)),
            ("repeat", {}),
        ]
    if mode in ("parallel_gains", "parallel_gains_unmarked"):
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Parallel gains require standard B1")
        return [
            ("control", {}),
            ("one_port", {"M.parallel_gains": 1}),
            *((f"two_ports_{t}", {"M.parallel_gains": 2, "E.ahead": (t * 1000, 80, 2)}) for t in (50, 49, 48)),
            ("repeat", {}),
        ]
    if mode in ("gdp_relay", "gdp_relay_unmarked"):
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("GDP relay trials require standard B1")
        return [
            ("control", {}),
            ("relay", {"E.gdp_relay": 10}),
            ("split", {"EM.early_qk": 1}),
            *(
                (f"relay10_{t}", {"EM.early_qk": 1, "E.gdp_relay": 10, "E.ahead": (t * 1000, 80, 2)})
                for t in (50, 51, 52)
            ),
            ("relay5_51", {"EM.early_qk": 1, "E.gdp_relay": 5, "E.ahead": (51000, 80, 2)}),
            ("second_51", {"EM.early_qk": 2, "E.gdp_relay": 10, "E.ahead": (51000, 80, 2)}),
            ("repeat", {}),
        ]
    if mode in ("early_qk", "early_qk_unmarked"):
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Early QK requires the standard B1 program")
        return [
            ("control", {}),
            *(
                (f"qk{variant}_{t}", {"EM.early_qk": variant, "E.ahead": (t * 1000, 80, 2)})
                for variant in (1, 2)
                for t in (50, 48, 46)
            ),
            ("repeat", {}),
        ]
    if mode in ("em_notify", "em_release"):
        base = "gdp_release" if mode == "em_release" else "direct_notify"
        return [
            (name, {key.replace("M.", "EM."): value for key, value in fields.items()})
            for name, fields in plan(base, batch, contexts)
        ]
    if mode == "vocabulary":
        return [
            (name, {"V.weight_stream": value})
            for name, value in (("control", "control"), ("short", "short"), ("narrow", "narrow"), ("repeat", "control"))
        ]
    if mode == "sampler":
        control = {"S.score_first": False, "S.rotate": False, "S.region": 128}
        both = {"S.score_first": True, "S.rotate": True, "S.region": 128}
        return [
            ("control", control),
            ("region128", both),
            ("region64", {**both, "S.region": 64}),
            ("repeat", control),
        ]
    if mode == "instrumentation":
        return [("unmarked", {}), ("profiled", {})]
    if mode == "dsa_unmarked":
        if batch != 16:
            raise ValueError("Paired DSA projection depth requires B16")
        return [
            ("control", {}),
            ("tall4", {"*.tall_projection": 4}),
            ("tall6", {"*.tall_projection": 6}),
            ("repeat", {}),
        ]
    if mode in ("batch_index", "batch_index_unmarked"):
        if batch != 16 or max(contexts) > 245760:
            raise ValueError("Batch index trials require B16 and a context up to 245760")
        return [
            ("control", {"*.batch_index": 0}),
            *((f"index{mask}", {"*.batch_index": mask}) for mask in (1, 2, 3, 7)),
            ("repeat", {"*.batch_index": 0}),
        ]
    if mode == "dsa_return":
        if batch != 16 or max(contexts) > 245760:
            raise ValueError("Attention return trials require B16 and a context up to 245760")
        return [
            ("control", {}),
            *((f"return{mask}", {"*.batch_return": mask}) for mask in (1, 7, 15)),
            ("repeat", {}),
        ]
    if mode == "dsa_tall":
        if batch != 16:
            raise ValueError("Tall DSA projections require B16")
        return [("control", {}), *((f"tall{depth}", {"*.tall_projection": depth}) for depth in (4, 6, 8))]
    if mode in ("index_lead", "index_lead_unmarked", "index_lead_waves", "index_lead_waves_unmarked"):
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Index overlap needs the standard B1 context")
        # Preserve the caller's sparse-expert setting in the basic trial.
        base = {"*.index_lead": None}
        if "waves" in mode:
            base.update({"E.sparse_ahead": (48000, 80, 2), "E.sparse_waves": (32, True)})
        return [
            ("control", base),
            ("late16", {**base, "*.index_lead": (0, 16384)}),
            *((f"early{n}", {**base, "*.index_lead": (n, 4096)}) for n in (0, 32, 64)),
            ("repeat", base),
        ]
    if mode == "scan":
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Single-user attention trials require the standard context")
        return [("control", {}), *((f"scan{bits}", {"*.scan_trial": bits}) for bits in (1, 3, 7))]
    if mode == "tp_channels":
        if batch != 1 or contexts != [1048576]:
            raise ValueError("Read channel comparisons require only B1 C1048576")
        # Setting the channel applies to the steady scan only. Preserve
        # the eight-page lookahead and restore the incoming VC for KV.
        return [
            ("control", {}),
            ("fixed0", {"*.key_vc": 0}),
            ("fixed2", {"*.key_vc": 2}),
            ("worker", {"*.key_vc": 4}),
            ("group", {"*.key_vc": 5}),
            ("repeat", {}),
        ]
    if mode == "tp_balance":
        if batch != 1 or max(contexts) != 1048576:
            raise ValueError("Weighted history requires a single million-token sequence")
        return [
            ("control", {}),
            ("partial", {"*.tp_balance": 3}),
            ("full", {"*.tp_balance": 4}),
            ("repeat", {}),
        ]
    if mode == "tp_packets":
        if batch != 1 or max(contexts) != 1048576:
            raise ValueError("Shortlist assembly requires a single million-token sequence")
        return [("control", {}), ("assembled", {"*.tp_packets": 1}), ("local", {"*.tp_packets": 2}), ("repeat", {})]
    if mode in ("tp_history", "tp_unmarked"):
        if batch != 1 or max(contexts) != 1048576:
            raise ValueError("TP history requires a single million-token sequence")
        if mode == "tp_unmarked":
            return [
                ("control", {}),
                ("warm12", {"*.tp_history": 12}),
                ("warm8", {"*.tp_history": 8}),
                ("repeat", {}),
            ]
        return [("control", {}), *((f"warm{n}", {"*.tp_history": n}) for n in (4, 8, 12, 16))]
    if mode == "keys":
        if batch != 1 or contexts != [1048576]:
            raise ValueError("Key network comparisons require only B1 C1048576")
        return [
            ("control", {}),
            ("split", {"*.key_network": 4}),
            ("rotate", {"*.key_network": 6}),
            ("project", {"*.key_network": 4, "*.projection_vc": 11}),
            ("pull", {"*.key_network": 4, "*.pull_exchange": True}),
        ]
    if mode == "expansion":
        if batch != 16:
            raise ValueError("Pipelined expansion requires B16")
        return [
            ("control", {"E.route_input": 2, "E.early_tp": 4, "E.split_expansion": 0}),
            *(
                (f"prefix_{mask}_{n}", {"E.route_input": 2, "E.early_tp": mask, "E.split_expansion": n})
                for mask, n in ((5, 16), (5, 10), (5, 12), (5, 14), (1, 10), (7, 10))
            ),
        ]
    if mode == "exchange":
        if batch != 16:
            raise ValueError("Expert output exchange comparison requires B16")
        # Include the edge-to-edge control, a second control for the
        # input schedule and the send groups tested by check_multi.
        return [
            ("control", {"E.route_input": 0, "E.early_tp": 0}),
            *((f"split_{mask}", {"E.route_input": 2, "E.early_tp": mask}) for mask in (0, 1, 2, 4, 6, 7)),
        ]
    if mode in ("batch_idle", "batch_idle_unmarked"):
        if batch != 16:
            raise ValueError("Idle-row comparisons require B16")
        return [
            ("control", {}),
            ("short", {"E.batch_idle": 1}),
            ("bypass", {"E.batch_idle": 2}),
            ("repeat", {}),
        ]
    if mode in ("gdp_sender", "gdp_sender_unmarked"):
        if batch != 16:
            raise ValueError("GDP sender staging needs 16 rows")
        return [
            ("control", {}),
            *(
                (name, {"M.direct_release": mode})
                for mode, name in enumerate(("direct", "staged", "gather", "push", "replicate"), 1)
            ),
            ("repeat", {}),
        ]
    if mode in ("batch_lanes", "batch_lanes_unmarked"):
        if batch != 16 or max(contexts) > 245760:
            raise ValueError("Per-stripe routing requires B16 with a context up to 245760")
        base = {"E.batch_startup": 3, "*.batch_return": 15, "E.route_stage": 1}
        return [
            ("control", {**base, "E.batch_lanes": 0}),
            *((f"lanes{n}", {**base, "E.batch_lanes": n}) for n in range(1, 9)),
            ("repeat", {**base, "E.batch_lanes": 0}),
        ]
    if mode in ("batch_lead", "batch_lead_unmarked"):
        if batch != 16 or max(contexts) > 245760:
            raise ValueError("Early selected reads require B16 with a context up to 245760")
        base = {"E.batch_startup": 3, "*.batch_return": 15, "E.route_stage": 1}
        return [
            (name, {**base, "E.batch_bisect": bool(split), "E.batch_routing": 9 * split, "E.batch_lead": lead})
            for name, split, lead in (
                ("control", 0, 0),
                ("lead", 0, 1),
                ("tagged_lead", 0, 2),
                ("split_fast", 1, 0),
                ("split_lead", 1, 1),
                ("split_tagged", 1, 2),
                ("repeat", 0, 0),
            )
        ]
    if mode in ("batch_rank", "batch_rank_unmarked"):
        if batch != 16 or max(contexts) > 245760:
            raise ValueError("Parallel top-10 requires B16 with a context up to 245760")
        base = {"E.batch_startup": 3, "*.batch_return": 15, "E.route_stage": 1}
        return [
            (name, {**base, "E.batch_bisect": bool(split), "E.batch_routing": routing})
            for name, split, routing in (
                ("control", 0, 0),
                ("split", 1, 0),
                ("fast", 0, 9),
                ("split_fast", 1, 9),
                ("repeat", 0, 0),
            )
        ]
    if mode in ("batch_transfer", "batch_transfer_unmarked"):
        if batch != 16 or max(contexts) > 245760:
            raise ValueError("Expert transfers require B16 with a context up to 245760")
        base = {"E.batch_startup": 3, "*.batch_return": 15, "E.route_stage": 1}
        return [
            (name, {**base, "E.batch_transfer": transfer})
            for name, transfer in (
                ("control", 0),
                ("spread", 1),
                ("halves", 2),
                ("down", 4),
                ("expand", 8),
                ("both", 12),
                ("down_halves", 6),
                ("expand_halves", 10),
                ("both_halves", 14),
                ("repeat", 0),
            )
        ]
    if mode == "batch_front_unmarked":
        if batch != 16 or max(contexts) > 245760:
            raise ValueError("Requires a B16 BF16 cache with up to 245760 positions")
        start = {"E.batch_startup": 3}
        attention = {"*.batch_return": 15}
        both = {**attention, **start}
        return [
            ("control", {}),
            ("both", start),
            ("duplex", attention),
            ("joined", both),
            ("norm_joined", {**both, "E.route_stage": 1}),
            ("tile_joined", {**both, "E.route_stage": 2}),
            ("repeat", {}),
        ]
    if mode in ("batch_startup", "batch_startup_unmarked", "batch_startup_staged"):
        if batch != 16 or max(contexts) > 73728:
            raise ValueError("Overlapping top-k and cache setup requires standard B16")
        if mode == "batch_startup_staged":
            return [
                ("control", {}),
                ("norm", {"E.route_stage": 1}),
                ("norm_both", {"E.route_stage": 1, "E.batch_startup": 3}),
                ("tile", {"E.route_stage": 2}),
                ("tile_both", {"E.route_stage": 2, "E.batch_startup": 3}),
                ("repeat", {}),
            ]
        return [
            ("control", {}),
            ("select", {"E.batch_startup": 1}),
            ("prime", {"E.batch_startup": 2}),
            ("both", {"E.batch_startup": 3}),
            ("repeat", {}),
        ]
    if mode == "shared_unmarked":
        return [*plan("shared_depth", batch, contexts), ("repeat", {})]
    if mode == "shared_depth":
        if batch != 16:
            raise ValueError("Shared expert W2 depth requires B16")
        return [("control", {}), ("depth2", {"E.shared_depth": 2}), ("depth3", {"E.shared_depth": 3})]
    if mode == "route_input":
        if batch != 16:
            raise ValueError("Routing input trials require B16")
        return [
            ("control", {"E.route_input": 0}),
            ("split", {"E.route_input": 2}),
            ("gate", {"E.route_input": 6}),
        ]
    if mode == "networks":
        if batch != 16 or not (4096 <= max(contexts) <= 73728):
            raise ValueError("Network comparisons require B16 with a standard context")
        return [
            ("control", {}),
            *(
                (
                    f"unpack{mask}_network{net}" + ("_deep" if depth == 6 else ""),
                    {
                        "E.batch_unpack": mask,
                        "E.batch_networks": net,
                        "E.cache_level": depth,
                        "*.histogram": 1,
                        "*.batch_digits": 1,
                    },
                )
                for depth in (4, 6)
                for mask in (2, 3)
                for net in (0, 14)
            ),
        ]
    if mode == "batch":
        if batch != 16 or not (4096 <= max(contexts) <= 73728):
            raise ValueError("Batch schedules require B16 with a standard context")
        return [
            ("control", {"E.batch_unpack": 0}),
            ("down", {"E.batch_unpack": 2}),
            ("both", {"E.batch_unpack": 3}),
            ("tags", {"E.batch_unpack": 3, "*.histogram": 4}),
            ("lookup", {"E.batch_unpack": 3, "*.batch_digits": 2}),
            ("combined", {"E.batch_unpack": 3, "*.batch_digits": 2, "*.histogram": 4}),
            ("down_digits", {"E.batch_unpack": 2, "*.batch_digits": 1}),
            ("down_compact", {"E.batch_unpack": 2, "*.batch_digits": 1, "*.histogram": 1}),
            ("digits", {"E.batch_unpack": 3, "*.batch_digits": 1}),
            ("bins", {"E.batch_unpack": 3, "*.histogram": 1}),
            ("compact", {"E.batch_unpack": 3, "*.batch_digits": 1, "*.histogram": 1}),
        ]
    if mode == "batch_residual":
        if batch != 16:
            raise ValueError("Boundary retention requires B16")
        return [("control", {}), *((f"retain{m}", {"B.retain_decode": m}) for m in (1, 2, 3))]
    if mode in ("batch_next", "batch_next_unmarked"):
        if batch != 16 or max(contexts) > 73728:
            raise ValueError("Staging batched GDP weights requires B16 standard context")
        return [
            ("control", {}),
            ("stage4", {"B.batch_next_w1": 4}),
            ("stage6", {"B.batch_next_w1": 6}),
            ("repeat", {}),
        ]
    if mode == "row_tall":
        if batch != 16:
            raise ValueError("Paired row projections require B16")
        names = ("row12", "row12_ring", "row12_tall", "row12_tall_ring")
        return [(name, {"B.mixed_w1": name}) for name in names]
    if mode == "row_depth":
        if batch != 16:
            raise ValueError("Row depth requires B16")
        return [(name, {"B.mixed_w1": name}) for name in ("control", "row10", "row12", "row12_stripe")]
    if mode == "mixed":
        if batch != 16:
            raise ValueError("Mixed GDP projections require B16")
        return [(name, {"B.mixed_w1": name}) for name in TRIALS]
    if mode == "route_stage":
        if batch != 16:
            raise ValueError("GDP router staging requires B16")
        return [("control", {}), ("norm", {"E.route_stage": 1}), ("tile", {"E.route_stage": 2}), ("repeat", {})]
    if mode == "batched_ahead":
        if batch not in (2, 4, 8, 16) or not 4096 <= max(contexts) <= 73728:
            raise ValueError("Batched leads require two or more standard users")
        # Each pair keeps the same placements and cache addressing.
        times = {2: (58, 66, 74), 4: (63, 72, 81), 8: (69, 80, 91), 16: (84, 94, 104)}[batch]
        return [
            ("control", {}),
            *((f"delay{t}_{p}", {"E.batch_ahead": (t * 1000, p)}) for t in times for p in (48, 80)),
        ]
    if mode == "sparse_unmarked":
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Sparse transfer timing needs the standard B1 programs")
        return [
            ("control", {}),
            *((f"early{t}", {"E.sparse_ahead": (t * 1000, 80, 2)}) for t in (48, 44, 40, 36, 32, 28, 24, 20, 16, 52)),
            ("repeat", {}),
        ]
    if mode == "paired_late_unmarked":
        if batch != 1 or not 4096 <= max(contexts) <= 73728:
            raise ValueError("Late expert reads require the standard B1 program")
        base = {"E.sparse_ahead": (48000, 80, 2), "E.sparse_direct": None, "*.projection_ahead": None}
        paired = {**base, "*.projection_ahead": (52000, "tail")}
        late = {**paired, "E.sparse_direct": (0, 5)}
        return [
            ("control", base),
            ("tail", paired),
            ("late", late),
            ("split", {**base, "E.sparse_direct": (48, 5)}),
            ("late_repeat", late),
            ("tail_repeat", paired),
            ("repeat", base),
        ]
    if mode in ("direct_ahead", "paired_direct"):
        if batch != 1 or max(contexts) > 1048576:
            raise ValueError("Direct expert reads require B1")
        base = {"E.sparse_ahead": (48000, 80, 2)}
        if mode == "paired_direct":
            base["*.projection_ahead"] = (52000, "tail")
        return [
            ("control", {}),
            ("relays", base),
            ("during", {**base, "E.sparse_direct": (80, 5)}),
            ("split", {**base, "E.sparse_direct": (48, 5)}),
            ("cap", {**base, "E.sparse_direct": (80, 4)}),
            ("after", {**base, "E.sparse_direct": (0, 5)}),
            ("relays_again", base),
            ("repeat", {}),
        ]
    if mode == "gdp_release":
        if batch != 1 or max(contexts) > 1048576:
            raise ValueError("Grouped GDP projection start requires a single sequence")
        return [
            ("control", {}),
            ("group_down", {"M.single_release": 1}),
            ("group", {"M.single_release": 2}),
            ("write", {"M.single_release": 3}),
            ("relay", {"M.single_release": 4}),
            ("write_down", {"M.single_release": 5}),
            ("repeat", {}),
        ]
    if mode == "direct_notify":
        if batch != 1 or max(contexts) > 1048576:
            raise ValueError("GDP stripe signals require a single sequence")
        return [
            ("control", {}),
            ("heads", {"M.single_notify": 1}),
            ("split", {"M.single_notify": 2}),
            ("repeat", {}),
        ]
    if mode in ("dsa_output", "dsa_output_direct", "dsa_output_unmarked"):
        if batch != 1 or not 4096 <= max(contexts) <= 73728:
            raise ValueError("DSA output staging requires the standard B1 program")
        base = {
            "E.sparse_ahead": (48000, 80, 2),
            "E.sparse_direct": (48, 5) if mode == "dsa_output_direct" else None,
            "*.projection_ahead": None,
            "*.scan_trial": 0,
        }
        # Preserve the expert schedule when measuring the M * E triple.
        # Separate the W2 transfer, W1 tail, and start of the NoC reads.
        both = {**base, "*.projection_ahead": (52000, "both")}
        cases = [
            ("control", base),
            ("tail52", {**base, "*.projection_ahead": (52000, "tail")}),
            ("output52", {**base, "*.projection_ahead": (52000, "output")}),
            ("both52", both),
            ("both48", {**base, "*.projection_ahead": (48000, "both")}),
            ("both56", {**base, "*.projection_ahead": (56000, "both")}),
            ("later52", {**base, "*.projection_ahead": (52000, "later")}),
        ]
        if mode != "dsa_output_direct":
            cases.append(("table52", {**both, "*.scan_trial": 1}))
        return [*cases, ("repeat", base)]
    if mode == "paired_leads":
        if batch != 1 or max(contexts) > 1048576:
            raise ValueError("Paired attention leads require a single sequence")
        expert = {"E.sparse_ahead": (48000, 80, 2)}
        projection = {"*.projection_ahead": (52000, "tail")}
        return [
            ("control", {}),
            ("expert", expert),
            ("projection", projection),
            ("paired", {**projection, **expert}),
            ("late", {**projection, "E.sparse_ahead": (72000, 80, 2)}),
            ("raw", {"*.projection_ahead": (48000, "raw"), **expert}),
            ("repeat", {}),
        ]
    if mode == "projection_ahead":
        if batch != 1 or max(contexts) > 1048576:
            raise ValueError("Staging DSA weights requires one sequence through 1048576 tokens")
        return [
            ("control", {}),
            *(
                (f"{mode}_{t}", {"*.projection_ahead": (t * 1000, mode)})
                for mode, t in (("tail", 48), ("tail", 52), ("tail", 56), ("middle", 52), ("raw", 48))
            ),
            ("repeat", {}),
        ]
    if mode in ("sparse_waves", "sparse_waves_unmarked"):
        if batch != 1 or max(contexts) > 1048576:
            raise ValueError("Expert waves require B1 and the standard or TP sparse index")
        base = {
            "E.sparse_ahead": (48000, 80, 2),
            "E.sparse_direct": None,
            "E.sparse_waves": None,
            "*.projection_ahead": None,
            "*.scan_trial": 0,
        }
        return [
            ("control", base),
            ("original32", {**base, "E.sparse_waves": (32, False)}),
            *((f"column{n}", {**base, "E.sparse_waves": (n, True)}) for n in (24, 32, 40, 48)),
            ("repeat", base),
        ]
    if mode == "sparse_ahead":
        if batch != 1:
            raise ValueError("Sparse expert staging requires B1")
        return [
            ("control", {}),
            *(
                (f"early{t}_{p}", {"E.sparse_ahead": (t * 1000, p, 2)})
                for t, p in ((48, 80), (56, 80), (64, 80), (72, 80), (80, 80), (88, 80), (64, 64), (80, 64))
            ),
            ("repeat", {}),
        ]
    if mode in GDP_SPARE:
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("GDP replica staging needs the standard B1 programs")
        # Keep the measured DSA to expert lead fixed. The last four
        # trials retime the independent GDP to expert transfer.
        current = {"E.sparse_ahead": (48000, 80, 2)}
        return [
            ("control", current),
            *((name, {**current, "E.next_input": (100000, 6, name)}) for name in ("band", "spare", "stagger", "ring")),
            *(
                (f"{name}{t}", {**current, "E.next_input": (100000, 6, name), "E.ahead": (t * 1000, 80, 2)})
                for name, t in (("stagger", 50), ("ring", 52), ("ring", 50), ("ring", 48))
            ),
            ("repeat", current),
        ]
    if mode == "tail_early":
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Early tail timing needs the standard B1 programs")
        return [
            ("control", {}),
            *(
                (f"tail6_{t}_{a}", {"E.next_input": (t * 1000, 6, "tail"), "E.ahead": (a * 1000, 80, 2)})
                for t, a in (
                    (100, 54),
                    (100, 52),
                    (100, 50),
                    (100, 48),
                    (100, 46),
                    (98, 54),
                    (98, 52),
                    (98, 50),
                    (96, 52),
                    (96, 50),
                    (102, 52),
                )
            ),
            ("repeat", {}),
        ]
    if mode == "tail_delays":
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Paired tail timing needs the standard B1 programs")
        # Compare all cases without the timing buffers. Bound drift
        # with identical unstaged trials before and after the sweep.
        return [
            ("control", {}),
            *(
                (f"tail{d}_{t}_{a}", {"E.next_input": (t * 1000, d, "tail"), "E.ahead": (a * 1000, 80, 2)})
                for d, t, a in (
                    (4, 100, 59),
                    (4, 100, 57),
                    (4, 103, 58),
                    (4, 106, 58),
                    (6, 100, 59),
                    (6, 100, 56),
                    (6, 100, 54),
                    (6, 102, 56),
                    (6, 104, 56),
                    (6, 104, 54),
                    (6, 106, 56),
                )
            ),
            ("repeat", {}),
        ]
    if mode == "stagger":
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Staggered GDP input reads require B1 standard")
        return [
            ("control", {}),
            *(
                (f"{kind}{depth}_{delay}", {"E.next_input": (100000, depth, kind), "E.ahead": (delay * 1000, 80, 2)})
                for kind in ("spread", "tail")
                for depth, delay in ((6, 64), (6, 59), (4, 64), (4, 59))
            ),
            ("lead59", {"E.ahead": (59000, 80, 2)}),
        ]
    if mode == "next_input":
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("GDP staging requires B1 standard")
        return [
            ("control", {}),
            *(
                (f"t{t}_d{d}", {"E.next_input": (t * 1000, d, "front")})
                for t, d in ((80, 6), (86, 6), (92, 6), (98, 6), (92, 4), (98, 4))
            ),
        ]
    if mode == "prior":
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Shortcut overlap requires B1 with standard context")
        return [
            ("control", {}),
            *(
                (f"route{g}_{l}", {"E.prior": (g * 1000, l * 1000)})
                for g, l in ((0, 0), (0, 56), (18, 56), (30, 56), (36, 60), (42, 61), (48, 61), (54, 61), (48, 48))
            ),
        ]
    if mode == "joint":
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Joint mixer and expert schedules require a single standard user")
        row = {"M.single_row": True, "M.single_state_vc": 5}
        return [
            ("control", {}),
            ("row_state", row),
            *((f"row{t}_{p}", {**row, "E.ahead": (t * 1000, p, 2)}) for t in (57, 60, 62, 64, 67) for p in (64, 80)),
            *((f"row{t}_48", {**row, "E.ahead": (t * 1000, 48, 2)}) for t in (62, 65, 68)),
            ("row72_64", {**row, "E.ahead": (72000, 64, 2)}),
        ]
    if mode == "mixer":
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Single-row mixer trials require B1 with a standard context")
        row = {"M.single_row": True}
        joint = {**row, "M.single_state_vc": 5, "M.single_w1_vc": 11}
        return [
            ("control", {}),
            *((f"w1_{v}", {"M.single_w1_vc": v}) for v in (10, 11)),
            ("row", row),
            *((f"state{v}", {"M.single_state_vc": v}) for v in (0, 1, 2, 3, 5)),
            ("row_one", {**row, "M.single_state_vc": 1}),
            *((f"w1_{v}_state", {"M.single_w1_vc": v, "M.single_state_vc": 5}) for v in (10, 11)),
            ("row_state", {**row, "M.single_state_vc": 5}),
            ("row_combined", joint),
            ("row_readout", {**joint, "M.readout_mode": 3}),
            ("row_register", {**joint, "M.readout_mode": 7}),
        ]
    if mode == "late":
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Delayed reads require B1 with a standard context")
        return [
            ("control", {}),
            *(
                (f"lead{t}_{p}", {"E.ahead": (t * 1000, p, 2)})
                for p, delays in ((80, range(64, 77, 2)), (64, (68, 72, 76)), (48, (68, 72, 76)))
                for t in delays
            ),
        ]
    if mode == "ahead":
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Weight lookahead requires B1 with a standard context")
        return [
            ("control", {}),
            ("gate", {"E.ahead": (56000, 80, 1)}),
            *((f"lead{t}", {"E.ahead": (t * 1000, 80, 2)}) for t in (44, 50, 54, 58, 62)),
            ("partial", {"E.ahead": (56000, 64, 2)}),
        ]
    if mode == "single":
        if batch != 1 or max(contexts) > 73728:
            raise ValueError("Single-row schedules require B1 with a standard context")
        return [
            ("control", {"E.stripe_unpack": 0}),
            ("down", {"E.stripe_unpack": 2}),
            ("both", {"E.stripe_unpack": 3}),
            ("project", {"E.stripe_unpack": 0, "*.projection_vc": 11}),
            ("combined", {"E.stripe_unpack": 3, "*.projection_vc": 11}),
        ]
    raise ValueError(mode)


@contextmanager
def apply(model, changes, *, sampler=None):
    old = []
    try:
        for key, value in changes.items():
            symbol, field = key.split(".")
            if symbol == "W":
                if field != "b1_input" or value not in range(4) or len(model.layers) != 72:
                    raise ValueError(key)
                for layer in model.layers:
                    old.append((layer.wide, field, getattr(layer.wide, field)))
                    setattr(layer.wide, field, value)
                continue
            if symbol == "V":
                if field != "weight_stream" or not all(s.bfp8 for s in model.head.stripes):
                    raise ValueError("Vocabulary stream comparisons need all BFP8 stripes")
                old.append((model.head, field, getattr(model.head, field)))
                setattr(model.head, field, value)
                continue
            if symbol == "S":
                if sampler is None or field not in ("score_first", "rotate", "region"):
                    raise ValueError(key)
                old.append((sampler, field, getattr(sampler, field)))
                setattr(sampler, field, value)
                continue
            if symbol == "EM":
                if field not in ("single_release", "single_notify", "early_qk"):
                    raise ValueError(key)
                # The four non-EM projections have BF16 replica columns.
                # Their output owner mapping differs, so leave them unchanged.
                edges = [layer for i, layer in enumerate(model.layers) if i and model.pattern[i - 1 : i + 1] == "EM"]
                if (
                    len(edges) != 28
                    or model.pattern.count("M") != 32
                    or not all(
                        layer.shadow_v
                        and layer.stage.early_gate
                        and not (layer.rebalance or layer.head_waves or layer.stage.split_values)
                        for layer in edges
                    )
                ):
                    raise ValueError("EM signals require all 28 standard protected layouts")
                for layer in edges:
                    old.append((layer.stage, field, getattr(layer.stage, field)))
                    setattr(layer.stage, field, value)
                continue
            if symbol == "B":
                old.append((model.boundary, field, getattr(model.boundary, field)))
                setattr(model.boundary, field, value)
                continue
            matched = 0
            for kind, layer in zip(model.pattern, model.layers, strict=True):
                if kind != symbol:
                    continue
                obj = layer.stage if kind in ("*", "M") else layer
                if kind == "E" and not layer.dual:
                    raise ValueError("Unpack comparisons require split expert storage")
                old.append((obj, field, getattr(obj, field)))
                setattr(obj, field, value)
                matched += 1
            if matched != {"*": 8, "E": 28, "M": 32}[symbol]:
                raise ValueError(key)
        yield
    finally:
        for obj, field, value in reversed(old):
            setattr(obj, field, value)


class Comparison:
    """Use the full per-chip tensors from the first pass. Fail on absent records as well as differences."""

    def __init__(self):
        self.control = {}
        self.index = 0
        self.seen = set()

    def check(self, label, pieces):
        if label in self.seen:
            raise ValueError(label)
        self.seen.add(label)
        if not self.index:
            self.control[label] = [x.clone() for x in pieces]
        else:
            for rank, (x, y) in enumerate(zip(pieces, self.control[label], strict=True)):
                assert x.dtype == y.dtype and torch.equal(x, y), (label, rank)
            print(label, "identical", sum(x.numel() for x in pieces), flush=True)

    def finish(self):
        if not self.seen or self.seen != set(self.control):
            raise ValueError("Incomplete paired replay")
        self.index += 1
        self.seen.clear()


class Mirror:
    def __init__(self, log):
        self.targets = (sys.stdout, log)

    def write(self, text):
        for out in self.targets:
            out.write(text)
        return len(text)

    def flush(self):
        for out in self.targets:
            out.flush()


def check_spares(model, *, stagger=False):
    pairs = [
        (model.layers[i], model.layers[i + 1]) for i in range(len(model.pattern)) if model.pattern[i : i + 2] == "EM"
    ]
    if len(pairs) != 28 or not all(
        expert.next_input == (100000, 6, "stagger" if stagger else "tail")
        and expert.ahead == (50000 if stagger else 54000, 80, 2)
        and (not stagger or expert.sparse_ahead == (48000, 80, 2))
        and layer.shadow_v
        and layer.staged_chunks is not None
        and layer.stage.early_gate
        and layer.stage.single_row
        and layer.stage.single_depth == 12
        and layer.stage.value_depth == 10
        and not (layer.stage.single_notify or layer.stage.single_release)
        for expert, layer in pairs
    ):
        raise ValueError("Replica staging needs all 28 protected EM edges with --row-decode and --stage-input 6")


def run(model, args, replay, *, sampler=None):
    if args.compare_schedules is None:
        replay(model, args, None)
        return
    cases = plan(args.compare_schedules, args.batch, args.contexts)
    if args.compare_schedules.startswith("b1_input"):
        if not model.stagger_input or any(
            layer.wide.b1_input
            or not (layer.wide.direct_unpack and layer.wide.precise)
            or kind == "E"
            and (layer.gate_fraction != 3 or not (layer.correction and layer.precise))
            for kind, layer in zip(model.pattern, model.layers, strict=True)
        ):
            raise ValueError("B1 input trials need precise reads, direct unpack, --gate-fraction 3 and --stagger-input")
        check_spares(model, stagger=True)
    if args.compare_schedules in ("expert_tail", "expert_tail_unmarked", "b1_input_tail", "b1_input_tail_unmarked"):
        if not model.stagger_input or any(
            layer.parallel_tail or layer.shared_tp or layer.wide.moe_retain_mode != 5
            for kind, layer in zip(model.pattern, model.layers, strict=True)
            if kind == "E"
        ):
            raise ValueError("Expert residuals need --stagger-input and retained mode 5 with BF16 shared rank outputs")
        check_spares(model, stagger=True)
    if args.compare_schedules in ("parallel_gains", "parallel_gains_unmarked"):
        if not model.stagger_input or any(
            layer.stage.parallel_gains or layer.wide.retain_mode != 6
            for c, layer in zip(model.pattern, model.layers, strict=True)
            if c == "M"
        ):
            raise ValueError("Parallel gains need --stagger-input and retained mode 6")
        check_spares(model, stagger=True)
    if args.compare_schedules in ("gdp_relay", "gdp_relay_unmarked"):
        if not model.stagger_input or any(
            (kind == "E" and layer.gdp_relay)
            or (kind == "M" and (layer.stage.early_qk or layer.stage.parallel_gains != 2))
            for kind, layer in zip(model.pattern, model.layers, strict=True)
        ):
            raise ValueError("GDP relay trials need --stagger-input, --gdp-gains 2 and the original projection")
        check_spares(model, stagger=True)
    if args.compare_schedules in ("early_qk", "early_qk_unmarked"):
        if not model.stagger_input:
            raise ValueError("Early QK needs --stagger-input")
        check_spares(model, stagger=True)
    if args.compare_schedules in GDP_SPARE:
        check_spares(model)
    if args.compare_schedules in ("batch_next", "batch_next_unmarked"):
        if model.early_weights is None or model.boundary.mixed_w1 != "row12_tall" or model.boundary.batch_next_w1:
            raise ValueError("Staging requires --early-experts --batch-projection row12_tall and no prior staging")
        if (
            sum(model.pattern[i : i + 2] == "EM" and model.layers[i + 1].shadow_v for i in range(len(model.pattern)))
            != 28
        ):
            raise ValueError("Staging requires all 28 expert to protected GDP edges")
    if args.compare_schedules in ("mixed", "row_depth", "row_tall", "batch_next", "batch_next_unmarked"):
        mixed = [
            layer for kind, layer in zip(model.pattern, model.layers, strict=True) if kind == "M" and layer.shadow_v
        ]
        if not mixed or not all(layer.stage.pair_decode and layer.stage.batch_overlap for layer in mixed):
            raise ValueError("Mixed B16 trials require --shadow-v and --overlap-decode")
    args.folder = args.folder.resolve()
    if args.compare_routes:
        args.compare_routes = args.compare_routes.resolve()
    verify = Comparison()
    for name, changes in cases:
        directory = Path.cwd() / name
        directory.mkdir()
        with (
            apply(model, changes, sampler=sampler),
            chdir(directory),
            Path("output.log").open("x") as log,
            redirect_stdout(Mirror(log)),
        ):
            print("schedule", name, changes, flush=True)
            case = copy(args)
            if args.compare_schedules in (
                "tp_unmarked",
                "tail_delays",
                "tail_early",
                "sparse_unmarked",
                "sparse_waves_unmarked",
                "index_lead_unmarked",
                "index_lead_waves_unmarked",
                "paired_late_unmarked",
                "dsa_output_unmarked",
                "dsa_unmarked",
                "batch_index_unmarked",
                "shared_unmarked",
                "batch_next_unmarked",
                "batch_idle_unmarked",
                "batch_startup_unmarked",
                "batch_front_unmarked",
                "batch_transfer_unmarked",
                "batch_rank_unmarked",
                "batch_lead_unmarked",
                "batch_lanes_unmarked",
                "gdp_sender_unmarked",
                "gdp_spare_unmarked",
                "parallel_gains_unmarked",
                "expert_tail_unmarked",
                "b1_input_unmarked",
                "b1_input_tail_unmarked",
                "early_qk_unmarked",
                "gdp_relay_unmarked",
                "sampler",
                "vocabulary",
            ) or (args.compare_schedules == "instrumentation" and name == "unmarked"):
                case.profile = 0
            replay(model, case, verify)
            verify.finish()
