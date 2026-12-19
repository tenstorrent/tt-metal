# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for paired schedule replays."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from . import compare_schedules as schedules


class Compare(unittest.TestCase):
    def test_route_replay_dimensions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reference = torch.zeros(112, 28, 1, 10, dtype=torch.int32)
            for phase in ("forward", "feedback"):
                torch.save(reference, root / f"{phase}_b1_c32768_routes.pt")
            schedules.check_route_shapes(root, 1, [32768], 7, 16)
            with self.assertRaises(ValueError):
                schedules.check_route_shapes(root, 1, [32768], 5, 10)
            with self.assertRaises(FileNotFoundError):
                schedules.check_route_shapes(root, 1, [32768, 4096], 7, 16)
            torch.save(reference[:30], root / "feedback_b1_c32768_routes.pt")
            with self.assertRaises(ValueError):
                schedules.check_route_shapes(root, 1, [32768], 7, 16)

    def test_index_lead(self):
        for mode in ("index_lead", "index_lead_unmarked", "index_lead_waves", "index_lead_waves_unmarked"):
            for batch, context in ((16, 32768), (1, 1048576)):
                with self.assertRaises(ValueError):
                    schedules.plan(mode, batch, [context])
            cases = schedules.plan(mode, 1, [4096, 32768])
            self.assertEqual(cases[0][1], cases[-1][1])
            self.assertEqual(
                [v["*.index_lead"] for _, v in cases], [None, (0, 16384), (0, 4096), (32, 4096), (64, 4096), None]
            )
            for _, v in cases:
                self.assertEqual(v.get("E.sparse_waves"), (32, True) if "waves" in mode else None)

    def test_em_signals(self):
        pattern = "M-" * 4 + "*EM" * 28
        layers = [
            SimpleNamespace(
                shadow_v=i >= 8,
                rebalance=i < 8,
                head_waves=False,
                stage=SimpleNamespace(early_gate=True, split_values=False, single_notify=0, single_release=0),
            )
            for i in range(len(pattern))
        ]
        model = SimpleNamespace(pattern=pattern, layers=layers)
        for probe, field, count in (("em_notify", "single_notify", 2), ("em_release", "single_release", 5)):
            with self.assertRaises(ValueError):
                schedules.plan(probe, 16, [32768])
            cases = schedules.plan(probe, 1, [32768])
            self.assertEqual(len(cases), count + 2)
            for i, (_, settings) in enumerate(cases[1:-1], 1):
                with schedules.apply(model, settings):
                    self.assertEqual([getattr(lay.stage, field) for lay in layers], [0] * 8 + [0, 0, i] * 28)
                self.assertFalse(any(getattr(lay.stage, field) for lay in layers))
            layers[-1].rebalance = True
            with self.assertRaises(ValueError), schedules.apply(model, cases[1][1]):
                pass
            layers[-1].rebalance = False

    def test_parallel_gains(self):
        pattern = "M-" * 4 + "*EM" * 28
        layers = [
            SimpleNamespace(dual=True, ahead=(50000, 80, 2), stage=SimpleNamespace(parallel_gains=0)) for _ in pattern
        ]
        model = SimpleNamespace(pattern=pattern, layers=layers)
        for mode in ("parallel_gains", "parallel_gains_unmarked"):
            for batch, length in ((16, 32768), (1, 1048576)):
                with self.assertRaises(ValueError):
                    schedules.plan(mode, batch, [length])
            cases = schedules.plan(mode, 1, [32768])
            self.assertEqual(cases[0][1], cases[-1][1])
            for (_, changes), trial, lead in zip(cases, (0, 1, 2, 2, 2, 0), (50, 50, 50, 49, 48, 50), strict=True):
                with schedules.apply(model, changes):
                    for kind, layer in zip(pattern, layers, strict=True):
                        self.assertEqual(layer.stage.parallel_gains, trial if kind == "M" else 0)
                        self.assertEqual(layer.ahead, ((lead if kind == "E" else 50) * 1000, 80, 2))
                self.assertFalse(any(layer.stage.parallel_gains for layer in layers))
                self.assertTrue(all(layer.ahead == (50000, 80, 2) for layer in layers))

    def test_b1_input(self):
        pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        layers = [SimpleNamespace(wide=SimpleNamespace(b1_input=0), dual=True, parallel_tail=0) for _ in pattern]
        model = SimpleNamespace(pattern=pattern, layers=layers)
        for mode in ("b1_input", "b1_input_unmarked", "b1_input_tail", "b1_input_tail_unmarked"):
            self.assertIn(mode, schedules.MODES)
            for batch, length in ((16, 32768), (1, 73729)):
                with self.assertRaises(ValueError):
                    schedules.plan(mode, batch, [length])
            entries = schedules.plan(mode, 1, [32768])
            mix = (0, 0, 1, 2, 3, 2, 3, 0) if "tail" in mode else (0, 1, 2, 3, 0)
            tail = (0, 96, 96, 96, 96, 94, 94, 0) if "tail" in mode else (0,) * 5
            for (_, changes), x, t in zip(entries, mix, tail, strict=True):
                with schedules.apply(model, changes):
                    for layer, kind in zip(layers, pattern, strict=True):
                        self.assertEqual(layer.wide.b1_input, x)
                        self.assertEqual(layer.parallel_tail, t if kind == "E" else 0)
                self.assertFalse(any(l.wide.b1_input or l.parallel_tail for l in layers))
        with self.assertRaises(ValueError), schedules.apply(model, {"W.b1_input": 4}):
            pass

    def test_expert_tail(self):
        pattern = "M-" * 4 + "*EM" * 28
        layers = [SimpleNamespace(dual=True, parallel_tail=0) for _ in pattern]
        model = SimpleNamespace(pattern=pattern, layers=layers)
        for mode in ("expert_tail", "expert_tail_unmarked"):
            self.assertIn(mode, schedules.MODES)
            for batch, length in ((2, 32768), (1, 73729)):
                with self.assertRaises(ValueError):
                    schedules.plan(mode, batch, [length])
            cases = schedules.plan(mode, 1, [4096, 32768])
            self.assertEqual(cases[0][1], cases[-1][1])
            for (_, changes), timer in zip(cases, (0, 100, 98, 96, 94, 0), strict=True):
                with schedules.apply(model, changes):
                    self.assertEqual([layer.parallel_tail for layer in layers], [0] * 8 + [0, timer, 0] * 28)
                self.assertFalse(any(layer.parallel_tail for layer in layers))

    def test_gdp_relay(self):
        pattern = "M-" * 4 + "*EM" * 28
        layers = [
            SimpleNamespace(
                dual=True,
                gdp_relay=0,
                ahead=(50000, 80, 2),
                stage=SimpleNamespace(early_gate=True, early_qk=0, split_values=False),
                shadow_v=True,
                head_waves=False,
                rebalance=False,
            )
            for _ in pattern
        ]
        model = SimpleNamespace(pattern=pattern, layers=layers)
        for mode in ("gdp_relay", "gdp_relay_unmarked"):
            self.assertIn(mode, schedules.MODES)
            for batch, length in ((16, 32768), (1, 73729)):
                with self.assertRaises(ValueError):
                    schedules.plan(mode, batch, [length])
            cases = schedules.plan(mode, 1, [32768])
            self.assertEqual(cases[0][1], cases[-1][1])
            for (_, settings), groups, qk, delay in zip(
                cases,
                (0, 10, 0, 10, 10, 10, 5, 10, 0),
                (0, 0, 1, 1, 1, 1, 1, 2, 0),
                (50, 50, 50, 50, 51, 52, 51, 51, 50),
                strict=True,
            ):
                with schedules.apply(model, settings):
                    for i, (k, layer) in enumerate(zip(pattern, layers, strict=True)):
                        self.assertEqual(layer.gdp_relay, groups if k == "E" else 0)
                        self.assertEqual(layer.stage.early_qk, qk if k == "M" and i >= 8 else 0)
                        self.assertEqual(layer.ahead, ((delay if k == "E" else 50) * 1000, 80, 2))
                self.assertFalse(any(layer.gdp_relay or layer.stage.early_qk for layer in layers))
                self.assertTrue(all(layer.ahead == (50000, 80, 2) for layer in layers))

    def test_early_qk(self):
        pattern = "M-" * 4 + "*EM" * 28
        layers = []
        for _ in pattern:
            stage = SimpleNamespace(
                early_gate=True,
                single_row=True,
                single_depth=12,
                value_depth=10,
                single_notify=0,
                single_release=0,
                early_qk=0,
                split_values=False,
            )
            layer = SimpleNamespace(
                shadow_v=True,
                rebalance=False,
                head_waves=False,
                stage=stage,
                staged_chunks=(40,) * 32,
                dual=True,
                next_input=(100000, 6, "stagger"),
                ahead=(50000, 80, 2),
                sparse_ahead=(48000, 80, 2),
            )
            layers.append(layer)
        model = SimpleNamespace(pattern=pattern, layers=layers)
        for mode in ("early_qk", "early_qk_unmarked"):
            for n, length in ((16, 32768), (1, 1048576)):
                with self.assertRaises(ValueError):
                    schedules.plan(mode, n, [length])
            cases = schedules.plan(mode, 1, [32768])
            self.assertEqual(cases[0][1], cases[-1][1])
            self.assertEqual(len(cases), 8)
            for i, (_, changes) in enumerate(cases[1:-1]):
                with schedules.apply(model, changes):
                    self.assertEqual([lay.stage.early_qk for lay in layers], [0] * 8 + [0, 0, 1 + i // 3] * 28)
                    self.assertEqual(layers[9].ahead, (50000 - 2000 * (i % 3), 80, 2))
                self.assertFalse(any(lay.stage.early_qk for lay in layers))
                schedules.check_spares(model, stagger=True)
        layers[9].next_input = (100000, 6, "tail")
        with self.assertRaises(ValueError):
            schedules.check_spares(model, stagger=True)

    def test_spares(self):
        stage = SimpleNamespace(
            single_depth=12, value_depth=10, early_gate=True, single_row=True, single_notify=0, single_release=0
        )
        experts = [
            SimpleNamespace(dual=True, next_input=(100000, 6, "tail"), ahead=(54000, 80, 2), sparse_ahead=None)
            for _ in range(28)
        ]
        layers = [SimpleNamespace(stage=stage, staged_chunks=(40,) * 32, shadow_v=True) for _ in range(28)]
        model = SimpleNamespace(pattern="EM" * 28, layers=[x for p in zip(experts, layers, strict=True) for x in p])
        for mode in schedules.GDP_SPARE:
            for n, c in ((16, 32768), (1, 1048576)):
                with self.assertRaises(ValueError):
                    schedules.plan(mode, n, [c])
            runs = schedules.plan(mode, 1, [32768])
            self.assertEqual(runs[0][1], runs[-1][1])
            names = ("tail", "band", "spare", "stagger", "ring", "stagger", "ring", "ring", "ring", "tail")
            for (_, changes), name, lead in zip(runs, names, (54, 54, 54, 54, 54, 50, 52, 50, 48, 54), strict=True):
                with schedules.apply(model, changes):
                    for layer in experts:
                        self.assertEqual(layer.next_input, (100000, 6, name))
                        self.assertEqual(layer.ahead, (1000 * lead, 80, 2))
                        self.assertEqual(layer.sparse_ahead, (48000, 80, 2))
                schedules.check_spares(model)
        experts[7].next_input = (100000, 4, "tail")
        with self.assertRaises(ValueError):
            schedules.check_spares(model)
        experts[7].next_input = (100000, 6, "tail")
        layers[-1].staged_chunks = None
        with self.assertRaises(ValueError):
            schedules.check_spares(model)

    def test_batch_next(self):
        for mode in ("batch_next", "batch_next_unmarked"):
            for n, c in ((1, 32768), (8, 32768), (16, 1048576)):
                with self.assertRaises(ValueError):
                    schedules.plan(mode, n, [c])
            b = SimpleNamespace(batch_next_w1=0)
            model = SimpleNamespace(boundary=b)
            runs = schedules.plan(mode, 16, [32768])
            self.assertEqual([name for name, _ in runs], ["control", "stage4", "stage6", "repeat"])
            for (_, changes), expected in zip(runs, (0, 4, 6, 0), strict=True):
                with schedules.apply(model, changes):
                    self.assertEqual(b.batch_next_w1, expected)
                self.assertEqual(b.batch_next_w1, 0)

    def test_history_channels(self):
        for batch, contexts in ((16, [1048576]), (1, [32768]), (1, [4096, 1048576])):
            with self.assertRaises(ValueError):
                schedules.plan("tp_channels", batch, contexts)
        runs = schedules.plan("tp_channels", 1, [1048576])
        self.assertEqual([fields.get("*.key_vc") for _, fields in runs], [None, 0, 2, 4, 5, None])

    def test_weighted_history(self):
        for batch, contexts in ((1, [32768]), (16, [1048576])):
            with self.assertRaises(ValueError):
                schedules.plan("tp_balance", batch, contexts)
        changes = [fields.get("*.tp_balance", 0) for _, fields in schedules.plan("tp_balance", 1, [1048576])]
        self.assertEqual(changes, [0, 3, 4, 0])

    def test_output_staging(self):
        for mode in ("dsa_output", "dsa_output_direct", "dsa_output_unmarked"):
            for batch, length in ((2, 32768), (1, 1048576), (1, 16)):
                with self.assertRaises(ValueError):
                    schedules.plan(mode, batch, [length])
            cases = dict(schedules.plan(mode, 1, [4096, 32768]))
            self.assertEqual(cases["repeat"], cases["control"])
            self.assertIsNone(cases["control"]["*.projection_ahead"])
            self.assertEqual(cases["both52"]["*.projection_ahead"], (52000, "both"))
            self.assertIn("later52", cases)
            for changes in cases.values():
                self.assertEqual(changes["E.sparse_ahead"], (48000, 80, 2))
                if mode == "dsa_output_direct":
                    self.assertEqual(changes["E.sparse_direct"], (48, 5))
                    self.assertEqual(changes["*.scan_trial"], 0)
                else:
                    self.assertIsNone(changes["E.sparse_direct"])

    def test_matrices(self):
        for mode, n, c in [
            ("keys", 1, 1048576),
            ("tp_history", 1, 1048576),
            ("tp_packets", 1, 1048576),
            ("tp_balance", 1, 1048576),
            ("tp_channels", 1, 1048576),
            ("tp_unmarked", 1, 1048576),
            ("scan", 1, 32768),
            ("dsa_tall", 16, 32768),
            ("dsa_return", 16, 32768),
            ("batch_index", 16, 32768),
            ("batch_index_unmarked", 16, 32768),
            ("route_stage", 16, 32768),
            ("batch", 16, 32768),
            ("networks", 16, 32768),
            ("route_input", 16, 32768),
            ("batch_idle", 16, 32768),
            ("batch_idle_unmarked", 16, 32768),
            ("batch_startup", 16, 32768),
            ("batch_startup_unmarked", 16, 32768),
            ("batch_front_unmarked", 16, 32768),
            ("batch_transfer", 16, 32768),
            ("batch_transfer_unmarked", 16, 32768),
            ("batch_rank", 16, 32768),
            ("batch_rank_unmarked", 16, 32768),
            ("batch_lead", 16, 32768),
            ("batch_lead_unmarked", 16, 32768),
            ("batch_lanes", 16, 32768),
            ("batch_lanes_unmarked", 16, 32768),
            ("gdp_sender", 16, 32768),
            ("gdp_sender_unmarked", 16, 32768),
            ("batch_startup_staged", 16, 32768),
            ("shared_depth", 16, 32768),
            ("shared_unmarked", 16, 32768),
            ("exchange", 16, 32768),
            ("expansion", 16, 32768),
            ("single", 1, 4096),
            ("ahead", 1, 32768),
            ("late", 1, 32768),
            ("mixer", 1, 32768),
            ("joint", 1, 32768),
            ("prior", 1, 32768),
            ("next_input", 1, 32768),
            ("stagger", 1, 32768),
            ("tail_delays", 1, 32768),
            ("tail_early", 1, 32768),
            ("sparse_ahead", 1, 32768),
            ("sparse_waves", 1, 32768),
            ("sparse_waves_unmarked", 1, 4096),
            ("index_lead", 1, 32768),
            ("index_lead_unmarked", 1, 4096),
            ("index_lead_waves", 1, 32768),
            ("index_lead_waves_unmarked", 1, 4096),
            ("projection_ahead", 1, 32768),
            ("paired_leads", 1, 32768),
            ("dsa_output", 1, 32768),
            ("dsa_output_direct", 1, 32768),
            ("dsa_output_unmarked", 1, 32768),
            ("direct_notify", 1, 32768),
            ("gdp_release", 1, 32768),
            ("direct_ahead", 1, 32768),
            ("paired_direct", 1, 32768),
            ("paired_late_unmarked", 1, 32768),
            ("sparse_unmarked", 1, 32768),
            ("dsa_unmarked", 16, 32768),
        ]:
            stages = [
                SimpleNamespace(
                    key_network=0,
                    tp_history=0,
                    tp_packets=0,
                    tp_balance=0,
                    key_vc=None,
                    pull_exchange=None,
                    projection_vc=0,
                    projection_ahead=None,
                    histogram=0,
                    batch_digits=0,
                    scan_trial=0,
                    index_lead=None,
                    tall_projection=0,
                    batch_return=0,
                    batch_index=0,
                )
                for _ in range(8)
            ]
            experts = [
                SimpleNamespace(
                    dual=True,
                    stripe_unpack=0,
                    batch_unpack=None,
                    batch_networks=0,
                    route_input=0,
                    route_stage=0,
                    shared_depth=1,
                    batch_idle=0,
                    batch_startup=0,
                    batch_transfer=0,
                    batch_bisect=False,
                    batch_lead=0,
                    batch_lanes=0,
                    batch_routing=0,
                    early_tp=0,
                    split_expansion=0,
                    cache_level=None,
                    ahead=None,
                    prior=None,
                    next_input=None,
                    sparse_ahead=None,
                    sparse_direct=None,
                    sparse_waves=None,
                )
                for _ in range(28)
            ]
            mixers = [
                SimpleNamespace(
                    single_notify=0,
                    single_release=0,
                    direct_release=0,
                    single_state_vc=-1,
                    single_w1_vc=0,
                    single_row=False,
                    readout_mode=0,
                )
                for _ in range(32)
            ]
            model = SimpleNamespace(
                pattern="*" * 8 + "M" * 32 + "E" * 28,
                layers=[SimpleNamespace(stage=x) for x in stages + mixers] + experts,
            )
            by_kind = {"*": stages, "M": mixers, "E": experts}
            original = {id(obj): vars(obj).copy() for objects in by_kind.values() for obj in objects}
            variants = schedules.plan(mode, n, [c])
            args = SimpleNamespace(
                folder=Path("gold"), compare_routes=Path("prior"), compare_schedules=mode, batch=n, contexts=[c]
            )

            def replay(model, args, verify):
                self.assertTrue(args.folder.is_absolute() and args.compare_routes.is_absolute())
                if mode in (
                    "tp_unmarked",
                    "tail_delays",
                    "tail_early",
                    "dsa_output_unmarked",
                    "sparse_unmarked",
                    "sparse_waves_unmarked",
                    "index_lead_unmarked",
                    "index_lead_waves_unmarked",
                    "dsa_unmarked",
                    "batch_index_unmarked",
                    "shared_unmarked",
                    "batch_idle_unmarked",
                    "batch_startup_unmarked",
                    "batch_front_unmarked",
                    "batch_transfer_unmarked",
                    "batch_rank_unmarked",
                    "batch_lead_unmarked",
                    "batch_lanes_unmarked",
                    "gdp_sender_unmarked",
                ):
                    self.assertEqual(args.profile, 0)
                self.assertEqual(Path.cwd().name, variants[verify.index][0])
                for k, value in variants[verify.index][1].items():
                    symbol, field = k.split(".")
                    self.assertTrue(all(getattr(x, field) == value for x in by_kind[symbol]))
                verify.check("ids", [torch.arange(32)])

            with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp), contextlib.redirect_stdout(io.StringIO()):
                schedules.run(model, args, replay)
                for name, changes in variants:
                    self.assertIn(name, (Path(name) / "output.log").read_text())
                    for k, value in changes.items():
                        symbol, field = k.split(".")
                        self.assertTrue(all(getattr(x, field) == original[id(x)][field] for x in by_kind[symbol]))
            with self.assertRaises(ValueError):
                schedules.plan(mode, 8, [c])

    def test_batch_index(self):
        for mode in ("batch_index", "batch_index_unmarked"):
            self.assertIn(mode, schedules.MODES)
            variants = schedules.plan(mode, 16, [32768, 4096])
            self.assertEqual([v["*.batch_index"] for _, v in variants], [0, 1, 2, 3, 7, 0])
            with self.assertRaises(ValueError):
                schedules.plan(mode, 16, [1048576])

    def test_attention_return(self):
        for context in (4096, 32768, 245760):
            variants = schedules.plan("dsa_return", 16, [context])
            self.assertEqual([v.get("*.batch_return", 0) for _, v in variants], [0, 1, 7, 15, 0])
        for batch, ctx in ((8, 4096), (16, 1048576)):
            with self.assertRaises(ValueError):
                schedules.plan("dsa_return", batch, [ctx])

    def test_tall_projection(self):
        variants = schedules.plan("dsa_tall", 16, [32768])
        self.assertEqual(variants[0], ("control", {}))
        self.assertEqual([v["*.tall_projection"] for _, v in variants[1:]], [4, 6, 8])
        for batch in (1, 2, 4, 8):
            with self.assertRaises(ValueError):
                schedules.plan("dsa_tall", batch, [32768])

    def test_batch_idle(self):
        for mode in ("batch_idle", "batch_idle_unmarked"):
            self.assertEqual(
                schedules.plan(mode, 16, [32768]),
                [("control", {}), ("short", {"E.batch_idle": 1}), ("bypass", {"E.batch_idle": 2}), ("repeat", {})],
            )

    def test_batch_lanes(self):
        for mode in ("batch_lanes", "batch_lanes_unmarked"):
            for batch, context in ((1, 4096), (8, 32768), (16, 245761)):
                with self.assertRaises(ValueError):
                    schedules.plan(mode, batch, [context])
            cases = schedules.plan(mode, 16, [32768])
            self.assertEqual([v["E.batch_lanes"] for _, v in cases], [*range(9), 0])

    def test_batch_lead(self):
        for mode in ("batch_lead", "batch_lead_unmarked"):
            for batch, context in ((1, 4096), (8, 32768), (16, 245761)):
                with self.assertRaises(ValueError):
                    schedules.plan(mode, batch, [context])
            cases = schedules.plan(mode, 16, [32768])
            self.assertEqual(
                [(v["E.batch_bisect"], v["E.batch_routing"], v["E.batch_lead"]) for _, v in cases],
                [(0, 0, 0), (0, 0, 1), (0, 0, 2), (1, 9, 0), (1, 9, 1), (1, 9, 2), (0, 0, 0)],
            )

    def test_batch_rank(self):
        for mode in ("batch_rank", "batch_rank_unmarked"):
            for batch, context in ((1, 4096), (8, 32768), (16, 245761)):
                with self.assertRaises(ValueError):
                    schedules.plan(mode, batch, [context])
            cases = schedules.plan(mode, 16, [32768])
            self.assertEqual(
                [(v["E.batch_bisect"], v["E.batch_routing"]) for _, v in cases],
                [(False, 0), (True, 0), (False, 9), (True, 9), (False, 0)],
            )
            control = dict(schedules.plan("batch_front_unmarked", 16, [32768]))["norm_joined"]
            for _, settings in cases:
                self.assertEqual(
                    {k: v for k, v in settings.items() if k not in ("E.batch_bisect", "E.batch_routing")}, control
                )

    def test_batch_transfer(self):
        for mode in ("batch_transfer", "batch_transfer_unmarked"):
            for batch, context in ((1, 4096), (8, 32768), (16, 245761)):
                with self.assertRaises(ValueError):
                    schedules.plan(mode, batch, [context])
            cases = schedules.plan(mode, 16, [32768])
            self.assertEqual([v["E.batch_transfer"] for _, v in cases], [0, 1, 2, 4, 8, 12, 6, 10, 14, 0])
            control = dict(schedules.plan("batch_front_unmarked", 16, [32768]))["norm_joined"]
            for _, settings in cases:
                self.assertEqual({k: v for k, v in settings.items() if k != "E.batch_transfer"}, control)

    def test_batch_front(self):
        for batch, context in ((1, 4096), (8, 32768), (16, 245761)):
            with self.assertRaises(ValueError):
                schedules.plan("batch_front_unmarked", batch, [context])
        runs = schedules.plan("batch_front_unmarked", 16, [245760])
        self.assertEqual(
            [(r.get("E.batch_startup", 0), r.get("*.batch_return", 0), r.get("E.route_stage", 0)) for _, r in runs],
            [(0, 0, 0), (3, 0, 0), (0, 15, 0), (3, 15, 0), (3, 15, 1), (3, 15, 2), (0, 0, 0)],
        )

    def test_batch_startup(self):
        for mode in ("batch_startup", "batch_startup_unmarked", "batch_startup_staged"):
            with self.assertRaises(ValueError):
                schedules.plan(mode, 16, [1048576])
            runs = schedules.plan(mode, 16, [32768])
            cases = [(c.get("E.route_stage", 0), c.get("E.batch_startup", 0)) for _, c in runs]
            if mode == "batch_startup_staged":
                self.assertEqual(cases, [(0, 0), (1, 0), (1, 3), (2, 0), (2, 3), (0, 0)])
            else:
                self.assertEqual(cases, [(0, i) for i in (0, 1, 2, 3, 0)])

    def test_shared_depth(self):
        cases = schedules.plan("shared_depth", 16, [32768])
        self.assertEqual([changes for _, changes in cases], [{}, {"E.shared_depth": 2}, {"E.shared_depth": 3}])
        for batch in (1, 2, 4, 8):
            with self.assertRaises(ValueError):
                schedules.plan("shared_depth", batch, [32768])

    def test_batched_options(self):
        model = SimpleNamespace(
            boundary=SimpleNamespace(retain_decode=0),
            pattern="E" * 28,
            layers=[SimpleNamespace(dual=True, batch_ahead=None) for _ in range(28)],
        )
        for name, changes in schedules.plan("batch_residual", 16, [32768]):
            with schedules.apply(model, changes):
                self.assertEqual(model.boundary.retain_decode, changes.get("B.retain_decode", 0))
            self.assertEqual(model.boundary.retain_decode, 0)
        for n in (2, 4, 8, 16):
            for name, changes in schedules.plan("batched_ahead", n, [32768]):
                with schedules.apply(model, changes):
                    for e in model.layers:
                        self.assertEqual(e.batch_ahead, changes.get("E.batch_ahead"))
                self.assertTrue(all(e.batch_ahead is None for e in model.layers))

    def test_prior_roles(self):
        from .ahead_layout import prior_roles

        grid = [(x, y) for y in range(10) for x in range(11)]
        for i in range(110):
            order = grid[i:] + grid[:i]
            reserved = order[:39]
            leader, gate, latent = prior_roles((11, 10), reserved, grid[:16], grid[16:40])
            self.assertEqual((len(gate), len(latent)), (16, 24))
            self.assertEqual(len(set([*reserved, leader, *gate, *latent])), 80)
        with self.assertRaises(ValueError):
            prior_roles((11, 10), grid[:70], grid[:16], grid[16:40])

    def test_mixed_projections(self):
        from ..reference.value_columns import VALUE_SLOTS
        from .batch.mixed import TRIALS, near_values

        model = SimpleNamespace(boundary=SimpleNamespace(mixed_w1="control"))
        plans = schedules.plan("mixed", 16, [32768])
        tall = schedules.plan("row_tall", 16, [32768])
        self.assertEqual([k for k, v in tall], ["row12", "row12_ring", "row12_tall", "row12_tall_ring"])
        for i, pair in enumerate(tall):
            self.assertIn(pair, plans)
            trial = TRIALS[pair[0]]
            self.assertEqual((trial.depth, trial.placement, trial.unpack), (12, "row", False))
            self.assertEqual((trial.tall, trial.ring), (bool(i & 2), bool(i & 1)))
        with self.assertRaises(ValueError):
            schedules.plan("row_tall", 8, [32768])
        rows = schedules.plan("row_depth", 16, [32768])
        self.assertEqual([k for k, v in rows], ["control", "row10", "row12", "row12_stripe"])
        for pair in rows:
            self.assertIn(pair, plans)
        self.assertEqual([name for name, _ in plans], list(TRIALS))
        self.assertEqual(plans[0][0], "control")
        self.assertIsNone(TRIALS["control"])
        with self.assertRaises(ValueError):
            schedules.plan("mixed", 8, [32768])
        for name, changes in plans:
            with schedules.apply(model, changes):
                self.assertEqual(model.boundary.mixed_w1, name)
            self.assertEqual(model.boundary.mixed_w1, "control")
        original = [(i, *divmod(i, 4), (i + i // 4) % 4) for i in range(32)]
        remapped = near_values(reversed(original))
        self.assertEqual(sorted(c for c, *_ in remapped), list(range(32)))
        for index, (core, bank, slot, vc) in enumerate(remapped):
            self.assertEqual(index, bank * 4 + slot)
            self.assertEqual((bank, vc), (original[core][1], original[core][3]))
            self.assertEqual(core % 4 == 0, slot == VALUE_SLOTS[bank])
            for step in (1, 2, 4, 8, 16):
                peer = remapped[index ^ step]
                self.assertEqual((peer[1] * 4 + peer[2]) ^ step, index)
        with self.assertRaises(AssertionError):
            near_values(original[1:])

    def test_batched_relays(self):
        import random

        from .ahead_layout import batch_streams

        cells = [(x, y) for y in range(10) for x in range(11)]
        rng = random.Random(12)
        for free in range(10, 65):
            rng.shuffle(cells)
            occupied = set(cells[free:])
            targets = cells[16:56]
            lanes = batch_streams((11, 10), occupied, targets)
            self.assertTrue(occupied.isdisjoint(c for c, *_ in lanes))
            self.assertEqual(len(set(c for c, *_ in lanes)), len(lanes))
            self.assertEqual(sorted(i for c, a, b in lanes for i in a + b), list(range(40)))
            for c, a, b in lanes:
                self.assertTrue(1 <= len(a) <= 2 and 1 <= len(b) <= 2)
                for i in a + b:
                    bank, slot = divmod(i, 2) if i < 16 else divmod(i - 16, 3)
                    self.assertTrue(0 <= bank < 8)
                    for p in (48, 64, 80):
                        self.assertEqual([*range(p), *range(p, 96)], list(range(96)))
        with self.assertRaises(ValueError):
            batch_streams((11, 10), set(cells[9:]), cells[:40])

    def test_batched_storage(self):
        cases = schedules.plan("networks", 16, [4096, 32768])
        self.assertEqual(cases[0], ("control", {}))
        self.assertEqual(len(dict(cases)), 9)
        self.assertEqual(
            {(c["E.batch_unpack"], c["E.batch_networks"], c["E.cache_level"]) for _, c in cases[1:]},
            {(u, n, d) for u in (2, 3) for n in (0, 14) for d in (4, 6)},
        )

    def test_vocabulary(self):
        head = SimpleNamespace(stripes=[SimpleNamespace(bfp8=True) for _ in range(4)], weight_stream="short")
        model = SimpleNamespace(head=head)
        for batch in (1, 16):
            order = []
            for name, changes in schedules.plan("vocabulary", batch, [32768]):
                with schedules.apply(model, changes):
                    order.append((name, head.weight_stream))
                self.assertEqual(head.weight_stream, "short")
            self.assertEqual(
                order, [("control", "control"), ("short", "short"), ("narrow", "narrow"), ("repeat", "control")]
            )
        with self.assertRaises(ValueError), schedules.apply(model, {"V.weights": "bad"}):
            pass
        head.stripes[1].bfp8 = False
        with self.assertRaises(ValueError), schedules.apply(model, {"V.weight_stream": "narrow"}):
            pass

    def test_sampler(self):
        sampler = SimpleNamespace(region=256, score_first=False, rotate=True)
        cases = schedules.plan("sampler", 16, [32768])
        seen = []
        for _, fields in cases:
            with self.assertRaises(ValueError), schedules.apply(None, fields):
                pass
            with schedules.apply(None, fields, sampler=sampler):
                seen.append((sampler.region, sampler.score_first, sampler.rotate))
            self.assertEqual((sampler.region, sampler.score_first, sampler.rotate), (256, False, True))
        self.assertEqual(seen, [(128, False, False), (128, True, True), (64, True, True), (128, False, False)])

    def test_instrumentation(self):
        seen = []

        def trial(model, args, verify):
            seen.append((Path.cwd().name, args.profile))
            verify.check("ranks", [torch.tensor([i]) for i in range(4)])

        opts = SimpleNamespace(
            compare_schedules="instrumentation",
            profile=80,
            batch=16,
            folder=Path("gold"),
            compare_routes=None,
            contexts=[32768],
        )
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp), contextlib.redirect_stdout(io.StringIO()):
            schedules.run(None, opts, trial)
        self.assertEqual(seen, [("unmarked", 0), ("profiled", 80)])
        self.assertEqual(opts.profile, 80)

    def test_relays(self):
        from random import Random

        from .ahead_layout import assign

        rng = Random(392)
        cells = [(x, y) for x in range(11) for y in range(10)]
        for n in (16, 40):
            for _ in range(256):
                used = set(rng.sample(cells, 39))
                targets = rng.sample(cells, n)
                readers = list(assign((11, 10), used, targets))
                self.assertEqual(n, len(set(readers)))
                self.assertFalse(used.intersection(readers))
                for reader, target in zip(readers, targets, strict=True):
                    self.assertTrue(reader == target or reader not in targets)
        with self.assertRaises(ValueError):
            list(assign((11, 10), [], [cells[0]] * 2))
        with self.assertRaises(ValueError):
            list(assign((11, 10), cells[:105], cells[:6]))

    def test_mismatch(self):
        for fault in ("absent", "drift", "extra", "rank", "dtype"):
            check = schedules.Comparison()
            a = torch.arange(14)
            check.check("tensor", [a])
            check.check("expected", [a])
            check.finish()
            check.check("tensor", [a])
            with self.assertRaises((ValueError, AssertionError, KeyError)):
                if fault == "extra":
                    check.check("extra", [a])
                if fault != "absent":
                    check.check("expected", {"rank": [a, a], "drift": [a + 1], "dtype": [a.float()]}[fault])
                check.finish()
