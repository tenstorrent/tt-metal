# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the prompt timing protocol."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

import torch

from .compare_prompt import bind_schedule, compare, schedules, uninterrupted


class Runtime:
    def __init__(self):
        self.live = set()
        self.traces = []

    def capture(self, op):
        self.live.add(op)
        return op

    def sync(self):
        pass

    def replay(self, trace):
        self.traces.append(trace)
        trace()

    def release(self, trace):
        self.live.remove(trace)


class ComparePrompt(unittest.TestCase):
    def test_paired_experts(self):
        from .compare_prompt import paired_experts
        from .read_channels import available

        class Prompt:
            local_plans = True
            local_reads = available()["prefix32"]

            def __init__(self, layer, exchange, a, b, c, rows):
                self.args = (self.local_reads, layer, a, b, c, rows)

            def bind(self):
                return self.args, None

        base = [object() for _ in range(57)]
        model = SimpleNamespace(pattern="ME" * 28, layers=[SimpleNamespace(dual=True) for _ in range(56)])
        p = SimpleNamespace(
            bindings={4096: SimpleNamespace(programs=base)}, sizes=[128, 4096], residuals=[0, 1, 2], exchange=None
        )
        alternate = paired_experts(Prompt, model, p, "front_peer")
        self.assertEqual(Prompt.local_reads, available()["prefix32"])
        self.assertEqual(available()["front_peer16"], dict(available()["front_peer"], early_odd=16))
        for i, op in enumerate(alternate):
            if i and i % 2 == 0:
                self.assertEqual(
                    op, (available()["front_peer"], model.layers[i - 1], (i - 2) % 3, (i - 1) % 3, i % 3, 4096)
                )
            else:
                self.assertIs(op, base[i])
        with self.assertRaises(ValueError):
            paired_experts(Prompt, model, p, "prefix32")

    def test_full(self):
        rt = Runtime()
        names = []
        states = []

        def control():
            names.append("A")

        def candidate():
            names.append("B")

        p = SimpleNamespace(rt=rt, traces={4096: control}, alternate=[candidate])

        def request():
            rt.replay(p.traces[4096])
            return len(names)

        def verify(actual, state):
            self.assertEqual(actual, len(names))
            if state:
                states.append(names[-1])

        with redirect_stdout(StringIO()):
            elapsed = uninterrupted(p, 4096, request, verify, 4)
        self.assertEqual("".join(names), "BA" + "ABBA" * 2 + "AB")
        self.assertEqual(len(elapsed), 4)
        self.assertEqual(states, ["A", "B"])
        self.assertFalse(rt.live)
        self.assertIs(p.traces[4096], control)
        with self.assertRaises(ValueError):
            uninterrupted(p, 4096, request, verify, 3)

        def fail(actual, state):
            raise AssertionError("bad logits")

        with self.assertRaisesRegex(AssertionError, "bad logits"):
            uninterrupted(p, 4096, request, fail, 2)
        self.assertFalse(rt.live)
        self.assertIs(p.traces[4096], control)

    def trial(self, layer, damage=None):
        runtime = Runtime()
        data = [torch.tensor([0.0]) for _ in range(4)]

        def build(settings):
            def op():
                self.assertIn(settings, schedules().values())
                if damage and "lane_plan" in settings:
                    damage(data)

            return op

        def read():
            return [x.clone() for x in data]

        def control():
            self.assertFalse(runtime.live)

        try:
            with redirect_stdout(StringIO()):
                times = compare(runtime, control, build, read, 3, layer)
        finally:
            self.assertFalse(runtime.live)
        self.assertEqual(runtime.traces.count(control), 8)
        self.assertEqual(len(runtime.traces), 4 * len(times))
        return list(times)

    def test_lane_local(self):
        from .compare_prompt import local_schedules

        plan = local_schedules()
        seen = []
        runtime = Runtime()
        row = torch.arange(16, dtype=torch.bfloat16)

        def build(settings):
            seen.append(settings)
            return lambda: None

        with redirect_stdout(StringIO()):
            values = compare(runtime, lambda: None, build, lambda: [row.clone() for _ in range(4)], 3, 6, plan)
        self.assertEqual(seen, list(reversed(plan.values())))
        self.assertEqual(list(values), ["first", *reversed(plan), "last"])
        self.assertFalse(runtime.live)
        self.assertEqual({v.get("dram_reorder", 0) for v in seen}, {0, 1, 2, 3})
        self.assertEqual({v.get("lane_bias", 0) for v in seen}, {0, 7, 12})

    def test_pipeline(self):
        from .read_channels import available, pipeline_schedules

        variants = pipeline_schedules()
        self.assertEqual(variants["all_late2"], available()["all_late2"])
        for n in (64, 96):
            key = f"reuse{n}"
            self.assertEqual(variants[key], dict(variants["split_tilize"], lane_reuse=n))
            self.assertEqual(available()[key], variants[key])

        self.assertEqual(variants["norm24"], dict(variants["reuse96"], norm_l1=24))
        for n in (2, 4, 8):
            key = f"prefer{n}"
            self.assertEqual(variants[key], dict(variants["norm24"], prefer_lane=n))
            self.assertEqual(available()[key], variants[key])

    def test_hidden(self):
        from .read_channels import available, hidden_schedules

        baseline = available()["prefer4"]
        for key, values in hidden_schedules().items():
            self.assertEqual(values, available()[key])
            self.assertTrue((available()["norm24"] if key == "hidden_pack" else baseline).items() <= values.items())
            self.assertEqual(values.get("hidden_l1", False), key.startswith("hidden"))
            self.assertEqual(values.get("local_pack", False), key.endswith("_pack"))
            self.assertEqual(values.get("hidden_reader", False), "_reader" in key)
            self.assertEqual(values.get("expanded_l1", False), "_direct" in key or "_both" in key)
            self.assertEqual(values.get("combine_gains", False), "_gains" in key or "_both" in key)

    def test_split_expansion(self):
        from .read_channels import available, split_expansion_schedules

        ref = available()["hidden4_reader_both_pack"]
        cases = split_expansion_schedules()
        self.assertEqual(len(cases), 5)
        self.assertEqual(cases["hidden4_reader_both_pack"], ref)
        for name in ("join", "join64", "join_late", "join64_late"):
            self.assertEqual(
                cases[name], dict(ref, norm_prefix=64 if "64" in name else 0, split_expand=2 if "late" in name else 1)
            )
            self.assertEqual(cases[name], available()[name])

    def test_column_schedules(self):
        from .read_channels import available, column_schedules

        schedules = column_schedules()
        self.assertEqual(schedules["prefix32"], schedules["prefix_repeat"])
        self.assertEqual(dict(schedules["plain_mix16"], front_replica=1), schedules["front_mix16"])
        self.assertEqual(dict(schedules["plain_mix16"], pair_columns=3), schedules["columns_mix16"])
        self.assertEqual(dict(schedules["columns_mix"], early_odd=16), schedules["columns_mix16"])
        self.assertEqual(dict(schedules["columns_mix16"], peer_reads=(3, 3, 2)), schedules["columns_peer16"])
        for key, case in schedules.items():
            self.assertEqual(available()[key], case)
            self.assertFalse(case.get("front_replica") and case.get("pair_columns"))

    def test_cast_schedules(self):
        from .read_channels import available, cast_schedules

        cases = cast_schedules()
        base = available()["columns_peer16"]
        self.assertEqual(cases["cast_control"], base)
        self.assertEqual(cases["cast_repeat"], base)
        for layout in (1, 2):
            first = f"cast{layout}_"
            placed = dict(base, cast_layout=layout, cast_lag=0)
            self.assertEqual(cases[first + "place"], placed)
            single = dict(placed, peer_reads=(), cast_lag=1)
            self.assertEqual(cases[first + "one"], single)
            self.assertEqual(cases[first + "two"], dict(single, cast_lag=2))
            self.assertEqual(cases[first + "pull"], dict(single, half_transport=1))
            split = dict(single, half_transport=3, norm_prefix=64, split_expand=2)
            self.assertEqual(cases[first + "join"], split)
            self.assertEqual(cases[first + "both"], dict(split, cast_lag=2))
        for name, case in cases.items():
            self.assertEqual(available()[name], case)

    def test_short_scratch_schedules(self):
        from .read_channels import short_hold, short_scores

        base = short_scores()["split-rows32"]
        variants = short_hold()
        for name, mask in (("latent", 1), ("products", 2), ("both", 3)):
            self.assertEqual(variants["hold-" + name], dict(base, hold=mask))
        early = dict(base, hold=3, panel=32)
        self.assertEqual(variants["hold-early"], early)
        self.assertEqual(variants["hold-twin"], dict(early, twin=True))
        self.assertEqual(variants["hold-trim"], dict(early, live_faces=16))
        self.assertEqual(variants["hold-faces"], dict(early, live_faces=8))
        self.assertEqual(variants["hold-lanes"]["weight_noc1"], (3,) * 8)
        self.assertEqual(variants["hold-banks"]["weight_noc1"], (7, 0, 0, 0) * 2)
        self.assertNotIn("hold", base)

    def test_short_transfer_planes(self):
        from .read_channels import short_carry, short_hold, short_planes, short_schedules

        schedules = short_schedules()
        low = dict(short_hold()["hold-early"], planes=(255, 255, 3))
        self.assertEqual(schedules["planes-all"], low)
        self.assertEqual(schedules["carry-low"], dict(low, high_planes=0, fast_rank=True, reuse=True))
        self.assertEqual(schedules["planes-all"], short_planes()["planes-all"])
        self.assertEqual(schedules["carry-low"], short_carry()["carry-low"])
        self.assertNotIn("planes", schedules["hold-early"])

    def test_short_packets(self):
        from .read_channels import short_carry, short_schedules

        schedules = short_schedules()
        self.assertEqual(schedules["flow-16"], dict(schedules["hold-early"], burst=(16, 16)))
        for n in (8, 16):
            for label, original in (("low", "carry-low"), ("high", "carry-full")):
                self.assertEqual(schedules[f"packet-{label}-{n}"], dict(short_carry()[original], burst=(n, n)))
            self.assertEqual(
                schedules[f"packet-joint-{n}"], dict(schedules["hold-early"], burst=(n, n), fast_rank=True, reuse=True)
            )

    def test_medium_schedules(self):
        from .read_channels import available, medium_schedules, prefix_schedules

        cases = medium_schedules()
        self.assertTrue(cases.keys().isdisjoint(available()))
        self.assertEqual(cases["medium_plan"], prefix_schedules()["prefix32"])
        self.assertEqual(cases["medium_peer"], dict(cases["medium_plan"], peer_reads=(3, 3, 2)))
        self.assertEqual(cases["medium_mix"], dict(cases["medium_peer"], input_mix=2))
        base = cases["medium_replica"]
        self.assertEqual(base, dict(cases["medium_mix"], front_replica=1))
        self.assertEqual(cases["medium_gate"], dict(base, front_gate=True))
        self.assertEqual(cases["medium_lead"], dict(base, early_odd=16))
        self.assertEqual(cases["medium_stream"], dict(base, stream_groups=(2, 2, 0)))
        self.assertEqual(cases["medium_after"], dict(base, stream_groups=(0, 0, 1)))
        self.assertEqual(cases["medium_full"], dict(base, stream_groups=(2, 2, 1)))
        self.assertTrue(all(not case.get("front_half") for case in cases.values()))

    def test_triple_queue(self):
        from pathlib import Path
        from runpy import run_path

        from .read_channels import available, triple_schedules

        lane_order = run_path(str(Path(__file__).parent / "moe/prompt/pipeline_cases.py"))["lane_order"]
        cases = triple_schedules()
        self.assertEqual(cases["front_peer"], cases["front_peer_repeat"])
        self.assertEqual(cases["triple_same"], dict(cases["front_peer"], triple_queue=1))
        self.assertEqual(cases["triple_ahead"], dict(cases["front_peer"], triple_queue=2))
        self.assertEqual(cases["triple_high"], dict(cases["front_peer"], triple_queue=3))
        self.assertEqual(cases["triple_join"], dict(cases["half_join"], triple_queue=2))
        for name, value in cases.items():
            self.assertEqual(available()[name], value)
        experts = [3, 4, 5, 3, 4, 5]
        self.assertEqual(lane_order(experts, 96, slots=3), (list(range(6)), 3))
        self.assertEqual(lane_order(experts, 96, slots=2), (list(range(6)), 0))

    def test_path_schedules(self):
        from .read_channels import available, path_schedules

        cases = path_schedules()
        self.assertEqual(cases["half_both"], cases["paths_repeat"])
        self.assertEqual(cases["paths_rank_light"], dict(cases["rank_peer"], peer_paths="light"))
        self.assertEqual(cases["paths_rank_mixed"], dict(cases["rank_peer"], peer_paths="mixed"))
        for name, value in cases.items():
            self.assertEqual(available()[name], value)
            self.assertEqual(value["peer_reads"], (3, 3, 2))
            self.assertEqual(value["half_transport"], 3)

    def test_ready_schedules(self):
        from .read_channels import available, ready_schedules

        cases = ready_schedules()
        self.assertEqual(cases["half_both"], cases["ready_repeat"])
        self.assertEqual(cases["ready_rank_mix"], dict(cases["rank_sort"], peer_schedule=(3, 2)))
        for name, value in cases.items():
            self.assertEqual(available()[name], value)
            self.assertEqual(value["peer_reads"], (3, 3, 2))
            self.assertEqual(value["half_transport"], 3)

    def test_low_schedules(self):
        from .read_channels import available, low_schedules

        cases = low_schedules()
        self.assertEqual(cases["half_both"], cases["low_repeat"])
        self.assertEqual(cases["low_team"], dict(cases["team_three"], low_plane="balanced"))
        for key in ("up", "down", "both", "fixed", "balanced"):
            self.assertEqual(cases[f"low_{key}"], dict(cases["half_both"], low_plane=key))
        for name, value in cases.items():
            self.assertEqual(available()[name], value)

    def test_team_schedules(self):
        from .read_channels import available, team_schedules

        cases = team_schedules()
        self.assertEqual(cases["half_both"], cases["team_repeat"])
        self.assertEqual(cases["team_three"], dict(cases["rank_pair"], route_team=216))
        self.assertEqual(cases["team_four"], dict(cases["rank_pair"], route_team=288))
        self.assertEqual(cases["team_sort"], dict(cases["rank_sort"], route_team=216))
        for name, value in cases.items():
            self.assertEqual(available()[name], value)
            self.assertEqual(value["half_transport"], 3)

    def test_window_schedules(self):
        from .read_channels import available, rank_schedules, window_schedules

        cases = window_schedules()
        base = rank_schedules()["rank_block_push"]
        self.assertEqual(cases["rank_block_push"], base)
        self.assertEqual(cases["window_repeat"], base)
        for name, value in cases.items():
            self.assertEqual(available()[name], value)
        for name, modes in (
            ("size", (1, 1)),
            ("up", (2, 0)),
            ("down", (0, 3)),
            ("peer", (2, 2)),
            ("latent", (2, 3)),
        ):
            self.assertEqual(cases["window_" + name], dict(base, gather_window=modes))
        self.assertEqual(cases["window_split"], dict(cases["window_latent"], peer_planes=(1, 1)))

    def test_plane_schedules(self):
        from .read_channels import available, plane_schedules, rank_schedules

        cases = plane_schedules()
        base = rank_schedules()["rank_block_push"]
        self.assertEqual(cases["rank_block_push"], base)
        self.assertEqual(cases["planes_repeat"], base)
        for name, value in cases.items():
            self.assertEqual(available()[name], value)
        for name, modes in (
            ("split", (1, 1)),
            ("defer", (2, 2)),
            ("lead", (3, 3)),
            ("burst", (4, 4)),
            ("up", (3, 0)),
            ("down", (0, 3)),
        ):
            self.assertEqual(cases["planes_" + name], dict(base, peer_planes=modes))

    def test_rank_schedules(self):
        from .read_channels import available, rank_schedules

        cases = rank_schedules()
        self.assertEqual(cases["half_both"], cases["rank_repeat"])
        self.assertEqual(cases["rank_peer"], dict(cases["half_both"], selector_schedule=(9, 1, 0)))
        self.assertEqual(cases["rank_block_push"], dict(cases["rank_pair"], selector_schedule=(9, 4, 1)))
        for name, value in cases.items():
            self.assertEqual(available()[name], value)
            self.assertEqual(value["half_transport"], 3)

    def test_partial_schedules(self):
        from .read_channels import available, partial_schedules

        cases = partial_schedules()
        self.assertEqual(cases["front_peer"], cases["front_peer_repeat"])
        self.assertEqual(cases["partial_half_up"], dict(cases["half_both"], partial_rows=5))
        self.assertEqual(cases["partial_dots"], dict(cases["tiler_single"], partial_rows=3))
        for name, value in cases.items():
            self.assertEqual(available()[name], value)
            if value.get("partial_rows", 0) & 2:
                self.assertEqual(value["lane_tilers"], (16, 1))

    def test_half_transport(self):
        from .read_channels import available, half_schedules

        cases = half_schedules()
        self.assertEqual(cases["front_peer"], cases["front_peer_repeat"])
        self.assertEqual(cases["half_pull"], dict(cases["front_peer16"], half_transport=1))
        self.assertEqual(cases["half_receive"], dict(cases["front_peer16"], half_transport=2, norm_prefix=64))
        self.assertEqual(cases["half_both"], dict(cases["half_receive"], half_transport=3))
        self.assertEqual(cases["half_join"], dict(cases["half_both"], split_expand=2))
        for name, value in cases.items():
            self.assertEqual(available()[name], value)
            if name.startswith("half_pair_"):
                self.assertEqual(value, dict(cases[name.replace("pair_", "")], lane_tilers=(16, 2)))

    def test_residual_streams(self):
        from .read_channels import available, residual_schedules

        cases = residual_schedules()
        self.assertEqual(cases["front_mix16"], cases["front_mix16_repeat"])
        for name, value in cases.items():
            self.assertEqual(available()[name], value)
            if name.startswith("res_pair"):
                self.assertEqual(value["lane_tilers"], (16, 2))
            if "read" in name or "ahead" in name:
                self.assertEqual(value["residual_stream"], 1 if "read" in name else 2)
            if "pulse" in name or "28" in name:
                self.assertEqual((value["early_odd"], value["packet_headers"]), (28, 2))

    def test_lane_tilers(self):
        from .read_channels import available, tiler_schedules

        cases = tiler_schedules()
        base = available()["front_peer"]
        self.assertEqual(cases["front_peer"], base)
        self.assertEqual(cases["front_peer_repeat"], base)
        for key, value in cases.items():
            self.assertEqual(available()[key], value)
            if key.startswith("tiler_"):
                self.assertTrue(base.items() <= value.items())
                window, burst = value["lane_tilers"]
                self.assertIn(window, (8, 16, 24))
                self.assertIn(burst, (1, 2))
                self.assertEqual(value.get("group_batch", (1, 1))[1], 1)
                self.assertFalse(value.get("overlap_scatter"))

    def test_fanout_schedules(self):
        from .read_channels import available, fanout_schedules

        cases = fanout_schedules()
        self.assertEqual(cases["half_both"], cases["fanout_repeat"])
        for name, value in cases.items():
            self.assertEqual(available()[name], value)
        for name, mask in (("up", 1), ("down", 2), ("both", 3), ("all", 7)):
            self.assertEqual(cases["fanout_" + name], dict(cases["half_both"], peer_fanout=mask))
        for name, control in (
            ("product", "product_both"),
            ("sum", "sum_overlap"),
            ("gather", "gather_mixed"),
            ("low", "low_balanced"),
            ("team", "team_three"),
        ):
            self.assertEqual(cases["fanout_" + name], dict(cases[control], peer_fanout=7))

    def test_sum_schedules(self):
        from .read_channels import available, sum_schedules

        cases = sum_schedules()
        self.assertEqual(cases["half_both"], cases["sum_repeat"])
        for name, value in cases.items():
            self.assertEqual(available()[name], value)
        for name, control in (
            ("overlap", "half_both"),
            ("product", "product_both"),
            ("low", "low_balanced"),
            ("gather", "gather_mixed"),
            ("team", "team_three"),
        ):
            self.assertEqual(cases["sum_" + name], dict(cases[control], sum_reader=2))
        self.assertEqual(cases["sum_split"], dict(cases["half_both"], sum_reader=1))

    def test_product_schedules(self):
        from .read_channels import available, product_schedules

        cases = product_schedules()
        self.assertEqual(cases["half_both"], cases["product_repeat"])
        for name, value in cases.items():
            self.assertEqual(available()[name], value)
        for name, control in (
            ("both", "half_both"),
            ("low", "low_balanced"),
            ("ahead", "gather_mixed"),
            ("team", "team_three"),
        ):
            self.assertEqual(cases["product_" + name], dict(cases[control], product_dma=3))
        self.assertEqual(cases["product_write"], dict(cases["half_both"], product_dma=1))
        self.assertEqual(cases["product_read"], dict(cases["half_both"], product_dma=2))

    def test_gather_schedules(self):
        from .read_channels import available, gather_schedules

        cases = gather_schedules()
        self.assertEqual(cases["half_both"], cases["gather_repeat"])
        self.assertEqual(cases["gather_team"], dict(cases["team_three"], gather_ahead=(1, 5)))
        for name, value in cases.items():
            self.assertEqual(available()[name], value)
            if name.startswith("gather_") and not name.endswith("repeat"):
                up, down = value["gather_ahead"]
                self.assertTrue(up in (0, 1, 2) and down in (0, 4, 5, 6) and up + down)

    def test_stream_groups(self):
        from .read_channels import available, stream_schedules

        cases = stream_schedules()
        base = available()["front_peer"]
        self.assertEqual(cases["front_peer"], base)
        self.assertEqual(cases["front_peer_repeat"], base)
        self.assertEqual(len(cases), 8)
        for key, value in cases.items():
            self.assertEqual(available()[key], value)
            if key.startswith("stream_"):
                self.assertEqual(value.keys() - base.keys(), {"stream_groups"})
                self.assertTrue(base.items() <= value.items())
                self.assertEqual(len(value["stream_groups"]), 3)
                self.assertTrue(any(value["stream_groups"]))
                self.assertTrue(all(i in (0, 1, 2) for i in value["stream_groups"]))

    def test_peer_reads(self):
        from .read_channels import available, peer_schedules

        cases = peer_schedules()
        self.assertEqual(cases["prefix32"], cases["prefix_repeat"])
        self.assertEqual(len(cases), 7)
        for key, value in cases.items():
            self.assertEqual(available()[key], value)
            ref = cases["front_mix" if key.startswith("front") else "prefix32"]
            if key.endswith("_guard"):
                self.assertEqual(value, dict(ref, peer_reads=(4, 4, 2), peer_guard=True))
            if key.endswith("_peer"):
                self.assertEqual(value, dict(ref, peer_reads=(3, 3, 2)))

    def test_replicas(self):
        from .read_channels import available, replica_schedules

        ref = available()["prefix32"]
        cases = replica_schedules()
        self.assertEqual(cases["prefix_repeat"], ref)
        self.assertEqual(len(cases), 7)
        for key, value in cases.items():
            self.assertEqual(available()[key], value)
            self.assertFalse(value.get("front_probe"))
            if key.startswith("front_"):
                expected = dict(ref, front_replica=2 if "pair" in key else 1, front_half=True, front_gate=True)
                if "mix" in key:
                    expected["input_mix"] = 2
                if key.endswith("16"):
                    expected["early_odd"] = 16
                self.assertEqual(value, expected)

    def test_odd(self):
        from .read_channels import available, odd_schedules

        ref = available()["prefix32"]
        cases = odd_schedules()
        self.assertEqual(cases["prefix_repeat"], ref)
        for step in (8, 16):
            self.assertEqual(cases[f"lead{step}"], dict(ref, early_odd=step))
        self.assertEqual(cases["shortcut20"], dict(ref, register_rms=(2, 0)))
        self.assertEqual(cases["lead16_shortcut20"], dict(cases["shortcut20"], early_odd=16))
        for key, value in cases.items():
            self.assertEqual(available()[key], value)

    def test_drain(self):
        from .read_channels import available, drain_schedules

        ref = available()["prefix32"]
        cases = drain_schedules()
        self.assertEqual(cases["prefix32"], ref)
        self.assertEqual(cases["prefix_repeat"], ref)
        for d in (4, 5, 6):
            self.assertEqual(cases[f"drain{d}"], dict(ref, lane_drain=d))
            self.assertEqual(cases[f"drain{d}"], available()[f"drain{d}"])

    def test_prefix(self):
        from .read_channels import available, prefix_schedules

        ref = available()["hidden4_reader_both_pack"]
        settings = prefix_schedules()
        self.assertEqual(len(settings), 3)
        self.assertEqual(settings["hidden4_reader_both_pack"], ref)
        for rows in (32, 64):
            name = f"prefix{rows}"
            self.assertEqual(settings[name], dict(ref, norm_prefix=rows))
            self.assertEqual(available()[name], settings[name])

    def test_tagged(self):
        from .read_channels import available, tagged_schedules

        ref = available()["hidden4_reader_both_pack"]
        settings = tagged_schedules()
        self.assertEqual(len(settings), 10)
        for k, v in settings.items():
            self.assertTrue(ref.items() <= v.items())
            self.assertEqual(v, available()[k])
            self.assertEqual(v.get("input_mix", 0), {"mix": 2, "shared": 4, "shortcut": 3}.get(k.split("_")[-1], 0))
            self.assertEqual(v.get("tagged_input", 0), int(k[3]) if k.startswith("tag") else 0)

    def test_channels(self):
        from .read_channels import CHANNELS, available, channel_schedules, local_schedules

        joint = channel_schedules()
        self.assertEqual(joint["all"], local_schedules()["all"])
        self.assertTrue(all(available()[k] == v for k, v in joint.items()))
        for k, v in joint.items():
            if k == "all":
                continue
            self.assertIn(v["expert_channel"], CHANNELS)
            self.assertEqual(v.get("dram_reorder", 0), 3 if k.startswith("all_") else 0)
            self.assertIn(v.get("lane_bias", 0), (0, 7, 12))

    def test_order(self):
        plan = list(schedules())
        self.assertEqual(self.trial(5), ["first", *plan, "last"])
        self.assertEqual(self.trial(27), ["first", *reversed(plan), "last"])

    def test_negative_zero(self):
        with self.assertRaisesRegex(ValueError, "rank 3"):
            self.trial(5, lambda data: data[3].fill_(-0.0))

    def test_rank(self):
        with self.assertRaisesRegex(ValueError, "4 ranks"):
            self.trial(27, lambda data: data.pop() if len(data) == 4 else None)

    def test_binding(self):
        from types import SimpleNamespace

        class Prompt:
            slot_reuse = 0
            shared_ahead = 0

            def __init__(self, *args):
                self.args = args

            def bind(self):
                return (self.slot_reuse, self.shared_ahead, self.args), {}

        p = SimpleNamespace(residuals=["x", "y", "z"], exchange=4)
        out = bind_schedule(Prompt, p, 5, 5, schedules()["reuse"])
        self.assertEqual(out, (256, 1, (5, 4, "y", "z", "x", 4096)))
        short = bind_schedule(Prompt, p, 5, 5, dict(shared_ahead=1), rows=128)
        self.assertEqual(short, (0, 1, (5, 4, "y", "z", "x", 128)))
        self.assertEqual((Prompt.slot_reuse, Prompt.shared_ahead), (0, 0))
        with self.assertRaises(AttributeError):
            bind_schedule(Prompt, p, 5, 5, dict(slot_reuse=256, invalid_mode=1))
        self.assertEqual(Prompt.slot_reuse, 0)
