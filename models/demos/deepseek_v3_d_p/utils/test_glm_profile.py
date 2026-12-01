# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only adversarial evidence tests: python3 path/to/test_glm_profile.py."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("glm_profile", Path(__file__).with_name("glm_profile.py"))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def record(chip, runtime=1, start=10, end=20):
    return SimpleNamespace(chip_id=chip, runtime_id=runtime, start_timestamp=start,
                           end_timestamp=end, frequency=1.2, kernel_sources=["kernel.cpp"])


def batch(*records, dropped=0):
    return SimpleNamespace(records=records, dropped=dropped)


class EvidenceTests(unittest.TestCase):
    def test_recorded_glm_activation_matches_native_integer_abi(self):
        code=p.glm_flat_activation_code("silu")
        self.assertIs(type(code),int)
        self.assertEqual(code,0)
        for unsupported in ("gelu","swiglu_oai",None,0):
            with self.assertRaises(ValueError):p.glm_flat_activation_code(unsupported)

    def test_native_dictionary_expansion_preserves_identity(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"native.jsonl"
            sources = ["a/quote\"slash\\line\n.cpp", "z.cpp"]
            row = dict(runtime_id=7, chip_id=2, start_cycles=10, end_cycles=20, kernel_source_id=0)
            definition = dict(kind="kernel_sources", source_id=0, kernel_sources=sources)
            path.write_text(json.dumps(definition)+"\n"+json.dumps(row)+"\n")
            expanded = list(p.read_realtime_records(path))
            self.assertEqual(expanded, [{k:v for k,v in row.items() if k != "kernel_source_id"} | {"kernel_sources":sources}])
            for broken in ([row], [definition,definition,row], [definition,{**row,"kernel_sources":["wrong"]}]):
                path.write_text("\n".join(json.dumps(x) for x in broken)+"\n")
                with self.assertRaises(ValueError):
                    list(p.read_realtime_records(path))

    def test_clock_samples_bracket_a_loop_without_entering_replay_windows(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{"GLM_PROFILE_AUDIT":"0"}):
            events=[]
            with patch.object(p,"calibrate_mesh_clock",side_effect=lambda mesh,phase:events.append(phase.split(':')[0])):
                ledger=p.HostLedger(Path(d)/"host.jsonl")
                for _ in range(2):
                    ledger.replay(lambda:events.append("submit"),lambda:events.append("sync"))
                ledger.close()
            self.assertEqual(events,["before","submit","sync","submit","sync","after"])
            self.assertEqual(len((Path(d)/"host.jsonl").read_text().splitlines()),2)

    def test_clock_sampling_rejects_missing_chip_and_preserves_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            mesh=SimpleNamespace(get_device_ids=lambda:[0,1])
            api=SimpleNamespace(_ttnn=SimpleNamespace(profiler=SimpleNamespace(glm_profile_clock_sample=lambda mesh:None)))
            anchor=dict(kind="clock",chip_id=0,source="forced_finish_handshake")
            with patch.dict(sys.modules,{"ttnn":api}), \
                 patch.dict(os.environ,{"GLM_PROFILE_AUDIT":"1","GLM_PROFILE_OUT":d}), \
                 patch.object(p,"drain_audit",return_value=[anchor]):
                with self.assertRaisesRegex(ValueError,"missing/duplicate"):
                    p.calibrate_mesh_clock(mesh,"before:test")
            receipt=json.loads(next(Path(d).glob("clock-sampling-*.json")).read_text())
            self.assertEqual(receipt["status"],"FAIL")
            self.assertEqual(receipt["rounds"][0]["received"],{"0":1})

    def test_failed_replay_does_not_request_more_device_clock_work(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{"GLM_PROFILE_AUDIT":"0"}):
            events=[]
            def fail():
                raise RuntimeError("device operation failed")
            with patch.object(p,"calibrate_mesh_clock",side_effect=lambda mesh,phase:events.append(phase.split(':')[0])):
                ledger=p.HostLedger(Path(d)/"host.jsonl")
                with self.assertRaises(RuntimeError):
                    ledger.replay(fail,lambda:None)
                ledger.close()
            self.assertEqual(events,["before"])

    def test_all_chips_exact_counts_and_owned_copy(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"rt.jsonl"
            capture = p.RealtimeCapture(path, range(32))
            r = record(0)
            capture.callback(batch(r, *[record(i) for i in range(1,32)]))
            r.kernel_sources[0] = "mutated"
            self.assertEqual(capture.finish({i:1 for i in range(32)})["status"], "PASS")
            self.assertEqual(json.loads(path.read_text().splitlines()[0])["kernel_sources"], ["kernel.cpp"])

    def test_missing_and_backend_drops_fail(self):
        for dropped in (0, 3):
            with tempfile.TemporaryDirectory() as d:
                capture = p.RealtimeCapture(Path(d)/"rt.jsonl", [0,1])
                capture.callback(batch(record(0), dropped=dropped))
                q = capture.finish({0:1,1:1}, timeout_s=.01)
                self.assertEqual(q["status"], "FAIL")
                self.assertFalse(q["all_chip_coverage"])

    def test_invalid_timestamps_fail_without_silently_discarding(self):
        with tempfile.TemporaryDirectory() as d:
            capture=p.RealtimeCapture(Path(d)/"rt.jsonl",[0])
            capture.callback(batch(record(0,start=20,end=10)))
            quality=capture.finish({0:1})
            self.assertEqual(quality["status"],"FAIL")
            self.assertEqual(quality["invalid_records"],1)
            self.assertEqual(quality["written"],{0:1})

    def test_local_buffer_overflow_fails(self):
        ready = threading.Event()
        class Paused(p.RealtimeCapture):
            def _write(self):
                ready.wait()
                super()._write()
        with tempfile.TemporaryDirectory() as d:
            capture = Paused(Path(d)/"rt.jsonl", [0], max_records=1)
            capture.callback(batch(record(0), record(0,2)))
            ready.set()
            q = capture.finish({0:2}, timeout_s=.01)
            self.assertEqual(q["local_dropped"],1)
            self.assertEqual(q["status"],"FAIL")

    def test_disk_failure_is_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"rt.jsonl"
            path.write_text("existing attempt must survive")
            capture = p.RealtimeCapture(path,[0])
            capture.callback(batch(record(0)))
            self.assertEqual(capture.finish({0:1})["status"],"FAIL")
            self.assertEqual(path.read_text(), "existing attempt must survive")

    def test_mapping_ignores_cross_stream_completion_order(self):
        capture = [dict(chip_id=0,runtime_id=i,op_id=f"op{i}",layer=6,trace_id=4,
                        segment=1,sub_device=i,stream_order=0,kernel_sources=["kernel.cpp"]) for i in (1,2)]
        records = [dict(chip_id=0,runtime_id=i,start_cycles=i*10,end_cycles=i*10+4,
                        kernel_sources=["kernel.cpp"]) for i in (2,1)]
        self.assertEqual(len(p.normalize(records,capture,0)),2)
        for broken in (records[:1], records+records[:1], [{**records[0],"kernel_sources":["wrong"]},records[1]]):
            with self.assertRaises(ValueError):
                p.normalize(broken,capture,0)
        with self.assertRaises(ValueError):
            p.normalize(records,capture+capture[:1],0)

    def test_stream_order_mismatch_fails(self):
        capture = [dict(chip_id=0,runtime_id=i,op_id=f"op{i}",layer=6,trace_id=4,
                        segment=1,sub_device=0,stream_order=i,kernel_sources=["k"]) for i in (1,2)]
        records = [dict(chip_id=0,runtime_id=i,start_cycles=30-i*10,end_cycles=34-i*10,
                        kernel_sources=["k"]) for i in (1,2)]
        with self.assertRaises(ValueError):
            p.normalize(records,capture,0)

    def audit_events(self):
        events=[]
        def add(kind, **fields):
            events.append(dict(kind=kind, sequence=len(events), layer=6, phase="capture", **fields))
        add("operation", runtime_id_full=10, operation="sdpa")
        add("dispatch", runtime_id_full=10, chip_id=0, trace_id=4, cq=0,
            manager=7, sub_device=0, worker_cores=80, kernel_sources=["k"],mesh_id=0)
        add("operation", runtime_id_full=11, operation="push")
        add("dispatch", runtime_id_full=11, chip_id=0, trace_id=4, cq=0,
            manager=7, sub_device=1, worker_cores=40, kernel_sources=["k"],mesh_id=0)
        add("replay", trace_id=4, cq=0, mesh_id=0)
        add("replay", trace_id=4, cq=0, mesh_id=0)
        events.append(dict(kind="audit_quality", dropped=0, enabled=True))
        return events

    def test_audited_repeated_concurrent_trace_identity(self):
        plan=p.execution_plan(self.audit_events())
        # Cross-stream completion order differs, and the same trace runs twice.
        records=[dict(chip_id=0,runtime_id=rid,start_cycles=start,end_cycles=start+5,
                      kernel_sources=["k"]) for rid,start in ((11,3),(10,1),(10,20),(11,19))]
        result=p.normalize_executions(records,plan)
        self.assertEqual(len(result),4)
        self.assertEqual({row["instance"] for row in result},{4,5})
        with self.assertRaises(ValueError):
            p.normalize_executions(records[:-1],plan)
        self.assertEqual(len(p.execution_plan(self.audit_events(),first_sequence=5)),2)
        events=self.audit_events();events[4]["mesh_id"]=1
        with self.assertRaisesRegex(ValueError,"lacks captured"):
            p.execution_plan(events)

    def test_audit_loss_and_runtime_wrap_are_rejected(self):
        events=self.audit_events()
        for broken in (events[:2]+events[3:],events+[events[0]],
                       events[:-1]+[dict(kind="audit_quality",dropped=1,enabled=True)]):
            with self.assertRaises(ValueError):
                p.execution_plan(broken)
        events[2]["runtime_id_full"]=65546
        events[3]["runtime_id_full"]=65546
        with self.assertRaisesRegex(ValueError,"16-bit"):
            p.execution_plan(events)

    def test_audit_stream_overlap_and_wrong_kernel_fail(self):
        plan=p.execution_plan(self.audit_events())
        records=[dict(chip_id=0,runtime_id=rid,start_cycles=start,end_cycles=start+5,
                      kernel_sources=["k"]) for rid,start in ((10,1),(11,3),(10,2),(11,20))]
        with self.assertRaisesRegex(ValueError,"overlapping"):
            p.normalize_executions(records,plan)
        records[2]["start_cycles"]=20;records[2]["end_cycles"]=25
        records[0]["kernel_sources"]=["wrong"]
        with self.assertRaisesRegex(ValueError,"kernel"):
            p.normalize_executions(records,plan)

    def test_overlap_is_not_serial_sum(self):
        out=p.occupancy([(0,10),(5,15),(20,25),(2,3)])
        self.assertEqual(out["occupancy"],20)
        self.assertEqual(out["overlap"],6)
        self.assertEqual(out["gaps"],[[15,20]])
        with self.assertRaises(ValueError):
            p.occupancy([(3,2)])

    def test_closure_and_uncertainty(self):
        self.assertEqual(p.gate_a(100)["status"],"UNRESOLVED")
        q=p.gate_a(100,105,6,0,evidence=["independent-fit","host-boundaries"])
        self.assertEqual(q["residual_ns"],-11)
        self.assertEqual(q["status"],"FAIL")
        self.assertEqual(p.gate_a(100,90,5,2,evidence=["e"])["status"],"PASS")
        self.assertEqual(p.gate_a(100,90,5,10,evidence=["e"])["status"],"UNRESOLVED")

    def test_overhead_requires_same_node_and_workload(self):
        b={k:"matched" for k in p.MATCH_FIELDS}; b["median_ns"]=100
        self.assertEqual(p.gate_b(b,{**b,"node":"different"})["status"],"UNRESOLVED")
        self.assertEqual(p.gate_b(b,{**b,"median_ns":106})["status"],"FAIL")

    def test_clock_fit_requires_drift_and_no_extrapolation(self):
        samples=[dict(device_cycles=i,host_before_ns=100+2*i-1,host_after_ns=100+2*i+1) for i in (0,10,20)]
        fit=p.fit_clock(samples,independent_source="handshake.jsonl")
        self.assertAlmostEqual(fit["ns_per_cycle"],2)
        with self.assertRaises(ValueError):
            p.align_interval(5,15,fit)
        fit["drift_bound_ns"]=1
        self.assertEqual(p.align_interval(5,15,fit)["start_ns"],110)
        with self.assertRaises(ValueError):
            p.align_interval(5,21,fit)

    def test_projection_missing_class(self):
        self.assertEqual(p.gate_c({"full80":19,"kv_only":1},{"full80":1},20,matched_identity=True)["status"],"UNRESOLVED")

    def test_row_block_ownership_preserves_complete_token_groups(self):
        positions=[list(range(i*640,(i+1)*640)) for i in range(8)]
        for blocks in (1,5):
            owners=p.owner_token_ids(positions,4,blocks)
            self.assertEqual(sorted(t for ts in owners.values() for t in ts),list(range(5120)))
            self.assertTrue(all(len(ts)==160 for ts in owners.values()))
        self.assertEqual(p.owner_token_ids(positions,4,5)[0][:33],list(range(32))+[128])
        with self.assertRaises(ValueError):
            p.owner_token_ids(positions,4,2)

    def test_complete_routes_require_explicit_ownership(self):
        rows={h:[list(range(8))+[0x3e00]*8 for _ in range(160)] for h in range(32)}
        ownership={h:list(range(h*160,(h+1)*160)) for h in range(32)}
        metadata=dict(source_commit="pin",prompt_id="p",chunk_id=0,layer=3,checkpoint_id="c",
                      expert_mapping_artifact="mapping.json",token_ownership_artifact="ownership.json",
                      physical_mesh_mapping={str(i):i for i in range(32)})
        out=p.export_routes(rows,ownership,list(reversed(range(256))),metadata)
        self.assertEqual(len(out["records"]),5120)
        self.assertEqual(out["records"][0]["experts"][0],255)
        self.assertEqual(out["records"][0]["weights"],[.125]*8)
        ownership[1][0]=0
        with self.assertRaises(ValueError):
            p.export_routes(rows,ownership,list(range(256)),metadata)


if __name__ == "__main__":
    unittest.main(verbosity=2)
