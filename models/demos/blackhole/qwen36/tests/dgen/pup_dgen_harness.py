# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Drive the PUP d-gen prefill adapter the way the common prefill runner does, on one (1, 4) column, and check the
published state.

Runner steps reproduced: mesh open (``runner_utils.open_mesh_device`` with the adapter's L1_SMALL and trace region) ->
``allocate_kv_cache`` -> ``build_runtime`` -> ``compile`` -> ``build_kv_chunk_table`` (serialized to a file, as
``PREFILL_MIGRATION_EXPORT_TO_FILE=1``) -> per request ``make_chunk_input`` + ``prefill_chunk(0, actual_start=0,
actual_end=L, media_refs=...)`` with the per-chunk ``MediaRef``s the engine would send and the encoder's stored values
in an in-process embedding store. Not reproduced: the H2D socket (the runtime's tokens come from ``make_chunk_input``),
the layer-ack channel (a recording sink), the KV manager.

Checks per request:
  export   the published caches (engine-owned, contract form) decode back to exactly the runtime's working state (the
           model's paged K / V, the row's GDN scratch);
  ref      (``--gold DIR --ref DIR``: ``<name>.pt`` with the prompt ids, ``<name>.pt`` HF-layout state dumps +
           ``<name>_vision.pt`` the vision rows, from ``--vision DIR`` when given) the published state vs the reference dump: K / V (bf8 as cached), GDN
           recurrent (fp32), conv (bf16): exact-equal fraction, max abs diff, pcc per layer.
  acks     the layer groups the sink saw cover layers [0, 32) once per request ([0, 33) with MTP: the MTP row 32).
  mtp      (``PREFILL_MTP_LEVELS=1 PREFILL_MTP_WEIGHTS=...``) the MTP row's published K at a few positions vs the torch
           reference of ``pup_mtp_ref.py`` (``--mtp-ref DIR``: ``<name>_mtp_ref.pt``); the lookahead token is the
           reference's first generated token (``first_token``), the token after the prefilled prompt.
Timing: media / snapshot / restore / stage / prefill per request, median of --reps.

Usage (one (1, 4) column; Galaxy: TT_VISIBLE_DEVICES = its 4 chips + TT_MESH_GRAPH_DESC_PATH = a (1, 4) ring MGD):
  python pup_dgen_harness.py --gold DIR --ref DIR --names t2i_0,i2i1_0,i2i10 --out results.json
  python pup_dgen_harness.py --prompts prompts.json --out results.json      # text prompts, export check only
"""

import argparse
import hashlib
import json
import os
import time
import types

import numpy as np
import torch
from loguru import logger


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    if a.numel() == 0:
        return 1.0
    if torch.equal(a, b):
        return 1.0
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def _cmp(got, ref):
    got, ref = got.float(), ref.float()
    return dict(
        equal=float((got == ref).float().mean()),
        max_abs=float((got - ref).abs().max()) if got.numel() else 0.0,
        pcc=_pcc(got, ref),
    )


class _Sink:
    def __init__(self):
        self.records = []

    def layers_completed(self, layer_start, layer_end, slot_id, actual_start, actual_end):
        self.records.append((layer_start, layer_end, slot_id, actual_start, actual_end))


def _image_spans(ids, token, grids, merge=2):
    """[start, end) of each image's run of image tokens, in prompt order, sized by its grid."""
    spans, i, k = [], 0, 0
    ids = list(ids)
    while i < len(ids):
        if ids[i] == token:
            n = int(np.prod(grids[k])) // (merge * merge)
            assert ids[i : i + n] == [token] * n, f"image {k} run at {i}"
            spans.append((i, i + n))
            i += n
            k += 1
        else:
            i += 1
    assert k == len(grids), f"{k} image runs for {len(grids)} grids"
    return spans


def published_state(rt, kv, slot, L):
    """Decode the engine-owned caches (contract form) back to the HF layout of the reference dump."""
    import ttnn
    from models.demos.blackhole.qwen36.tt.runners import gdn_state as gs

    geo = kv.gdn.geometry
    out = {}
    dev = lambda t: [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]  # noqa: E731
    k_dev, v_dev = dev(kv.k), dev(kv.v)
    from models.demos.blackhole.qwen36.tt.runners import kv_table

    # K is published in the decode ring's interleaved-RoPE order: back to HF order for the reference
    k_hf = torch.argsort(kv_table.interleaved_k_perm(int(k_dev[0].shape[-1])))
    for pos, li in enumerate(kv.attn_layer_ids):
        b = slot * kv.num_attn_layers + pos
        out[li] = {
            "keys": torch.stack([x[b, 0, :L][..., k_hf] for x in k_dev]).to(torch.bfloat16),
            "values": torch.stack([x[b, 0, :L] for x in v_dev]).to(torch.bfloat16),
        }
    from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import assemble_convolution, assemble_recurrent

    rec_dev, conv_dev = dev(kv.gdn.recurrent), dev(kv.gdn.convolution)
    nk = int(rt.dn_list[0].Nk) * geo.tensor_parallel_size
    for pos, li in enumerate(kv.gdn_layer_ids):
        b = slot * kv.gdn.num_layers + pos
        rsegs, csegs = {}, {}
        for c in range(geo.tensor_parallel_size):
            rec = rec_dev[c][b].float()  # [8, D, D]
            rows = conv_dev[c][b].to(torch.bfloat16)  # [shards, 192]
            for h in range(geo.local_heads):
                for band in range(geo.bands):
                    rsegs[geo.recurrent_segment(c, h, band)] = rec[h][:, band * 32 : (band + 1) * 32]
                for branch in range(3):
                    for half in range(geo.halves):
                        page = rows[geo.convolution_stored_page(branch, h, half)]
                        csegs[geo.convolution_segment(branch, c, h, half)] = page.reshape(geo.conv_history, -1)
        out[li] = {
            "recurrent_state": assemble_recurrent(rsegs, geo),
            "conv_state": gs.hf_conv_state(gs.per_value_head_to_native(assemble_convolution(csegs, geo), geo, nk)),
        }
    return out


def working_state(rt, L):
    """The runtime's own state after the prefill (what the publish copies), in the same HF layout."""
    import ttnn

    m = rt.model
    out = {}
    nb = -(-L // rt.block)
    for li, att in rt.kv_rows:  # the attention layers, then the MTP layer (row 32)
        kv = []
        for c in (att.paged_k, att.paged_v):
            per = [ttnn.to_torch(x) for x in ttnn.get_device_tensors(c)]
            kv.append(torch.stack([x[:nb, 0].reshape(-1, x.shape[-1])[:L] for x in per]).to(torch.bfloat16))
        out[li] = {"keys": kv[0], "values": kv[1]}
    for li in rt.gdn_layer_ids:
        dn = m.layers[li].attention
        rec_t, conv_t = rt.scratch[id(dn)].rec, rt.scratch[id(dn)].conv
        rec = torch.cat([ttnn.to_torch(x)[0] for x in ttnn.get_device_tensors(rec_t)], 0).float()
        cols = []
        for mi in range(dn.K):
            per = [ttnn.to_torch(x).reshape(-1) for x in ttnn.get_device_tensors(conv_t[mi])]
            kd = dn.Nk * dn.Dk
            cols.append(
                torch.cat(
                    [torch.cat([p[a:b] for p in per]) for a, b in ((0, kd), (kd, 2 * kd), (2 * kd, per[0].shape[0]))]
                )
            )
        conv = torch.stack(cols, 1).to(torch.bfloat16)
        conv[:, 0] = 0  # the shifted-out input is not migrated
        out[li] = {"recurrent_state": rec, "conv_state": conv}
    return out


def compare(a, b, label):
    res = {}
    for li in sorted(set(a) & set(b)):  # a reference dump has no MTP row
        for key in a[li]:
            ga, gb = a[li][key], b[li][key]
            if key == "conv_state":
                ga, gb = ga[:, 1:], gb[:, 1:]
            if ga.shape != gb.shape:
                res[f"{li}.{key}"] = {"shape": [list(ga.shape), list(gb.shape)]}
                continue
            res[f"{li}.{key}"] = _cmp(ga, gb)
    worst = {}
    for k, v in res.items():
        kind = k.split(".", 1)[1]
        if "pcc" not in v:
            worst[kind] = {"shape_mismatch": v}
            continue
        w = worst.setdefault(kind, dict(equal=1.0, max_abs=0.0, pcc=1.0))
        w["equal"] = min(w["equal"], v["equal"])
        w["max_abs"] = max(w["max_abs"], v["max_abs"])
        w["pcc"] = min(w["pcc"], v["pcc"])
    logger.info(f"CMP {label}: " + "; ".join(f"{k} {v}" for k, v in worst.items()))
    return {"per_layer": res, "worst": worst}


def _check_acks(records, L, num_layers=32):
    """The sink's records of the last request: consecutive layer groups covering [0, num_layers) (the trunk + the MTP
    row), each (slot 0, 0, L)."""
    covered = []
    for l0, l1, slot, a0, a1 in records:
        assert (slot, a0, a1) == (0, 0, L), (slot, a0, a1, L)
        covered.extend(range(l0, l1))
    assert covered == list(range(num_layers)), covered
    return len(records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="")
    ap.add_argument("--ref", default="")
    ap.add_argument("--names", default="t2i_0,i2i1_0,i2i10")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--table", default="")
    ap.add_argument("--wait-ref", type=float, default=2400.0)
    ap.add_argument(
        "--prompts", default="", help="JSON list of {id, prompt_ids}: prefill these (text) instead of --names"
    )
    ap.add_argument("--cut", type=int, default=0, help="with --prompts: prefill the first CUT tokens (the P/D cut)")
    ap.add_argument(
        "--vision", default="", help="dir of <name>_vision.pt to splice instead of --ref's (pup_vision_hw.py)"
    )
    ap.add_argument("--mtp-ref", default="", help="dir of pup_mtp_ref.py's <name>_mtp_ref.pt (MTP row K reference)")
    a = ap.parse_args()

    # The runner's manifest env (setdefault, as prefill_runner._apply_manifest_env): the fabric mode among it
    manifest = os.path.join(os.path.dirname(__file__), "../../tt/runners/manifests/qwen35_9b_pup.json")
    for key, val in json.load(open(manifest))["env"].items():
        os.environ.setdefault(key, str(val))

    import ttnn
    from models.demos.blackhole.qwen36.tt.runners import media as pm
    from models.demos.blackhole.qwen36.tt.runners.adapter import Qwen35PupPrefillAdapter
    from models.demos.common.prefill.adapter import PrefillRunParams
    from models.demos.common.prefill.runners.runner_utils import open_mesh_device

    reader = pm.DictEmbeddingReader()
    adapter = Qwen35PupPrefillAdapter(media_reader=reader)
    cfg = adapter.pup_config
    mesh = open_mesh_device(
        (1, 4),
        adapter.fabric_payload_size(),
        l1_small_size=adapter.l1_small_size,
        trace_region_size=adapter.trace_region_size,
    )
    results = {"names": {}, "prompts": {}, "setup": {}, "config": {k: str(v) for k, v in vars(cfg).items()}}
    try:
        t0 = time.time()
        hf_config = adapter.load_hf_config()
        params = PrefillRunParams(
            mesh_shape=(1, 4),
            num_layers=32,
            first_layer_idx=0,
            is_first_rank=True,
            is_last_rank=True,
            max_seq_len=cfg.max_seq_len,
            chunk_size=cfg.chunk_size,
            num_users=cfg.num_users,
            capacity_factor=1,
            num_links=1,
            gate_mode_name="DEVICE_FP32",
            kv_only_last_layer=False,
            weight_cache_path=None,
            mtp_levels=int(os.environ.get("PREFILL_MTP_LEVELS", 0)),  # as the runner reads it
        )
        rt = adapter.build_runtime(mesh_device=mesh, hf_config=hf_config, params=params)
        kv = adapter.allocate_kv_cache(mesh_device=mesh, hf_config=hf_config, params=params)
        sink = _Sink()
        rt.set_layer_completion_sink(sink)
        t1 = time.time()
        rt.compile(kv)
        t2 = time.time()
        results["setup"] = dict(build_s=t1 - t0, compile_s=t2 - t1)
        if a.table:
            rt.build_kv_chunk_table(kv, a.table)
            results["setup"]["table"] = a.table
        logger.info(f"HARNESS build {t1 - t0:.1f}s compile {t2 - t1:.1f}s")

        def run(ids, refs=(), lookahead=None):
            sink.records.clear()
            mtp = {}
            if rt.mtp is not None:
                assert lookahead is not None, "MTP needs the token after the prefilled ones"
                mtp = dict(mtp_tokens=rt.make_mtp_input([lookahead]), provided_levels=0)
            rt.prefill_chunk(
                rt.make_chunk_input(ids),
                kv,
                slot_id=0,
                actual_start=0,
                actual_end=len(ids),
                media_refs=list(refs),
                **mtp,
            )
            ttnn.synchronize_device(mesh)
            return _check_acks(sink.records, len(ids), rt.num_model_layers)

        image_token = rt.image_token
        if a.prompts:
            for p in json.load(open(a.prompts)):
                ids = p["prompt_ids"][: a.cut or None]
                # the P/D cut's lookahead is prompt[cut]; a whole prompt's is the JSON's next_id (else its last id)
                nxt = p["prompt_ids"][a.cut] if a.cut else p.get("next_id", p["prompt_ids"][-1])
                groups = run(ids, lookahead=nxt)
                pub, work = published_state(rt, kv, 0, len(ids)), working_state(rt, len(ids))
                r = compare(pub, work, f"{p['id']} L={len(ids)} published vs working")
                results["prompts"][p["id"]] = dict(
                    L=len(ids), timing=dict(rt.last_timing), ack_groups=groups, export_vs_working=r["worst"]
                )
            a.names = ""
        for name in (n for n in a.names.split(",") if n):
            gold = torch.load(os.path.join(a.gold, f"{name}.pt"), weights_only=False)
            need = [os.path.join(a.ref, f"{name}.pt")]
            vision_file = os.path.join(a.vision or a.ref, f"{name}_vision.pt")
            if gold.get("grid") is not None:
                need.append(vision_file)
            deadline = time.time() + a.wait_ref
            while not all(os.path.exists(f) for f in need) and time.time() < deadline:
                time.sleep(10)  # the reference prefill (another box) is still dumping
            if not all(os.path.exists(f) for f in need):
                logger.warning(f"SKIP {name}: reference files missing {need}")
                continue
            time.sleep(2)
            ref = torch.load(need[0], weights_only=False)
            ids = gold["ids"][0].tolist()
            L = len(ids)
            refs = []
            if gold.get("grid") is not None:
                vis = torch.load(vision_file, weights_only=False)
                grids = [tuple(int(v) for v in g) for g in vis["grid"]]
                spans = _image_spans(ids, image_token, grids)
                rows = vis["rows"].to(torch.bfloat16)
                off = 0
                for (s, e), g in zip(spans, grids):
                    r = rows[off : off + (e - s)].view(torch.int16).numpy().view(np.uint16)
                    off += e - s
                    key = hashlib.sha256(r.tobytes()).digest()
                    reader.put(key, pm.stored_value(r, g, n_refs=len(grids)))
                    refs.append(types.SimpleNamespace(chunk_index=0, start_pos=s, end_pos=e, media_key=key))
                assert off == rows.shape[0], (off, rows.shape)
            timings = []
            for rep in range(a.reps + 1):  # the first run may take the system-turn snapshot
                groups = run(ids, refs, lookahead=int(ref["first_token"]))
                if rep:
                    timings.append(dict(rt.last_timing))
            med = {k: float(np.median([t[k] for t in timings])) for k in timings[0] if isinstance(timings[0][k], float)}
            logger.info(f"TIME {name} L={L} images={len(refs)}: {med}")
            pub, work = published_state(rt, kv, 0, L), working_state(rt, L)
            torch.save(
                {"published": pub, "working": work, "L": L}, os.path.join(os.path.dirname(a.out), f"{name}_state.pt")
            )
            r_export = compare(pub, work, f"{name} published vs working")
            r_ref = compare(pub, ref["state"], f"{name} published vs reference")
            mtp_ref = None
            mref_path = os.path.join(a.mtp_ref, f"{name}_mtp_ref.pt") if a.mtp_ref else ""
            if rt.mtp is not None and mref_path and os.path.exists(mref_path):
                mref = torch.load(mref_path, weights_only=False)
                assert mref["L"] == L and mref["lookahead"] == int(ref["first_token"]), (mref["L"], L)
                row = rt.num_model_layers - 1
                got = pub[row]["keys"][:, mref["positions"]].float()  # [kv heads, positions, hd], HF order
                mtp_ref = dict(positions=mref["positions"], all=_cmp(got, mref["k"].float()))
                mtp_ref["per_position"] = {
                    int(p): _cmp(got[:, j], mref["k"][:, j].float()) for j, p in enumerate(mref["positions"])
                }
                logger.info(f"MTPREF {name} row {row} K vs torch: {mtp_ref['all']}")
            results["names"][name] = dict(
                L=L,
                images=len(refs),
                timing=med,
                timing_reps=timings,
                ack_groups=groups,
                export_vs_working=r_export["worst"],
                published_vs_ref=r_ref["worst"],
                published_vs_ref_layers=r_ref["per_layer"],
                mtp_k_vs_torch=mtp_ref,
                mtp_export_vs_working=r_export["per_layer"].get(f"{rt.num_model_layers - 1}.keys") if rt.mtp else None,
            )
        results["stats"] = dict(rt.stats)
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1)
        logger.info(f"HARNESS DONE -> {a.out}")
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
