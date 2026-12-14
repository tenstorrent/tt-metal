"""Task 1874: the controls of the ring attention op on block 0 of forward 1 (dense Flash, text case, fed input).

A pytest file. It loads task 1843's driver (read only), re-exports its test and wraps
ttnn.transformer.ring_joint_scaled_dot_product_attention. On the ring call of block 0 in forward 1 it saves Q/K/V as
passed to the op (after RMS norm and RoPE) and calls the op again on the same device tensors, twice per control.
The forced-legacy control runs first (the stop rule). On a build without the option only the other controls run.
Output: $T1843_OUT/ctl (q.pt k.pt v.pt, <control>.pt, ctl.json).
"""

import glob
import hashlib
import importlib.util
import json
import os
import struct
import sys
import time
import traceback
from pathlib import Path

import torch

import ttnn

_spec = importlib.util.spec_from_file_location("drive1843", "/mnt/raid/smarton/fasth3-t1843/bin1843/drive1843.py")
_drv = importlib.util.module_from_spec(_spec)
sys.modules["drive1843"] = _drv
_spec.loader.exec_module(_drv)
globals().update({k: v for k, v in vars(_drv).items() if not k.startswith("__")})  # its test and what it needs

C_OUT = Path(os.environ["T1843_OUT"]) / "ctl"
C_DEADLINE = float(os.environ.get("T1843_DEADLINE") or 0)
C_OP = "ring_joint_scaled_dot_product_attention"
C_ORIG = getattr(ttnn.transformer, C_OP)
C_STATE = {"done": False}
C_PC = (
    "compute_with_storage_grid_size",
    "sub_core_grids",
    "q_chunk_size",
    "k_chunk_size",
    "exp_approx_mode",
    "max_cores_per_head_batch",
    "k_splits",
    "matmul_math_fidelity",
    "segmented_accumulation",
    "min_blocked_pack_tiles",
)
C_CKC = ("math_fidelity", "math_approx_mode", "fp32_dest_acc_en", "packer_l1_acc", "dst_full_sync_en")


def c_box():
    clocks = []
    for f in sorted(glob.glob("/sys/class/tenstorrent/*/tt_aiclk")):
        try:
            clocks.append(int(Path(f).read_text().split()[0]))
        except Exception:  # noqa: BLE001
            pass
    return {
        "time": time.time(),
        "load1": float(Path("/proc/loadavg").read_text().split()[0]),
        "aiclk": {"chips": len(clocks), "min": min(clocks, default=None), "max": max(clocks, default=None)},
    }


def c_sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def c_sha(t):
    return hashlib.sha256(t.contiguous().flatten().view(torch.uint8).numpy()).hexdigest()


def c_read(x, L):
    # [rows, heads * head_dim]: heads in TP order, rows in ring order, the padded rows past the sequence cut
    return _drv._rd(x, "heads", L)[: L["seq"]].contiguous()


def c_pc(pc, **over):
    fields = {n: getattr(pc, n) for n in C_PC}
    fields.update(over)
    return ttnn.SDPAProgramConfig(**fields)


def c_ckc(mesh, ckc, **over):
    fields = {n: getattr(ckc, n) for n in C_CKC}
    fields.update(over)
    return ttnn.init_device_compute_kernel_config(mesh.arch(), **fields)


def c_write(facts):
    tmp = C_OUT / "ctl.json.new"
    tmp.write_text(json.dumps(facts, indent=1, default=str))
    tmp.replace(C_OUT / "ctl.json")


def c_controls(L, args, kw):
    C_OUT.mkdir(parents=True, exist_ok=True)
    mesh, pc, ckc = kw["mesh_device"], kw["program_config"], kw["compute_kernel_config"]
    has = hasattr(pc, "force_legacy_compute")
    home = os.environ.get("TT_METAL_HOME", "")
    q = kw["input_tensor_q"]
    head_dim = int(q.shape[-1])
    scale = kw.get("scale")
    scale_used = float(scale) if scale is not None else 1.0 / (head_dim**0.5)
    facts = {
        "ok": False,
        "option_in_build": has,
        "start": c_box(),
        "tree_commit": os.environ.get("T1843_SHA"),
        "build": home,
        "libs": {
            name: c_sha_file(path)
            for name, path in (
                ("_ttnn.so", getattr(getattr(ttnn, "_ttnn", None), "__file__", "") or ""),
                ("_ttnncpp.so", f"{home}/build_Release/lib/_ttnncpp.so"),
            )
            if os.path.exists(path)
        },
        "op": C_OP,
        "kw": _drv._kw_facts(kw),
        "program_config": repr(pc),
        "compute_kernel_config": {n: str(getattr(ckc, n)) for n in C_CKC},
        "scale_kw": None if scale is None else float(scale),
        "scale_used": scale_used,
        "scale_bits_f32": struct.pack(">f", scale_used).hex(),
        "rows": {
            "seq": L["seq"],
            "video": L.get("v"),
            "audio": L.get("a"),
            "condition": L.get("l"),
            "padded": int(q.shape[2]) * int(tuple(mesh.shape)[L["sp_axis"]]),
            "per_device": int(q.shape[2]),
        },
        "heads": {
            "per_device": int(q.shape[1]),
            "tp_devices": int(tuple(mesh.shape)[L["tp_axis"]]),
            "map": "global head = TP index * heads per device + local head; columns [head * head_dim, +head_dim)",
        },
        "ring": {
            "sp_axis": L["sp_axis"],
            "tp_axis": L["tp_axis"],
            "mesh": str(tuple(mesh.shape)),
            "map": "global row = ring index * rows per device + local row",
        },
        "inputs": {},
        "controls": [],
    }
    try:
        ln = kw.get("logical_n")
        facts["logical_n"] = (
            ttnn.to_torch(ttnn.get_device_tensors(ln)[0]).flatten().tolist() if isinstance(ln, ttnn.Tensor) else ln
        )
    except Exception as exc:  # noqa: BLE001
        facts["logical_n"] = f"not read: {type(exc).__name__}: {str(exc)[:200]}"
    for name in ("q", "k", "v"):
        x = kw[f"input_tensor_{name}"]
        t = c_read(x, L)
        torch.save(t, C_OUT / f"{name}.pt")
        facts["inputs"][name] = {
            "shape": list(t.shape),
            "dtype": str(t.dtype),
            "sha256": c_sha(t),
            "dev_shape": list(x.shape),
            "dev_dtype": str(x.dtype),
        }
        del t
    c_write(facts)

    skip_file = C_OUT.parent / "skip.txt"  # control names a rerun leaves out (after a control that ended the job)
    skip = set(skip_file.read_text().split()) if skip_file.exists() else set()
    facts["skip"] = sorted(skip)

    def run(name, pc2, ckc2):
        rec = {
            "name": name,
            "program_config": repr(pc2),
            "compute_kernel_config": {n: str(getattr(ckc2, n)) for n in C_CKC},
            "runs": [],
        }
        facts["controls"].append(rec)
        if name in skip:
            rec["skipped"] = "skip.txt"
            c_write(facts)
            return False
        rec["started"] = time.time()
        c_write(facts)
        first = None
        for rep in (1, 2):
            if C_DEADLINE and time.time() > C_DEADLINE - 60:
                rec["skipped"] = f"deadline before run {rep}"
                break
            n0 = mesh.num_program_cache_entries()
            try:
                out = C_ORIG(*args, **{**kw, "program_config": pc2, "compute_kernel_config": ckc2})
            except Exception as exc:  # noqa: BLE001
                rec["error"] = f"{type(exc).__name__}: {str(exc)[:4000]}"
                break
            t = c_read(out[0], L)
            for o in out:
                if isinstance(o, ttnn.Tensor):
                    ttnn.deallocate(o)
            r = {"rep": rep, "cache_entries": [n0, mesh.num_program_cache_entries()], "sha256": c_sha(t)}
            if first is None:
                first = t
                torch.save(t, C_OUT / f"{name}.pt")
            else:
                r["bit_equal_to_run_1"] = bool(torch.equal(first.view(torch.int16), t.view(torch.int16)))
                if not r["bit_equal_to_run_1"]:
                    d = (first.float() - t.float()).abs()
                    r["differing"] = int((d != 0).sum())
                    r["max_abs_diff"] = float(d.max())
                    torch.save(t, C_OUT / f"{name}.run2.pt")
            rec["runs"].append(r)
        c_write(facts)
        return "error" not in rec

    hifi4 = ttnn.MathFidelity.HiFi4
    legacy = dict(matmul_math_fidelity=None, min_blocked_pack_tiles=None)  # streaming-only settings
    if (C_OUT.parent / "k2x").exists():
        # Update of 03:59 PST 12-14: only the streaming bf16 call and the forced legacy path at twice the model's k
        # chunk. `orig` runs first as the anchor: its hash must equal the earlier job's.
        chunks = dict(k_chunk_size=pc.k_chunk_size * 2)
        facts["only"] = "k2x"
        run("orig", pc, ckc)
        run("stream_bf16_k2x", c_pc(pc, **chunks), ckc)
        if has:
            run("legacy_bf16_k2x", c_pc(pc, force_legacy_compute=True, **legacy, **chunks), ckc)
        facts["end"] = c_box()
        facts["ok"] = True
        c_write(facts)
        return
    if (C_OUT.parent / "seg").exists():
        # The tree's own option against one bf16 running sum over a long prefix, segmented_accumulation, off and on at
        # the same chunks. It needs one Q chunk per core: q chunk 608 gives 98 Q chunks on 110 cores, and L1 then
        # leaves k chunk 64 (k chunk 32 if the option's program does not fit). The forced legacy path beside them.
        facts["only"] = "seg"
        run("orig", pc, ckc)
        for k_chunk in (64, 32):
            chunks = dict(q_chunk_size=608, k_chunk_size=k_chunk)
            tag = f"q608_k{k_chunk}"
            run(f"stream_bf16_{tag}", c_pc(pc, **chunks), ckc)
            fits = run(f"stream_bf16_{tag}_seg", c_pc(pc, segmented_accumulation=True, **chunks), ckc)
            if has:
                run(f"legacy_bf16_{tag}", c_pc(pc, force_legacy_compute=True, **legacy, **chunks), ckc)
            if fits:
                break
        facts["end"] = c_box()
        facts["ok"] = True
        c_write(facts)
        return
    if (C_OUT.parent / "qladder").exists():
        # Job 159: k chunk 1024 does not fit L1 at the model's q chunk. The same two paths at three k chunks with half
        # the q chunk, and with a quarter if 1024 still does not fit there, so the k chunk has a third point.
        facts["only"] = "qladder"
        run("orig", pc, ckc)

        def ladder(q_chunk):
            fits = True
            for k_chunk in (pc.k_chunk_size * 2, pc.k_chunk_size, pc.k_chunk_size // 2):
                chunks = dict(q_chunk_size=q_chunk, k_chunk_size=k_chunk)
                fits &= run(f"stream_bf16_q{q_chunk}_k{k_chunk}", c_pc(pc, **chunks), ckc)
                if has:
                    forced = c_pc(pc, force_legacy_compute=True, **legacy, **chunks)
                    fits &= run(f"legacy_bf16_q{q_chunk}_k{k_chunk}", forced, ckc)
            return fits

        if not ladder(pc.q_chunk_size // 2):
            ladder(pc.q_chunk_size // 4)
        facts["end"] = c_box()
        facts["ok"] = True
        c_write(facts)
        return
    if has:
        facts["stop_rule_fits"] = run("legacy_bf16", c_pc(pc, force_legacy_compute=True, **legacy), ckc)
    run("orig", pc, ckc)
    run("stream_bf16", c_pc(pc), ckc)
    run("legacy_fp32", c_pc(pc, **legacy), c_ckc(mesh, ckc, fp32_dest_acc_en=True))
    if ckc.math_fidelity != hifi4:
        run("stream_bf16_hifi4", c_pc(pc), c_ckc(mesh, ckc, math_fidelity=hifi4))
        if has and facts["stop_rule_fits"]:
            run(
                "legacy_bf16_hifi4",
                c_pc(pc, force_legacy_compute=True, **legacy),
                c_ckc(mesh, ckc, math_fidelity=hifi4),
            )
        run("legacy_fp32_hifi4", c_pc(pc, **legacy), c_ckc(mesh, ckc, math_fidelity=hifi4, fp32_dest_acc_en=True))

    # Job 151: the fp32 legacy program does not fit L1 at the model's chunks (1712128 B of 1572864 B). The same
    # three at half the k chunk, and at half of both chunks if fp32 still does not fit, so fp32 has matched twins.
    def trio(tag, **chunks):
        fits = True
        for fid_tag, fid in (("", {}), ("_hifi4", {"math_fidelity": hifi4})):
            if fid and ckc.math_fidelity == hifi4:
                continue
            bf16 = c_ckc(mesh, ckc, **fid) if fid else ckc
            run(f"stream_bf16_{tag}{fid_tag}", c_pc(pc, **chunks), bf16)
            if has and facts["stop_rule_fits"]:
                run(f"legacy_bf16_{tag}{fid_tag}", c_pc(pc, force_legacy_compute=True, **legacy, **chunks), bf16)
            fits &= run(
                f"legacy_fp32_{tag}{fid_tag}",
                c_pc(pc, **legacy, **chunks),
                c_ckc(mesh, ckc, fp32_dest_acc_en=True, **fid),
            )
        return fits

    if not trio("khalf", k_chunk_size=pc.k_chunk_size // 2):
        trio("qkhalf", q_chunk_size=pc.q_chunk_size // 2, k_chunk_size=pc.k_chunk_size // 2)
    facts["end"] = c_box()
    facts["ok"] = True
    c_write(facts)


def c_wrapper(*args, **kw):
    L = _drv.G.get("live")
    try:
        mine = not C_STATE["done"] and L is not None and L.get("in_block") == 0 and L["fwd"]["n"] == 1
    except Exception:  # noqa: BLE001
        mine = False
    if mine:
        C_STATE["done"] = True
        try:
            c_controls(L, args, kw)
        except Exception:  # noqa: BLE001
            C_OUT.mkdir(parents=True, exist_ok=True)
            (C_OUT / "error.txt").write_text(traceback.format_exc())
    return C_ORIG(*args, **kw)


setattr(ttnn.transformer, C_OP, c_wrapper)
