"""Task 1769: makes drive1769.py from task 1741's job driver (tt-project/t1741/drive1741.py) by anchored inserts.

The clips are rendered exactly as task 1741's (same plan tokens, same noise); the inserts only read:
  - pm.lowres_handoff_rows: keeps the small pass's clean rows (stage b) and the learned upscaler's output (stage c);
  - pipeline._encode_keyframes: keeps the encoded start picture (stage a);
  - the decode wrapper keeps the clip's decode arguments.
After the last clip the kept rows are decoded with the pipeline's own _decode_video (no code in the tree), and of each
stage frames 0, 8, 24, 120 and the mean Y of every frame are written.

python mk1769.py <drive1741.py> <drive1769.py>
"""
import sys

src = open(sys.argv[1]).read()


def once(text, old, new):
    assert text.count(old) == 1, (text.count(old), old[:80])
    return text.replace(old, new)


FUNCS = '''
    def handoff(*args, **kw):
        up0 = kw.get("upscaler")
        try:
            stage["b_rows"] = args[0].detach().float().cpu().clone()  # the small pass's clean rows (stage b)
            stage["sigma"], stage["args"] = float(args[2]), tuple(args[3:10])
            stage["mode"] = str(args[10]) if len(args) > 10 else str(kw.get("mode"))
        except Exception as e:  # noqa: BLE001
            stage["error_b"] = repr(e)[:200]

        def up(latents, size):
            res = up0(latents, size)
            try:
                stage["c_rows"] = pm.patchify_video_latents(res.detach().float().cpu().clone(), args[7])  # stage c
            except Exception as e:  # noqa: BLE001
                stage["error_c"] = repr(e)[:200]
            return res

        if up0 is not None:
            kw["upscaler"] = up
        return handoff0(*args, **kw)

    def kfwrap(*args, **kw):
        res = kf0(*args, **kw)
        try:
            kfheld["rows"] = res.detach().float().cpu().clone()  # the encoded start picture's rows come first
        except Exception as e:  # noqa: BLE001
            kfheld["error"] = repr(e)[:200]
        return res

    def four(name, tag, v, extra):
        hh = (v.shape[1] * 2) // 3
        idx = [i for i in (0, 8, 24, 120) if i < v.shape[0]]
        folder = ROOT / "frames"
        np.save(folder / f"{name}.{tag}.f4.tmp.npy", v[idx])
        os.replace(folder / f"{name}.{tag}.f4.tmp.npy", folder / f"{name}.{tag}.f4.npy")
        info = {"clip": name, "stage": tag, "frames_shape": list(v.shape), "frames_dtype": str(v.dtype),
                "frames_sha256": hashlib.sha256(v.tobytes()).hexdigest(), "f4": idx,
                "ymean": [round(float(x), 3) for x in v[:, :hh, :].reshape(v.shape[0], -1).mean(axis=1)], **extra}  # fmt: skip
        _append("stages.jsonl", info)
        logger.info(f"A1741 stage {name} {tag}: frames {list(v.shape)}, mean Y of frame 0 {info['ymean'][0]}")
        return info

    def stage_decode(name, tag, rows_, n, h, w, what):
        t1 = time.perf_counter()
        v = decode0(pipeline._vae, rows_, n, h, w, 0)
        v = v.result() if hasattr(v, "result") else v
        v = np.ascontiguousarray(v.numpy() if hasattr(v, "numpy") else v)
        return four(name, tag, v, {"rows_shape": list(rows_.shape), "decode_args": [int(n), int(h), int(w), 0],
                                   "what": what, "decode_s": round(time.perf_counter() - t1, 3)})  # fmt: skip

    def after_clip(name, video):
        args = held.get("args") or ()
        rows_ = held.get("rows")
        four(name, "d", video, {"what": "the clip (after the full pass)", "decode_args": _plain(list(args[:4])),
                                "rows_shape": list(rows_.shape) if rows_ is not None else None})  # fmt: skip
        keep = {"name": name, "d_args": tuple(args[:4]), "d_len": int(rows_.shape[0]) if rows_ is not None else 0,
                "d_first": None, **{k: stage.get(k) for k in ("b_rows", "c_rows", "sigma", "args", "mode", "error_b", "error_c")}}  # fmt: skip
        for k in ("b_rows", "c_rows"):
            if keep[k] is not None:
                np.save(ROOT / "frames" / f"{name}.{k}.f16.npy", keep[k].numpy().astype(np.float16))
        _append("stages.jsonl", {"clip": name, "stage": "kept", "d_args": _plain(list(args[:4])), "d_len": keep["d_len"],
                                 "sigma": keep["sigma"], "handoff_args": _plain(list(keep["args"] or ())), "mode": keep["mode"],
                                 "b_shape": list(keep["b_rows"].shape) if keep["b_rows"] is not None else None,
                                 "c_shape": list(keep["c_rows"].shape) if keep["c_rows"] is not None else None,
                                 "error_b": keep["error_b"], "error_c": keep["error_c"]})  # fmt: skip
        if rows_ is not None and len(args) >= 4:
            n, cond = int(args[0]), int(args[3])
            per = (int(rows_.shape[0]) - cond) // n
            keep["per"], keep["d_first"] = per, rows_[cond : cond + per].detach().float().cpu().clone()
        pend.append(keep)

    def end_stages():
        import torch

        def go(need, label, fn):  # one stage row; a failure costs only that row
            if _STOP["why"] or _left() < need:
                _append("stages.jsonl", {"stage": label, "skipped": f"left {round(_left(), 1)} s, stop {_STOP['why']}"})
                return
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                _append("stages.jsonl", {"stage": label, "error": f"{type(e).__name__}: {e}"[:400]})
                logger.info(f"A1741 stage {label} failed: {e!r}"[:300])

        full = [k for k in pend if len(k["d_args"]) >= 4]
        for k in full:  # c: after the learned upscale, before the full pass's noise
            if k["c_rows"] is not None:
                n, h, w = (int(x) for x in k["d_args"][:3])
                go(35, f"{k['name']} c", lambda k=k, n=n, h=h, w=w: stage_decode(k["name"], "c", k["c_rows"], n, h, w, "after the learned upscale, clean"))  # fmt: skip
        if full:  # a: the encoded start picture in every latent slot
            k = full[0]
            n, h, w = (int(x) for x in k["d_args"][:3])
            per, kf = k.get("per"), kfheld.get("rows")

            def a_stage():
                src_, pic = "the keyframe encode of this job", kf[:per] if kf is not None else None
                assert pic is not None and pic.shape[0] == per, f"no keyframe rows: {kfheld.get('error')}, per {per}"
                cos = [round(float(torch.nn.functional.cosine_similarity(pic.flatten(), x["d_first"].flatten(), dim=0)), 4)
                       for x in full if x["d_first"] is not None]  # fmt: skip
                _append("stages.jsonl", {"stage": "a-check", "per": per, "keyframe_rows": list(kf.shape), "source": src_,
                                         "cosine_with_first_latent_of_d": cos, "picture_rows_mean": round(float(pic.mean()), 5),
                                         "picture_rows_std": round(float(pic.std()), 5)})  # fmt: skip
                np.save(ROOT / "frames" / "picture.a_rows.f16.npy", pic.numpy().astype(np.float16))
                stage_decode("em-ex4s-picture", "a", pic.repeat(n, 1), n, h, w, "the encoded start picture in every latent slot")  # fmt: skip

            go(35, "a", a_stage)
        for k in full:  # bb: the small pass's rows, bicubic in latent space to full size (no learned upscaler)
            if k["b_rows"] is not None and k["c_rows"] is not None and k["args"]:
                n, h, w = (int(x) for x in k["d_args"][:3])
                go(35, f"{k['name']} bb", lambda k=k, n=n, h=h, w=w: stage_decode(
                    k["name"], "bb", handoff0(k["b_rows"], torch.zeros_like(k["c_rows"]), 0.0, *k["args"], "bicubic"),
                    n, h, w, "after the small pass, bicubic in latent space to full size"))  # fmt: skip
        for k in full:  # b: the small pass's rows decoded at their own size (a new decode shape: last)
            if k["b_rows"] is not None and k["args"]:
                n, lh, lw = int(k["d_args"][0]), int(k["args"][5]), int(k["args"][6])
                go(80, f"{k['name']} b", lambda k=k, n=n, lh=lh, lw=lw: stage_decode(k["name"], "b", k["b_rows"], n, lh, lw, "after the small pass, decoded at its own size"))  # fmt: skip

'''

AFTER_KEPT = '''        if not c["warm"]:
            try:
                after_clip(name, video)
            except Exception as e:  # noqa: BLE001  the clip row stands without its stage rows
                _append("stages.jsonl", {"clip": name, "stage": "kept", "error": f"{type(e).__name__}: {e}"[:400]})
                logger.info(f"A1741 stage {name} kept failed: {e!r}"[:300])
'''

END = '''        if pend and not isinstance(sys.exc_info()[1], (KeyboardInterrupt, SystemExit)):
            try:
                end_stages()
            except Exception as e:  # noqa: BLE001
                _append("stages.jsonl", {"stage": "end", "error": f"{type(e).__name__}: {e}"[:400]})
'''

s = src
a = "    select0, before0 = pipeline._select_bucket, pipeline._before_step\n"
s = once(s, a, a + "    handoff0, kf0, stage, kfheld, pend = pm.lowres_handoff_rows, pipeline._encode_keyframes, {}, {}, []\n")
s = once(s, '        held["rows"] = rows\n', '        held["rows"], held["args"] = rows, args\n')
a = "    def render(c, first, first_of_shape):\n"
s = once(s, a, FUNCS.lstrip("\n") + a)
a = "        held.clear()\n"
s = once(s, a, a + "        stage.clear()\n")
a = "        return time.perf_counter() - t\n\n    pipeline._build_schedulers,"
s = once(s, a, AFTER_KEPT + a)
a = "    pipeline._select_bucket, pipeline._before_step = select, before\n"
s = once(s, a, a + "    pm.lowres_handoff_rows, pipeline._encode_keyframes = handoff, kfwrap\n")
a = "    finally:\n        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0\n"
s = once(s, a, "    finally:\n" + END + a[len("    finally:\n") :])
a = "        pipeline._select_bucket, pipeline._before_step = select0, before0\n"
s = once(s, a, a + "        pm.lowres_handoff_rows, pipeline._encode_keyframes = handoff0, kf0\n")
s = s.replace("1741", "1769")
open(sys.argv[2], "w").write(s)
print("wrote", sys.argv[2], len(s.splitlines()), "lines")
