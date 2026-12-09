#!/usr/bin/env python3
"""rows2b1588.py (task #1588): the rows of the device check of an ltx-rt tip on yyz2-d30u08, from the clip records of
drive_flash1588.py. Usage: rows2b1588.py <tip, 12 hex> <blx04 twin record> <first + last record> <text record>...

It prints one JSON row per record, one split line per clip and, last, the progress line
`ROWS tip <tip>: first + last bytes equal yes/no; text call <s> = <n> x <s> forwards + decode <s> + rest <s>; load <n>`.
The twin gives bytes only: seconds read on this box are never set beside blx04's rows. A text row counts when it is
warm (not a warm-up clip, not the first of its kind in its process) and its 1-minute host load was 16 or less.
Exit 0: bytes equal and two text rows count; 3: bytes differ; 4: fewer than two text rows count (take them again)."""
import json
import sys

KEYS = ("noise_sha256", "latent_sha256", "frames_sha256", "audio_sha256")
LOAD_MAX = 16.0


def split(r):
    """call = n x forward + decode + rest; rest = encode + set-up before the first forward + audio + other."""
    t, m, call = r["step_t"], r["marks"], r["call_s"]
    n = len(t)
    fwd = (t[-1] - t[0]) / (n - 1)
    decode = m["vae:end"] - m["vae:start"]
    rest = call - n * fwd - decode
    encode = m["encoder:end"] - m["encoder:start"]
    setup = t[0] - m["denoising:start"] - fwd
    audio = m["audio:end"] - m["audio:start"]
    return {"call_s": round(call, 3), "forwards": n, "forward_s": round(fwd, 3), "decode_s": round(decode, 3),
            "rest_s": round(rest, 3), "encode_s": round(encode, 3), "setup_s": round(setup, 3),
            "audio_s": round(audio, 3), "other_s": round(rest - encode - setup - audio, 3)}


def load1(r):
    host = r.get("host") if isinstance(r.get("host"), dict) else {}
    v = host.get("load1", r.get("load1"))
    return None if v is None else round(float(v), 1)


def short(v):
    return {k: str(x)[:16] for k, x in v.items()} if isinstance(v, dict) else str(v)[:16]


def line(name, r, s):
    path = ",".join("own" if x is None else str(x) for x in r.get("decoder_fidelity") or ["not recorded"])
    return (f"{name}: call {s['call_s']:.3f} = {s['forwards']} x {s['forward_s']:.3f} forwards + decode "
            f"{s['decode_s']:.3f} + rest {s['rest_s']:.3f} (encode {s['encode_s']:.3f} + set-up {s['setup_s']:.3f} + "
            f"audio {s['audio_s']:.3f} + other {s['other_s']:.3f}); load {load1(r)}; decoder path {path}; bucket "
            f"{r.get('bucket')}; export {r.get('export_s')} s, outside the call; job {r.get('job')}")


def main():
    tip, twin_p, fl_p, text_ps = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    twin, fl = json.load(open(twin_p)), json.load(open(fl_p))
    print(json.dumps({"record": twin_p, "role": "blx04 twin, bytes only", **{k: short(twin.get(k)) for k in KEYS}}))
    equal = {k: fl.get(k) == twin.get(k) for k in KEYS}
    s = split(fl)
    print(json.dumps({"record": fl_p, "role": "first + last", "tree": str(fl.get("tree", ""))[:12], "load1": load1(fl),
                      "decoder_fidelity": fl.get("decoder_fidelity"), "frames_shape": fl.get("frames_shape"), **s,
                      **{k: short(fl.get(k)) for k in KEYS}, "equal_to_twin": equal}))
    print(line("first + last " + fl_p.rsplit("/", 1)[-1], fl, s))
    good, every = [], []
    for p in text_ps:
        r = json.load(open(p))
        s = split(r)
        warm = not (r.get("warm_up_clip") or r.get("first_of_kind_in_process"))
        counts = warm and load1(r) is not None and float(load1(r)) <= LOAD_MAX
        print(json.dumps({"record": p, "role": "text", "tree": str(r.get("tree", ""))[:12], "load1": load1(r),
                          "warm": warm, "counts": counts, "decoder_fidelity": r.get("decoder_fidelity"),
                          "frames_shape": r.get("frames_shape"), "latent_sha256": str(r.get("latent_sha256"))[:16],
                          "frames_sha256": str(r.get("frames_sha256"))[:16], **s}))
        print(line("text " + p.rsplit("/", 1)[-1], r, s) + ("" if counts else "; NO ROW (load over 16 or not warm)"))
        every.append((r, s))
        if counts:
            good.append((r, s))
    rows = good[-2:] if good else every[-2:]
    yes = "yes" if all(equal.values()) else "no (" + ", ".join(k for k, v in equal.items() if not v) + " differ)"
    if rows:
        mean = lambda k: sum(s[k] for _, s in rows) / len(rows)  # noqa: E731
        text = (f"text call {mean('call_s'):.2f} = {rows[0][1]['forwards']} x {mean('forward_s'):.3f} forwards + decode "
                f"{mean('decode_s'):.2f} + rest {mean('rest_s'):.2f}; load "
                f"{max(float(load1(r) or 0) for r, _ in rows):.1f}; mean of {len(rows)} rows, calls "
                + ", ".join(f"{s['call_s']:.3f}" for _, s in rows)
                + ("" if len(good) >= 2 else f"; only {len(good)} of them at a load of 16 or less"))
    else:
        text = "no text row"
    print(f"ROWS tip {tip}: first + last bytes equal {yes}; {text}")
    sys.exit(3 if not all(equal.values()) else 0 if len(good) >= 2 else 4)


if __name__ == "__main__":
    main()
