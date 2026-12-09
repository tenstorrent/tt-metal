"""Writes kernels_<v>/gen_typecast_writer.cpp from ltd_writer_template.cpp + ltd_writer_tile.inc (macro switches).
kernels_base/ is the op's kernels copied verbatim (honest baseline)."""
import shutil
from pathlib import Path

H = Path(__file__).resolve().parent
OP_K = H.parents[1] / "kernels"
VARIANTS = {
    "noep": dict(LTD_EP=0, LTD_PRE=0, LTD_STATE=0, LTD_POSTED=0),
    "pre": dict(LTD_EP=0, LTD_PRE=1, LTD_STATE=0, LTD_POSTED=0),
    "state": dict(LTD_EP=0, LTD_PRE=1, LTD_STATE=1, LTD_POSTED=0),
    "epstate": dict(LTD_EP=1, LTD_PRE=1, LTD_STATE=1, LTD_POSTED=0),
    "posted": dict(LTD_EP=0, LTD_PRE=1, LTD_STATE=1, LTD_POSTED=1),
    "wspan": dict(LTD_EP=0, LTD_PRE=0, LTD_STATE=0, LTD_POSTED=0, LTD_SPAN=1),
    "rwspan": dict(LTD_EP=0, LTD_PRE=0, LTD_STATE=0, LTD_POSTED=0, LTD_SPAN=1, LTD_RSPAN=1),
    "lean": dict(LTD_EP=0, LTD_PRE=0, LTD_STATE=0, LTD_POSTED=0, LTD_LASTNF=1),
    "nowrite": dict(LTD_EP=0, LTD_PRE=0, LTD_STATE=0, LTD_POSTED=0, LTD_NOWRITE=1),
}
DEFAULTS = dict(LTD_LASTNF=0, LTD_SPAN=0, LTD_RSPAN=0, LTD_NOWRITE=0)
tmpl = (H / "ltd_writer_template.cpp").read_text()
rtmpl = (H / "ltd_reader_template.cpp").read_text()
for v, d in VARIANTS.items():
    kd = H / f"kernels_{v}"
    kd.mkdir(exist_ok=True)
    for f in OP_K.iterdir():
        shutil.copy(f, kd / f.name)
    shutil.copy(H / "ltd_writer_tile.inc", kd / "ltd_writer_tile.inc")
    shutil.copy(H / "ltd_span.hpp", kd / "ltd_span.hpp")
    d = {**DEFAULTS, **d}
    head = "".join(f"#define {k} {val}\n" for k, val in d.items())
    (kd / "gen_typecast_writer.cpp").write_text(head + tmpl)
    (kd / "gen_typecast_reader.cpp").write_text(head + rtmpl)
    print(v, d)
