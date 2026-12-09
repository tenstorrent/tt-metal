"""rm_faster_movers: in-process patch of the op's descriptor module (kernel dir, defines, knobs, mailbox CB)."""
import os
from pathlib import Path

from ttnn.operations.gen_typecast import gen_typecast_program_descriptor as _pd

_HERE = Path(__file__).resolve().parent
if os.environ.get("RMF_GRAD", "0") == "1":
    # the clean graduation candidate: graduate/kernels + graduate/gen_typecast_program_descriptor.py's builders
    import importlib.util as _ilu

    _gs = _ilu.spec_from_file_location("rmf_grad_pd", _HERE / "graduate" / "gen_typecast_program_descriptor.py")
    _g = _ilu.module_from_spec(_gs)
    _gs.loader.exec_module(_g)
    _g.KERNEL_DIR = _HERE / "graduate" / "kernels"
    _pd.create_program_descriptor = _g.create_program_descriptor
    import importlib as _il

    _opm = _il.import_module("ttnn.operations.gen_typecast.gen_typecast")  # the module (the package attr is the function)

    _opm.create_program_descriptor = _g.create_program_descriptor
    _opm._PROGRAM_CACHE.clear()
    _pd = _g
elif os.environ.get("RMF_OP", "0") != "1":
    _pd.KERNEL_DIR = _HERE / "kernels"
_orig_defines = _pd._defines


def _defines():
    d = list(_orig_defines())
    for a in os.environ.get("RMF_DEFS", "").split(","):
        a = a.strip()
        if a:
            k, _, v = a.partition("=")
            d.append(("RMF_" + k.upper(), v or "1"))
    return d


_pd._defines = _defines
if os.environ.get("RMF_DEPTH"):
    _pd.STAGING_DEPTH = int(os.environ["RMF_DEPTH"])
if os.environ.get("RMF_BUFDEPTH"):
    _pd.BUFFER_DEPTH = int(os.environ["RMF_BUFDEPTH"])
if os.environ.get("RMF_BLOCK"):
    _pd.RM_BLOCK_TILES = int(os.environ["RMF_BLOCK"])
# RMF_PCOMPACT=P: parallel compaction over NCRISC + P-1 TRISCs. Adds the mailbox CB (id 8) to the R2 program and the
# row geometry defines to its compute kernel (ttnn proxy inside the descriptor module only).
_PC = os.environ.get("RMF_PCOMPACT")
_PE = os.environ.get("RMF_PEXPAND")
if _PC or _PE:
    import ttnn as _ttnn

    class _Proxy:
        def __init__(self):
            self._rm = None
            self._wm = None

        def __getattr__(self, name):
            return getattr(_ttnn, name)

        def KernelDescriptor(self, **kw):
            src = str(kw.get("kernel_source", ""))
            ct = list(kw.get("compile_time_args", []))
            if src.endswith("gen_typecast_reader.cpp"):
                self._rm = (ct[9], ct[2]) if ct[6] == 1 else None
            if src.endswith("gen_typecast_writer.cpp"):
                self._wm = (ct[6], ct[2]) if ct[3] == 1 else None
            if self._rm is not None:
                defs = list(kw.get("defines", []))
                defs += [("RMF_CB_MB", "8"), ("RMF_CB_GO", "9"), ("RMF_CB_DONE0", "10")]
                defs += [("RMF_CB_GO2", "13"), ("RMF_CB_DONE2_0", "14")]
                if _PC:
                    defs.append(("RMF_PCOMPACT", _PC))
                if _PE:
                    defs.append(("RMF_PEXPAND", _PE))
                if src.endswith("gen_typecast_compute.cpp"):
                    defs += [("RMF_ROW", str(self._rm[0])), ("RMF_SLOT", str(self._rm[1]))]
                    defs += [("RMF_OROW", str(self._wm[0])), ("RMF_OSLOT", str(self._wm[1]))]
                kw["defines"] = defs
            return _ttnn.KernelDescriptor(**kw)

        def ProgramDescriptor(self, kernels, semaphores, cbs):
            if self._rm is not None:
                cbs = list(cbs) + [
                    _ttnn.CBDescriptor(
                        total_size=64,
                        core_ranges=cbs[0].core_ranges,
                        format_descriptors=[
                            _ttnn.CBFormatDescriptor(buffer_index=8, data_format=_ttnn.uint32, page_size=64)
                        ],
                    )
                ]
            self._rm = None
            self._wm = None
            return _ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)

    _pd.ttnn = _Proxy()

print(
    f"RMF KERNEL_DIR={_pd.KERNEL_DIR} DEFS={_defines()} STAGING_DEPTH={_pd.STAGING_DEPTH} RM_BLOCK_TILES={_pd.RM_BLOCK_TILES}"
)
