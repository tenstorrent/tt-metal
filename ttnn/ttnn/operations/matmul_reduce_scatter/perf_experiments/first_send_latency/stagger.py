# Variant: staggered multicast senders (A row y -> column y, W column x -> row (x+1) % gy) + the matching reader.
import pathlib, types, ttnn as _ttnn

pd.KERNEL_DIR = pathlib.Path(__file__).parent / "kernels_stagger"


class _Proxy(types.ModuleType):
    def __init__(self):
        super().__init__("ttnn_proxy")
        self._n = 0

    def __getattr__(self, k):
        return getattr(_ttnn, k)

    def McastFixedSenderConfig(self, sender_index=0, **kw):
        idx = self._n % 2  # create_mesh_program_descriptor builds A then W per chip
        self._n += 1
        return _ttnn.McastFixedSenderConfig(sender_index=idx, placement=_ttnn.McastSenderPlacement.Staggered)


if not isinstance(pd.ttnn, _Proxy):
    pd.ttnn = _Proxy()
print("[fsl] staggered senders, kernels", pd.KERNEL_DIR, flush=True)
