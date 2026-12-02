# sent through the control port (ssx.py) into the running server: the data port + the post-prefill extraction (ssport_live.py)
import sys

sys.modules.pop("ssport_live", None)
import ssport_live

ssport_live.install(type(M))
ssport_live.start_data_port()
m = M.m
print(
    "installed; U",
    m.U,
    "rows",
    m.rows,
    "cols",
    m.cols,
    "ring_rows",
    m.pool.ring_rows,
    "pool dtype",
    getattr(m.pool, "dtype", "?"),
    "B",
    M.B,
    "max_seq_len",
    M.max_seq_len,
    "live",
    sorted(M.slots.live),
    "flush_key_exports",
    hasattr(m, "flush_key_exports"),
)
