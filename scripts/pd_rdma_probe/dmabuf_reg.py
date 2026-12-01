# Register a tt-kmd TLB dma-buf with the RDMA NIC. Moves no data.
import ctypes, ctypes.util, fcntl, os, struct, sys

def IO(n): return (0xFA << 8) | n
ALLOCATE_TLB, FREE_TLB, CONFIGURE_TLB, EXPORT_TLB_DMABUF = IO(11), IO(12), IO(13), IO(16)
DEV = sys.argv[1] if len(sys.argv) > 1 else "/dev/tenstorrent/0"
NIC = sys.argv[2] if len(sys.argv) > 2 else "rocep201s0f0"
SIZE = 2 << 20

tt = os.open(DEV, os.O_RDWR)
buf = bytearray(struct.pack("<QQIIQQQ", SIZE, 0, 0, 0, 0, 0, 0))
fcntl.ioctl(tt, ALLOCATE_TLB, buf, True)
tlb_id = struct.unpack_from("<I", buf, 16)[0]
print("allocate_tlb ok id", tlb_id)
# DRAM tile at NOC0 (0,0), address 0. Configuration only; nothing is read or written.
cfg = bytearray(struct.pack("<IIQHHHHBBBBB3sII", tlb_id, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b"\0"*3, 0, 0) + b"\0"*8)
fcntl.ioctl(tt, CONFIGURE_TLB, cfg, True)
print("configure_tlb ok")
ex = bytearray(struct.pack("<IIIiQQ", 32, 0, tlb_id, -1, 0, 0))
try:
    fcntl.ioctl(tt, EXPORT_TLB_DMABUF, ex, True)
except OSError as e:
    print("EXPORT_TLB_DMABUF FAILED:", e); sys.exit(2)
dfd = struct.unpack_from("<i", ex, 12)[0]
print("export_tlb_dmabuf ok fd", dfd)

v = ctypes.CDLL(ctypes.util.find_library("ibverbs") or "libibverbs.so.1", use_errno=True)
v.ibv_get_device_list.restype = ctypes.POINTER(ctypes.c_void_p)
v.ibv_get_device_name.restype = ctypes.c_char_p; v.ibv_get_device_name.argtypes = [ctypes.c_void_p]
v.ibv_open_device.restype = ctypes.c_void_p; v.ibv_open_device.argtypes = [ctypes.c_void_p]
v.ibv_alloc_pd.restype = ctypes.c_void_p; v.ibv_alloc_pd.argtypes = [ctypes.c_void_p]
v.ibv_reg_dmabuf_mr.restype = ctypes.c_void_p
v.ibv_reg_dmabuf_mr.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
v.ibv_dereg_mr.argtypes = [ctypes.c_void_p]
n = ctypes.c_int(0); lst = v.ibv_get_device_list(ctypes.byref(n))
dev = next(lst[i] for i in range(n.value) if v.ibv_get_device_name(lst[i]).decode() == NIC)
ctx = v.ibv_open_device(dev); pd = v.ibv_alloc_pd(ctx)
print("ibv pd ok on", NIC)
for name, acc in [("LOCAL_WRITE|REMOTE_READ|REMOTE_WRITE", 1|2|4), ("REMOTE_READ", 4)]:
    mr = v.ibv_reg_dmabuf_mr(pd, 0, SIZE, 0, dfd, acc)
    if mr:
        print("ibv_reg_dmabuf_mr OK", name); v.ibv_dereg_mr(mr)
    else:
        e = ctypes.get_errno(); print("ibv_reg_dmabuf_mr FAILED", name, "errno", e, os.strerror(e))
os.close(dfd)
fcntl.ioctl(tt, FREE_TLB, bytearray(struct.pack("<I", tlb_id)), True)
os.close(tt)
print("cleanup ok")
