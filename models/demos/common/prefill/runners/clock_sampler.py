import shutil
import ctypes as ct, threading, time, subprocess, tempfile, os, json, sys
from pathlib import Path
import numpy as np,ttnn
clock=time.perf_counter_ns
class Monitor:
    def __init__(self,mesh):
        self.coord=mesh.worker_core_from_logical_core(ttnn.CoreCoord(0,0))
        path=next(p.split()[-1] for p in Path('/proc/self/maps').read_text().splitlines() if '/libtt_metal.so' in p or '/libtt_metal-' in p)
        self.lib=ct.CDLL(path)
        self.read=getattr(self.lib,'_ZN2tt8tt_metal8internal16noc_read_reg_u32Ejjjm')
        with tempfile.TemporaryDirectory() as tmp:
            so=tmp+'/sweep.so'
            subprocess.run([shutil.which('g++') or 'clang++','-std=c++17','-O3','-fPIC','-shared',str(Path(__file__).parent/'sweep.cpp'),'-o',so],check=True)
            self.native=ct.CDLL(so).sweep
        self.native.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_uint64,ct.c_int,ct.c_void_p]
        self.native.restype=ct.c_int
    def start(self,seconds,chips=16,parallel=2,period_ns=0):
        assert chips%parallel==0
        k=chips//parallel
        cap=int(seconds*(1300000 if not period_ns else k*1.5e9/period_ns))+10000
        self.arrays=[np.empty((cap,2),dtype=np.uint64) for i in range(parallel)]
        self.threads=[]
        self.stop=ct.c_uint32(0)
        deadline=clock()+int(seconds*1e9)
        def target(i):
            a=self.arrays[i]
            n=self.native(self.read,self.coord.x,self.coord.y,k*i,k,a.ctypes.data,len(a),deadline,period_ns,ct.byref(self.stop))
            self.arrays[i]=a[:n].reshape(-1,k,2)
        for i in range(parallel):
            thread=threading.Thread(target=target,args=(i,))
            thread.start()
            self.threads.append(thread)
    def finish(self):
        self.stop.value=1
        for th in self.threads:th.join()
        return {str(j):v for j,v in enumerate(z for a in self.arrays for z in a.transpose(1,0,2))}

import socket,zlib,base64

def post(mon,rank):
    samples=mon.finish()
    leg="drisc" if os.getenv("MOE_FLAT_DRISC_GU")=="1" else "ordinary"
    epoch=time.time_ns()-clock()
    first=max(int(a[0,0]) for a in samples.values())
    last=min(int(a[-1,0]) for a in samples.values())
    # Round to the host's millisecond boundary so timestamps are shared across ranks.
    base=(first+epoch)//1000000+1
    grid=np.arange(base,(last+epoch)//1000000,dtype=np.int64)*1000000-epoch
    clocks=[]
    gaps=[]
    for i,v in samples.items():
        keep=(v[:,1]>>32)<10000
        t=v[:,0][keep].astype(np.int64)
        c=v[:,1][keep].astype(np.uint32)
        gaps.append(int(np.median(np.diff(t))))
        values=np.r_[0,np.cumsum(np.diff(c),dtype=np.int64)]
        x=np.interp(grid,t,values)
        idx=t.searchsorted(grid).clip(1,len(t)-1)
        ok=(t[idx]-t[idx-1]<650000)&(grid>=t[0])&(grid<=t[-1])
        f=np.rint(np.diff(x)/1000)
        f[~(ok[:-1]&ok[1:]&(f>=780)&(f<=1370))]=0
        clocks.append(f.astype('<u2'))
    block=np.stack(clocks,axis=1)
    print('FINEINFO',leg,rank,socket.gethostname(),base,block.shape,gaps,flush=True)
    folder=Path(os.environ["FINE_DIR"])
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/f"{leg}-{rank}.npz",mhz=block,base=base,host=socket.gethostname(),gaps=gaps)
