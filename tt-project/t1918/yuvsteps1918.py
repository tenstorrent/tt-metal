import sys, numpy as np
W,H=1344,768; FB=W*H*3//2
def g(buf):
    y=np.frombuffer(buf,dtype=np.uint8)[:W*H].reshape(H,W).astype(np.float32)
    return y.reshape(192,4,336,4).mean(axis=(1,3))
for p in sys.argv[1:]:
    f=open(p,'rb'); fr=[g(f.read(FB)) for _ in range(41)]
    st=[float(np.abs(fr[n]-fr[n-1]).mean()) for n in range(1,41)]
    print(p.split('/')[-2], 'max step %.2f at %d'%(max(st), st.index(max(st))+1), 'd22 %.2f d40 %.2f'%(np.abs(fr[0]-fr[22]).mean(), np.abs(fr[0]-fr[40]).mean()), 'steps', ' '.join('%.1f'%s for s in st))
