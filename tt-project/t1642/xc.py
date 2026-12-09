# check of sway.py: plain (not phase-normalised) cross-correlation of the gradient magnitude of the sign crop against frame 0
import sys, numpy as np
src=open('/home/smarton/fasth3/tt-metal/tt-project/t1623/sway.py').read().split('for p in sys.argv[1:]:')[0]
exec(src)
def g(a):
    gy,gx=np.gradient(a); m=np.hypot(gx,gy); return m-m.mean()
def xc(a,b):
    A=np.fft.rfft2(g(a)); B=np.fft.rfft2(g(b)); c=np.fft.irfft2(A*np.conj(B),s=a.shape)
    y,x=np.unravel_index(np.argmax(c),c.shape)
    if y>a.shape[0]//2: y-=a.shape[0]
    if x>a.shape[1]//2: x-=a.shape[1]
    return int(x),int(y)
for p in sys.argv[1:]:
    f=frames(p); sh=[xc(f[i],f[0]) for i in range(0,len(f),4)]
    mag=[float(np.hypot(*s)) for s in sh]
    print('%-32s max %.0f px; frames 60/120/180/240: %s' % (p.split('/')[-1], max(mag), [sh[k] for k in (15,30,45,60)]))
