# sign sway: shift of the top-left sign crop (x 0..640, y 0..224 of 1344x768) against frame 0, by phase correlation, in px
import subprocess, sys, numpy as np
def frames(p):
    raw=subprocess.run(["ffmpeg","-v","error","-i",p,"-vf","crop=640:224:0:0","-pix_fmt","gray","-f","rawvideo","-"],capture_output=True,check=True).stdout
    return np.frombuffer(raw,np.uint8).reshape(-1,224,640).astype(np.float32)
def shift(a,b):
    A=np.fft.rfft2(a-a.mean()); B=np.fft.rfft2(b-b.mean()); R=A*np.conj(B); R/=np.abs(R)+1e-6
    c=np.fft.irfft2(R,s=a.shape); y,x=np.unravel_index(np.argmax(c),c.shape)
    if y>a.shape[0]//2: y-=a.shape[0]
    if x>a.shape[1]//2: x-=a.shape[1]
    return x,y
for p in sys.argv[1:]:
    f=frames(p); n=len(f)
    sh=np.array([shift(f[i],f[0]) for i in range(0,n,4)])
    mag=np.hypot(sh[:,0],sh[:,1])
    step=np.hypot(*(np.diff(sh,axis=0).T))
    print("%-34s frames %d  max shift %.0f px  at 1s/4s/9s: %s  largest 4-frame step %.0f px" % (p.split("/")[-1], n, mag.max(), [tuple(int(v) for v in sh[min(k,len(sh)-1)]) for k in (6,24,54)], step.max()))
