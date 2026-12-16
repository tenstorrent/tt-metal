"""Task 1985: check the delivered wavs against the arms (.npy). python3 chk1985.py"""
import wave, glob, os
import numpy as np
D = '/home/smarton/fasth3/private/audio-candidate-fix'; A = '/home/smarton/fasth3/data/t1985/arms'
n = 0
for f in sorted(glob.glob(D + '/*.wav')):
    with wave.open(f) as w:
        fs, ch, nf, sw = w.getframerate(), w.getnchannels(), w.getnframes(), w.getsampwidth()
        x = np.frombuffer(w.readframes(nf), '<i2').reshape(-1, ch).T / 32768.0
    b = os.path.basename(f)[:-4]; n += 1
    if '__then__' in b:
        ok = fs == 32000 and ch == 2 and nf == 2 * 324000 + int(0.7 * fs)
        gap = np.abs(x[:, 324000:324000 + int(0.7 * fs)]).max()
        print('pair', b, 'ok' if ok and gap == 0 else 'BAD', nf, 'peak %.2f dBFS' % (20 * np.log10(np.abs(x).max())))
    else:
        clip, arm = b.split('__'); y = np.load(f'{A}/{clip}--{arm}.npy')
        err = np.abs(x - np.clip(y, -1, 1)).max()
        m = (x[0] + x[1]) / 2; s = (x[0] - x[1]) / 2
        print('single', b, 'ok' if fs == 32000 and ch == 2 and nf == 324000 and err < 2 / 32768 else 'BAD', 'max diff to arm %.1e' % err, 'side/mid whole %.1f dB' % (10 * np.log10((s ** 2).sum() / (m ** 2).sum() + 1e-20)))
print(n, 'wavs')
