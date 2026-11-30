# Fuse a peft-style LoRA (lora_A/lora_B, no alpha tensors -> scale = strength) into a safetensors
# checkpoint, streaming one tensor at a time. Output keeps the base header order and dtypes.
# usage: fuse.py BASE LORA STRENGTH OUT
import json, struct, sys, re, hashlib, os, torch
torch.set_num_threads(1)  # one thread: same CPU + same torch build give the same bytes on blx04 and F3
from safetensors import safe_open
base, lora, strength, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
with open(base, 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]; hdr = json.loads(f.read(n))
meta = hdr.pop('__metadata__', None)
L = safe_open(lora, 'pt'); pairs = {}
for k in L.keys():
    m = re.match(r'diffusion_model\.(.*)\.lora_([AB])\.weight$', k)
    pairs.setdefault(m.group(1) + '.weight', {})[m.group(2)] = k
names = sorted(hdr, key=lambda k: hdr[k]['data_offsets'][0])
assert set(pairs) <= set(names), set(pairs) - set(names)
newh = {} if meta is None else {'__metadata__': dict(meta, mystic_lora=os.path.basename(lora), mystic_strength=str(strength))}
if meta is None: newh['__metadata__'] = {'mystic_lora': os.path.basename(lora), 'mystic_strength': str(strength)}
off = 0
for k in names:
    s, e = hdr[k]['data_offsets']; newh[k] = dict(hdr[k], data_offsets=[off, off + e - s]); off += e - s
hb = json.dumps(newh, separators=(',', ':')).encode(); hb += b' ' * (-len(hb) % 8)
B = safe_open(base, 'pt'); h = hashlib.sha256(); fused = 0
tmp = out + '.tmp'
with open(tmp, 'wb') as o:
    for chunk in (struct.pack('<Q', len(hb)), hb):
        o.write(chunk); h.update(chunk)
    for k in names:
        t = B.get_tensor(k)
        if k in pairs:
            a = L.get_tensor(pairs[k]['A']).float(); b = L.get_tensor(pairs[k]['B']).float()
            t = (t.float() + strength * (b @ a)).to(t.dtype); fused += 1
        buf = t.contiguous().view(torch.uint8).numpy().tobytes()
        o.write(buf); h.update(buf)
os.replace(tmp, out)
print(json.dumps({'out': out, 'sha256': h.hexdigest(), 'fused': fused, 'strength': strength, 'bytes': os.path.getsize(out)}))
