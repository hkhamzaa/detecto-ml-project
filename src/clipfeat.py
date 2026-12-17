import os, time, importlib
import numpy as np, pandas as pd, torch, clip
from PIL import Image
import weapfeat as wf

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT_E, OUT_Z = '/kaggle/working/clip_emb.csv', '/kaggle/working/clip_zs.csv'
ZS = {
    'normal': 'a CCTV image of people walking normally',
    'empty': 'a CCTV image of an empty street',
    'fight': 'a CCTV image of people fighting',
    'gun': 'a CCTV image of a person holding a gun',
    'knife': 'a CCTV image of a person holding a knife',
    'robbery': 'a CCTV image of an armed robbery',
}
net, prep = clip.load('ViT-L/14', device=dev)
net.eval()
with torch.no_grad():
    tk = clip.tokenize(list(ZS.values())).to(dev)
    tf = net.encode_text(tk).float()
    tf = tf / tf.norm(dim=-1, keepdim=True)

m = pd.read_csv('/kaggle/working/manifest.csv')
done = set(pd.read_csv(OUT_E).clip_path) if os.path.exists(OUT_E) else set()
t0, k = time.time(), 0
for r in m.itertuples():
    if r.clip_path in done:
        continue
    frs = wf.read_even(r.clip_path, 16)
    x = torch.stack([prep(Image.fromarray(f[:, :, ::-1])) for f in frs]).to(dev)
    with torch.no_grad():
        im = net.encode_image(x).float()
    im = im / im.norm(dim=-1, keepdim=True)
    pz = (100 * im @ tf.T).softmax(-1).cpu().numpy()
    emb = im.mean(0).cpu().numpy()
    base = dict(clip_path=r.clip_path, label3=r.label3, label_bin=r.label_bin, split=r.split, t_duration_s=r.duration_s)
    e = dict(base); e.update({'f_c%d' % i: float(v) for i, v in enumerate(emb)})
    z = dict(base)
    for j, nm in enumerate(ZS):
        z['f_z_%s_mean' % nm] = float(pz[:, j].mean())
        z['f_z_%s_max' % nm] = float(pz[:, j].max())
    for f_, d_ in [(OUT_E, e), (OUT_Z, z)]:
        pd.DataFrame([d_]).to_csv(f_, mode='a', header=not os.path.exists(f_), index=False)
    k += 1
    if k % 60 == 0:
        print(k, 'clips', round((time.time() - t0) / k, 2), 's/clip', flush=True)
print('clip done', k, 'clips in', round(time.time() - t0, 1), 's')
z = pd.read_csv(OUT_Z)
print(z.groupby('label3')[[c for c in z.columns if c.endswith('_mean')]].mean().round(3).to_string())
