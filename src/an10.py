import os, time, glob, pickle, importlib
import numpy as np, pandas as pd, torch
from sklearn.base import clone
import baselines as b, finalexp as fx, zoo_tab as zt
importlib.reload(fx)
W = fx.W; OUT = os.path.join(W, 'results_final'); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
m = pd.read_csv(os.path.join(W, 'manifest.csv'))
paths = m.clip_path.sample(20, random_state=1).tolist()
rows = []

import posefeat, weapfeat as wf, clip
from PIL import Image
from torchvision.models.video import r3d_18, R3D_18_Weights
det = posefeat.make_detector()
t0 = time.time()
for p in paths:
    posefeat.extract_clip(p, det)
rows.append(dict(stage='pose + flow features (YOLOv8n-pose, 30 frames)', sec_per_clip=(time.time() - t0) / len(paths)))

net, prep = clip.load('ViT-L/14', device=dev); net.eval()
t0 = time.time()
for p in paths:
    frs = wf.read_even(p, 16)
    x = torch.stack([prep(Image.fromarray(f[:, :, ::-1])) for f in frs]).to(dev)
    with torch.no_grad():
        net.encode_image(x)
if dev == 'cuda': torch.cuda.synchronize()
rows.append(dict(stage='CLIP ViT-L/14 image features (16 frames)', sec_per_clip=(time.time() - t0) / len(paths)))
del net; torch.cuda.empty_cache()

r3 = r3d_18(weights=R3D_18_Weights.KINETICS400_V1).eval().to(dev)
x = torch.randn(1, 3, 16, 112, 112, device=dev)
with torch.no_grad():
    for _ in range(3): r3(x)
    if dev == 'cuda': torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(20): r3(x)
    if dev == 'cuda': torch.cuda.synchronize()
rows.append(dict(stage='R3D-18 forward pass only (16x112x112)', sec_per_clip=(time.time() - t0) / 20))

big, cols = zt.table()
tr = big[big.split == 'train']; y = (tr.label3 > 0).values.astype(int)
for fs, mn in [('pose', 'forest'), ('clip', 'logreg'), ('clip', 'svm_lin'), ('r3d', 'logreg')]:
    est = clone(zt.zoo()[mn][0]).fit(tr[cols[fs]].values, y)
    X1 = tr[cols[fs]].values[:1]
    t0 = time.time()
    for _ in range(200): est.predict_proba(X1)
    rows.append(dict(stage='classifier %s on %s' % (mn, fs), sec_per_clip=(time.time() - t0) / 200, size_kb=len(pickle.dumps(est)) / 1024))
for f in ['yolov8n-pose.pt', 'yolov8s-worldv2.pt', 'yolov8l-worldv2.pt', 'r3d18_ft.pt']:
    p = os.path.join(W, f)
    if os.path.exists(p):
        rows.append(dict(stage='weights file ' + f, size_kb=os.path.getsize(p) / 1024))
cp = glob.glob(os.path.expanduser('~/.cache/clip/ViT-L-14.pt'))
if cp: rows.append(dict(stage='weights file CLIP ViT-L/14', size_kb=os.path.getsize(cp[0]) / 1024))
dep = pd.DataFrame(rows); dep.to_csv(os.path.join(OUT, 'deployment.csv'), index=False)
print('Device:', torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu')
print(dep.round(4).to_string(index=False))


def psi(a, b_, n=10):
    q = np.unique(np.nanquantile(a, np.linspace(0, 1, n + 1)))
    if len(q) < 3: return np.nan
    pa = np.histogram(a, q)[0] / len(a) + 1e-4; pb = np.histogram(np.clip(b_, q[0], q[-1]), q)[0] / len(b_) + 1e-4
    return float(np.sum((pa - pb) * np.log(pa / pb)))


te = big[big.split == 'test']
dr = []
for c in cols['pose'] + cols['zs']:
    a, bb = tr[c].dropna().values, te[c].dropna().values
    if len(a) > 20 and len(bb) > 10:
        dr.append(dict(feature=c, psi=psi(a, bb)))
dr = pd.DataFrame(dr).sort_values('psi', ascending=False); dr.to_csv(os.path.join(OUT, 'drift_psi.csv'), index=False)
print('\nPopulation stability index train -> test (monitoring demo; >0.25 = large shift, 0.1-0.25 = moderate):')
print(dr.head(10).round(3).to_string(index=False))
print('features with PSI > 0.25: %d of %d' % ((dr.psi > 0.25).sum(), len(dr)))
