import os, time
import numpy as np, pandas as pd, torch, clip
from PIL import Image
from ultralytics import YOLO
import weapfeat as wf

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
W = '/kaggle/working'
OUT_E, OUT_Z = os.path.join(W, 'crop_emb.csv'), os.path.join(W, 'crop_zs.csv')
NF, NC, PAD = 24, 4, 0.20
ZS = {
    'gun': 'a photo of a person holding a gun',
    'knife': 'a photo of a person holding a knife',
    'stick': 'a photo of a person holding a stick or bat',
    'punch': 'a photo of a person punching or kicking someone',
    'stand': 'a photo of a person standing or walking normally',
    'phone': 'a photo of a person holding a phone',
}
det = YOLO('yolov8m.pt')
net, prep = clip.load('ViT-L/14', device=dev); net.eval()
with torch.no_grad():
    tf = net.encode_text(clip.tokenize(list(ZS.values())).to(dev)).float()
    tf = tf / tf.norm(dim=-1, keepdim=True)

m = pd.read_csv(os.path.join(W, 'manifest.csv'))
done = set(pd.read_csv(OUT_E).clip_path) if os.path.exists(OUT_E) else set()
t0, k = time.time(), 0
for r in m.itertuples():
    if r.clip_path in done:
        continue
    frs = wf.read_even(r.clip_path, NF)
    res = det.predict(frs, classes=[0], conf=0.25, imgsz=960, device=0 if dev == 'cuda' else 'cpu', verbose=False)
    crops = []
    for f, rr in zip(frs, res):
        bx = rr.boxes.xyxy.cpu().numpy() if len(rr.boxes) else np.zeros((0, 4))
        if len(bx):
            ar = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
            bx = bx[np.argsort(-ar)][:NC]
        H, Wd = f.shape[:2]
        for x0, y0, x1, y1 in bx:
            pw, ph = (x1 - x0) * PAD, (y1 - y0) * PAD
            a, b, c, d = int(max(0, x0 - pw)), int(max(0, y0 - ph)), int(min(Wd, x1 + pw)), int(min(H, y1 + ph))
            if c - a > 20 and d - b > 20:
                crops.append(f[b:d, a:c, ::-1])
    rec = dict(clip_path=r.clip_path, label3=r.label3, label_bin=r.label_bin, split=r.split, t_duration_s=r.duration_s, t_ncrops=len(crops))
    if crops:
        x = torch.stack([prep(Image.fromarray(np.ascontiguousarray(c))) for c in crops]).to(dev)
        with torch.no_grad():
            im = torch.cat([net.encode_image(x[i:i + 64]).float() for i in range(0, len(x), 64)])
        im = im / im.norm(dim=-1, keepdim=True)
        pz = (100 * im @ tf.T).softmax(-1).cpu().numpy()
        emb_mean, emb_max = im.mean(0).cpu().numpy(), im.max(0).values.cpu().numpy()
    else:
        pz = np.full((1, len(ZS)), 1 / len(ZS)); emb_mean = np.zeros(768); emb_max = np.zeros(768)
    e = dict(rec); e.update({'f_k%d' % i: float(v) for i, v in enumerate(emb_mean)})
    z = dict(rec)
    for j, nm in enumerate(ZS):
        v = np.sort(pz[:, j])[::-1]
        z['f_kz_%s_mean' % nm] = float(v.mean()); z['f_kz_%s_max' % nm] = float(v[0]); z['f_kz_%s_top5' % nm] = float(v[:5].mean())
    for f_, d_ in [(OUT_E, e), (OUT_Z, z)]:
        pd.DataFrame([d_]).to_csv(f_, mode='a', header=not os.path.exists(f_), index=False)
    k += 1
    if k % 40 == 0:
        print(k, 'clips', round((time.time() - t0) / k, 2), 's/clip', flush=True)
print('crop done', k, 'clips in', round(time.time() - t0, 1), 's')
z = pd.read_csv(OUT_Z)
print(z.groupby('label3')[['t_ncrops'] + [c for c in z.columns if c.endswith('_top5')]].mean().round(3).to_string())
