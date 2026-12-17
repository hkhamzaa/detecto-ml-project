import importlib, torch, numpy as np, pandas as pd, weapfeat as wf
from ultralytics import YOLOWorld
importlib.reload(wf)

wf.PROMPTS = ['person', 'gun', 'pistol', 'rifle', 'knife', 'handgun', 'firearm', 'machete', 'baseball bat', 'stick']
wf.GRPS = {'gun': [1, 2, 3, 5, 6], 'knife': [4, 7], 'blunt': [8, 9], 'wpn': [1, 2, 3, 4, 5, 6, 7, 8, 9]}


def grab(r):
    if len(r.boxes) == 0:
        return np.array([], int), np.array([]), np.zeros((0, 4))
    return r.boxes.cls.int().cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()


def make_scan2(mdl, dev, imgsz=1280, pad=0.25, ncrop=3):
    def scan(frs):
        full = [grab(r) for r in mdl.predict(frs, conf=0.001, imgsz=imgsz, device=dev, verbose=False)]
        crops, own = [], []
        for i, (cls, cf, bx) in enumerate(full):
            ppl = np.where((cls == 0) & (cf >= 0.3))[0]
            area = (bx[ppl, 2] - bx[ppl, 0]) * (bx[ppl, 3] - bx[ppl, 1])
            ppl = ppl[np.argsort(-area)][:ncrop]
            H, W = frs[i].shape[:2]
            for j in ppl:
                x0, y0, x1, y1 = bx[j]
                pw, ph = (x1 - x0) * pad, (y1 - y0) * pad
                a, b = int(max(0, x0 - pw)), int(max(0, y0 - ph))
                c, d = int(min(W, x1 + pw)), int(min(H, y1 + ph))
                if c - a > 16 and d - b > 16:
                    crops.append(frs[i][b:d, a:c]); own.append(i)
        out = [(cls, cf) for cls, cf, _ in full]
        if crops:
            for i, r in zip(own, mdl.predict(crops, conf=0.001, imgsz=640, device=dev, verbose=False)):
                cls, cf, _ = grab(r)
                out[i] = (np.concatenate([out[i][0], cls]), np.concatenate([out[i][1], cf]))
        return out
    return scan


dev = 0 if torch.cuda.is_available() else 'cpu'
mdl2 = YOLOWorld('yolov8l-worldv2.pt')
mdl2.set_classes(wf.PROMPTS)
scan2 = make_scan2(mdl2, dev)
wf.run('/kaggle/working/manifest.csv', '/kaggle/working/weapon_feats2.csv', scan2)
w2 = pd.read_csv('/kaggle/working/weapon_feats2.csv')
print(w2.shape)
print(w2.groupby('label3')[['f_gun_max', 'f_gun_top3', 'f_knife_max', 'f_blunt_max', 'f_wpn_top3']].mean().round(3).to_string())
