import os, time
import numpy as np
import pandas as pd
import cv2

NFR = 16
PROMPTS = ['person', 'gun', 'pistol', 'rifle', 'knife']
GRPS = {'gun': [1, 2, 3], 'knife': [4], 'wpn': [1, 2, 3, 4]}
HIT = 0.30


def read_even(path, n=NFR):
    cap = cv2.VideoCapture(path)
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = sorted(set(np.linspace(0, max(tot - 1, 0), n).round().astype(int).tolist()))
    wset, frs = set(want), []
    for i in range(want[-1] + 1):
        if not cap.grab():
            break
        if i in wset:
            ok, fr = cap.retrieve()
            if ok:
                frs.append(fr)
    cap.release()
    return frs


def make_world(weights='yolov8s-worldv2.pt'):
    import torch
    from ultralytics import YOLOWorld
    mdl = YOLOWorld(weights)
    mdl.set_classes(PROMPTS)
    dev = 0 if torch.cuda.is_available() else 'cpu'

    def scan(frs):
        res = mdl.predict(frs, conf=0.05, imgsz=640, device=dev, verbose=False)
        out = []
        for r in res:
            cls = r.boxes.cls.int().cpu().numpy() if len(r.boxes) else np.array([], int)
            cf = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.array([])
            out.append((cls, cf))
        return out
    return mdl, scan


def frame_scores(dets):
    rute = {g: [] for g in GRPS}
    for cls, cf in dets:
        for g, ids in GRPS.items():
            m = np.isin(cls, ids)
            rute[g].append(float(cf[m].max()) if m.any() else 0.0)
    return {g: np.array(v) for g, v in rute.items()}


def summarise(sc):
    out = {}
    for g, v in sc.items():
        if len(v) == 0:
            v = np.zeros(1)
        top3 = np.sort(v)[::-1][:3]
        out['f_%s_max' % g] = float(v.max())
        out['f_%s_mean' % g] = float(v.mean())
        out['f_%s_top3' % g] = float(top3.mean())
        out['f_%s_hit' % g] = float((v >= HIT).mean())
    return out


def run(manifest_csv, out_csv, scan, limit=None):
    df = pd.read_csv(manifest_csv)
    done = set(pd.read_csv(out_csv).clip_path) if os.path.exists(out_csv) else set()
    t0, k = time.time(), 0
    for row in df.itertuples():
        if row.clip_path in done:
            continue
        if limit and k >= limit:
            break
        try:
            frs = read_even(row.clip_path)
            feats = summarise(frame_scores(scan(frs)))
        except Exception as e:
            print('FAIL', row.clip_path, repr(e))
            continue
        rec = dict(clip_path=row.clip_path, label3=row.label3, label_bin=row.label_bin,
                   split=row.split, t_duration_s=row.duration_s, t_wn_frames=len(frs))
        rec.update(feats)
        pd.DataFrame([rec]).to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)
        k += 1
        if k % 40 == 0:
            print(k, 'clips', round((time.time() - t0) / k, 2), 's/clip')
    print('done', k, 'new clips in', round(time.time() - t0, 1), 's')
