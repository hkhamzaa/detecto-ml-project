import os, math, time, itertools
import numpy as np
import pandas as pd
import cv2

WIN_S = 3.0
HZ = 10
CONF = 0.3
FLOW_W = 320
ANGLES = [(5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16)]
SIGS = ['angvel', 'wrist', 'ankle', 'dmin', 'ddmin', 'prox',
        'flow_in', 'flow_out', 'flow_ratio', 'flow_all']
_uid = itertools.count(1)


def joint_angle(kp, cf, a, b, c):
    if min(cf[a], cf[b], cf[c]) < CONF:
        return np.nan
    v1, v2 = kp[a] - kp[b], kp[c] - kp[b]
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-6:
        return np.nan
    return math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / n, -1, 1))))


def angles_of(p):
    return np.array([joint_angle(p['kp'], p['cf'], *t) for t in ANGLES])


def nanmax(v):
    v = [x for x in v if not np.isnan(x)]
    return max(v) if v else np.nan


def limb_speed(now, old, idxs):
    h = max(now['box'][3], 1e-6)
    out = []
    for k in idxs:
        if now['cf'][k] >= CONF and old['cf'][k] >= CONF:
            out.append(np.linalg.norm(now['kp'][k] - old['kp'][k]) / h)
    return max(out) if out else np.nan


def pair_stats(persons):
    ds = []
    for i in range(len(persons)):
        for j in range(i + 1, len(persons)):
            a, b = persons[i]['box'], persons[j]['box']
            hh = max((a[3] + b[3]) / 2, 1e-6)
            ds.append(math.hypot(a[0] - b[0], a[1] - b[1]) / hh)
    if not ds:
        return np.nan, 0.0
    return min(ds), float(sum(d < 1.0 for d in ds))


def flow_stats(prev_g, g, persons, sx):
    flow = cv2.calcOpticalFlowFarneback(prev_g, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag = np.hypot(flow[..., 0], flow[..., 1])
    allm = float(mag.mean())
    if not persons:
        return np.nan, allm, np.nan, allm
    mask = np.zeros(mag.shape, bool)
    for p in persons:
        cx, cy, w, h = p['box']
        x0, x1 = int(max(0, (cx - w / 2) * sx)), int(min(mag.shape[1], (cx + w / 2) * sx))
        y0, y1 = int(max(0, (cy - h / 2) * sx)), int(min(mag.shape[0], (cy + h / 2) * sx))
        mask[y0:y1, x0:x1] = True
    fin = float(mag[mask].mean()) if mask.any() else np.nan
    fout = float(mag[~mask].mean()) if (~mask).any() else np.nan
    ratio = fin / (fout + 1e-3) if not (np.isnan(fin) or np.isnan(fout)) else np.nan
    return fin, fout, ratio, allm


def agg(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    return float(x.mean()), float(x.std()), float(np.percentile(x, 90))


def read_samples(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur = n / fps
    use = min(dur, WIN_S)
    start = int((n - use * fps) / 2) if dur > WIN_S else 0
    ns = max(int(use * HZ), 2)
    want = sorted({start + int(round(i * fps / HZ)) for i in range(ns)})
    wset = set(want)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for idx in range(start, want[-1] + 1):
        if not cap.grab():
            break
        if idx in wset:
            ok, fr = cap.retrieve()
            if ok:
                yield fr
    cap.release()


def extract_clip(path, detect):
    series = {s: [] for s in SIGS}
    npers, kpc, luma, hasp = [], [], [], []
    prev, prev_g, prev_d, sx, first, ns = {}, None, np.nan, None, True, 0
    for fr in read_samples(path):
        ns += 1
        h, w = fr.shape[:2]
        sx = FLOW_W / w
        g = cv2.cvtColor(cv2.resize(fr, (FLOW_W, int(h * sx))), cv2.COLOR_BGR2GRAY)
        persons = detect(fr, first)
        first = False
        npers.append(len(persons))
        hasp.append(float(len(persons) > 0))
        luma.append(float(g.mean()))
        if persons:
            kpc.append(float(np.mean([p['cf'].mean() for p in persons])))
        av, wr, an = [], [], []
        for p in persons:
            o = prev.get(p['id'])
            if o is None:
                continue
            d = np.abs(angles_of(p) - angles_of(o))
            av.append(np.nan if np.all(np.isnan(d)) else float(np.nanmean(d)))
            wr.append(limb_speed(p, o, (9, 10)))
            an.append(limb_speed(p, o, (15, 16)))
        dmin, prox = pair_stats(persons)
        series['angvel'].append(nanmax(av))
        series['wrist'].append(nanmax(wr))
        series['ankle'].append(nanmax(an))
        series['dmin'].append(dmin)
        series['prox'].append(prox)
        series['ddmin'].append(abs(dmin - prev_d) if not (np.isnan(dmin) or np.isnan(prev_d)) else np.nan)
        if prev_g is not None:
            fi, fo, fr_, fa = flow_stats(prev_g, g, persons, sx)
        else:
            fi = fo = fr_ = fa = np.nan
        series['flow_in'].append(fi)
        series['flow_out'].append(fo)
        series['flow_ratio'].append(fr_)
        series['flow_all'].append(fa)
        prev = {p['id']: p for p in persons}
        prev_g, prev_d = g, dmin
    if ns < 2:
        raise ValueError('fewer than 2 frames read')
    out = {}
    for s in SIGS:
        m, sd, p90 = agg(series[s])
        out['f_%s_mean' % s], out['f_%s_std' % s], out['f_%s_p90' % s] = m, sd, p90
    out['f_multi_frac'] = float(np.mean([n >= 2 for n in npers])) if npers else 0.0
    out['t_n_persons_mean'] = float(np.mean(npers)) if npers else 0.0
    out['t_n_persons_max'] = float(max(npers)) if npers else 0.0
    out['t_has_person_frac'] = float(np.mean(hasp)) if hasp else 0.0
    out['t_kp_conf_mean'] = float(np.mean(kpc)) if kpc else 0.0
    out['t_luma_mean'] = float(np.mean(luma)) if luma else 0.0
    out['t_n_samples'] = ns
    return out


def make_detector(weights='yolov8n-pose.pt', imgsz=640):
    import torch
    from ultralytics import YOLO
    model = YOLO(weights)
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    def detect(frame, first):
        r = model.track(frame, persist=not first, tracker='bytetrack.yaml',
                        conf=0.25, imgsz=imgsz, device=dev, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            return []
        xywh = r.boxes.xywh.cpu().numpy()
        ids = r.boxes.id.int().cpu().tolist() if r.boxes.id is not None else [-next(_uid) for _ in xywh]
        kp = r.keypoints.xy.cpu().numpy()
        cf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kp.shape[:2])
        return [dict(id=ids[i], box=xywh[i], kp=kp[i], cf=cf[i]) for i in range(len(xywh))]
    return detect


def run(manifest_csv, out_csv, detect, limit=None):
    df = pd.read_csv(manifest_csv)
    done = set(pd.read_csv(out_csv).clip_path) if os.path.exists(out_csv) else set()
    t0, k = time.time(), 0
    for row in df.itertuples():
        if row.clip_path in done:
            continue
        if limit and k >= limit:
            break
        try:
            feats = extract_clip(row.clip_path, detect)
        except Exception as e:
            print('FAIL', row.clip_path, repr(e))
            continue
        rec = dict(clip_path=row.clip_path, label3=row.label3, label_bin=row.label_bin,
                   split=row.split, t_duration_s=row.duration_s)
        rec.update(feats)
        pd.DataFrame([rec]).to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)
        k += 1
        if k % 20 == 0:
            print(k, 'clips', round((time.time() - t0) / k, 2), 's/clip')
    print('done', k, 'new clips in', round(time.time() - t0, 1), 's')
