import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

W = os.environ.get('DW', '/kaggle/working')
SEED = 42
TOLS = [0.25, 0.5, 1.0]


def load(name):
    df = pd.read_csv(os.path.join(W, name))
    ys = pd.DataFrame({'y1': (df.label3 > 0).astype(int), 'y2': (df.label3 == 2).astype(int)})
    return pd.concat([df, ys], axis=1)


def stage(df, k):
    d = df if k == 1 else df[df.label3 > 0]
    fc = [c for c in d.columns if c.startswith('f_')]
    tr, te = d[d.split == 'train'].reset_index(drop=True), d[d.split == 'test'].reset_index(drop=True)
    yk = 'y%d' % k
    return tr, te, fc, tr[yk].values, te[yk].values


def matched_auc(y, s, dur, tol=0.5):
    y, s, dur = np.asarray(y), np.asarray(s, float), np.asarray(dur, float)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    close = np.abs(dur[pos][:, None] - dur[neg][None, :]) < tol
    n = int(close.sum())
    if n < 30:
        return np.nan, n
    sp, sn = s[pos][:, None], s[neg][None, :]
    win = (sp > sn) + 0.5 * (sp == sn)
    return float(win[close].mean()), n


def dur_rho(y, s, dur):
    rs = []
    for c in (0, 1):
        m = np.asarray(y) == c
        if m.sum() > 10:
            rs.append(spearmanr(np.asarray(s)[m], np.asarray(dur)[m])[0])
    return float(np.nanmean(np.abs(rs))) if rs else np.nan


def shortcut_row(name, y, s, dur):
    r = dict(model=name, auc=roc_auc_score(y, s))
    for t in TOLS:
        a, n = matched_auc(y, s, dur, t)
        r['m_auc_%.2g' % t] = a
        r['pairs_%.2g' % t] = n
    r['rho_dur'] = dur_rho(y, s, dur)
    return r


def paired_boot(y, p1, p2, n=2000):
    rng = np.random.RandomState(SEED)
    y, p1, p2 = map(np.asarray, (y, p1, p2))
    d = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    d = np.array(d)
    pv = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(d.mean()), np.percentile(d, 2.5), np.percentile(d, 97.5), float(min(pv, 1.0))
