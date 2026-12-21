import os, time, importlib
import numpy as np, pandas as pd
from functools import reduce
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold, GridSearchCV, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix, roc_curve
import baselines as b, finalexp as fx
importlib.reload(fx)
W = fx.W; OUT = os.path.join(W, 'results_final'); S = fx.SEED
REPS = int(os.environ.get('REPS', 5))

files = {'pose': 'features.csv', 'r3d': 'embed_r3d18.csv', 'clip': 'clip_emb.csv', 'zs': 'clip_zs.csv', 'crop': 'crop_emb.csv', 'czs': 'crop_zs.csv'}
parts = {k: pd.read_csv(os.path.join(W, f)) for k, f in files.items() if os.path.exists(os.path.join(W, f))}
cols = {k: [c for c in d.columns if c.startswith('f_')] for k, d in parts.items()}
base = parts['pose'][['clip_path', 'label3', 'split', 't_duration_s'] + cols['pose']]
big = reduce(lambda a, c: a.merge(c[['clip_path'] + [x for x in c.columns if x.startswith('f_')]], on='clip_path'), [parts[k] for k in parts if k != 'pose'], base).reset_index(drop=True)
print('clips', len(big), '| sets', {k: len(v) for k, v in cols.items()})

E = big[cols['clip']].values; E = E / np.linalg.norm(E, axis=1, keepdims=True)
_, grp = connected_components((E @ E.T) >= 0.95, directed=False)
big['grp'] = grp
print('scene groups (CLIP cosine >= 0.95):', len(np.unique(grp)), '| clips in multi-clip groups:', int((np.bincount(grp)[grp] > 1).sum()))
cross = big.groupby('grp').split.nunique()
print('groups that span the official train/test split:', int((cross > 1).sum()))

LR = lambda: (b.pipe(LogisticRegression(max_iter=5000)), {'clf__C': [0.003, 0.01, 0.03, 0.1, 0.3, 1]})
SVL = lambda: (b.pipe(SVC(kernel='linear', probability=True, random_state=S)), {'clf__C': [0.003, 0.01, 0.1]})
HGB = lambda: (b.pipe(HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=0.05, random_state=S)), {})
CANDS = {
    'pose|boost': ('pose', HGB), 'r3d|logreg': ('r3d', LR), 'clip|logreg': ('clip', LR), 'clip|svm_lin': ('clip', SVL),
    'zs|logreg': ('zs', LR), 'crop|logreg': ('crop', LR), 'czs|logreg': ('czs', LR),
    'clip+crop|logreg': ('clip+crop', LR), 'clip+crop+czs|logreg': ('clip+crop+czs', LR), 'clip+zs+czs|logreg': ('clip+zs+czs', LR),
}
CANDS = {k: v for k, v in CANDS.items() if all(s in cols for s in v[0].split('+'))}
ENS = [['clip|logreg', 'crop|logreg', 'r3d|logreg'], ['clip|logreg', 'crop|logreg'], ['clip|logreg', 'czs|logreg'], ['clip+crop|logreg', 'r3d|logreg']]
fs = lambda s: sum([cols[x] for x in s.split('+')], [])


def fit_pred(name, Xtr, ytr, gtr, Xte):
    est, grid = CANDS[name][1]()
    if grid:
        gs = GridSearchCV(est, grid, scoring='roc_auc', cv=GroupKFold(3), n_jobs=-1).fit(Xtr, ytr, groups=gtr)
        return gs.best_estimator_, gs.predict_proba(Xte)[:, 1]
    est.fit(Xtr, ytr)
    return est, est.predict_proba(Xte)[:, 1]


def rank01(p):
    return (rankdata(p) - 1) / max(len(p) - 1, 1)


rows, oofs = [], {}
for k in (1, 2):
    d = big if k == 1 else big[big.label3 > 0].reset_index(drop=True)
    y = (d.label3 > 0).values.astype(int) if k == 1 else (d.label3 == 2).values.astype(int)
    for rep in range(REPS):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=S + rep)
        P = {n: np.zeros(len(d)) for n in CANDS}
        for tri, tei in cv.split(d, y, d.grp.values):
            for n in CANDS:
                X = d[fs(CANDS[n][0])].values
                _, P[n][tei] = fit_pred(n, X[tri], y[tri], d.grp.values[tri], X[tei])
        for e in ENS:
            if all(x in P for x in e):
                P[' + '.join(e) + ' (avg)'] = np.mean([rank01(P[x]) for x in e], 0)
        P['duration only'] = d.t_duration_s.values
        for n, p in P.items():
            rows.append(dict(stage=k, model=n, rep=rep, auc=roc_auc_score(y, p), m_auc=fx.matched_auc(y, p, d.t_duration_s.values, 0.5)[0]))
            oofs[(k, n, rep)] = p
        print('stage %d rep %d done' % (k, rep + 1), flush=True)
res = pd.DataFrame(rows)
summ = res.groupby(['stage', 'model']).agg(auc_mean=('auc', 'mean'), auc_sd=('auc', 'std'), m_auc=('m_auc', 'mean')).reset_index()
summ.to_csv(os.path.join(OUT, 'robust_cv.csv'), index=False)
print('\n=== Robust evaluation: all 481 clips, scene-grouped 5-fold CV x %d repeats (mean +- sd AUC) ===' % REPS)
for k in (1, 2):
    print('\nStage %d' % k)
    print(summ[summ.stage == k].sort_values('auc_mean', ascending=False).drop(columns='stage').round(3).to_string(index=False))
best = {k: summ[(summ.stage == k) & (summ.model != 'duration only')].sort_values('auc_mean', ascending=False).iloc[0].model for k in (1, 2)}
print('\nbest by robust CV:', best)

print('\n=== Paired comparison over repeats (best vs previous best clip|logreg) ===')
for k in (1, 2):
    a = res[(res.stage == k) & (res.model == best[k])].sort_values('rep').auc.values
    c = res[(res.stage == k) & (res.model == 'clip|logreg')].sort_values('rep').auc.values
    print('stage %d: %s minus clip|logreg = %+.3f (per-repeat diffs %s)' % (k, best[k], (a - c).mean(), np.round(a - c, 3)))


def single(name):
    return name if name in CANDS else None


print('\n=== 3-class cascade under scene-grouped CV (thresholds tuned on inner folds) ===')
bs = lambda k: summ[(summ.stage == k) & summ.model.isin(list(CANDS))].sort_values('auc_mean', ascending=False).iloc[0].model
s1n, s2n = bs(1), bs(2)
print('stage 1 model:', s1n, '| stage 2 model:', s2n)
acc, mf1, far, rec = [], [], [], []
cmsum = np.zeros((3, 3), int)
y3 = big.label3.values
for rep in range(REPS):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=S + rep)
    pred = np.zeros(len(big), int)
    for tri, tei in cv.split(big, y3, big.grp.values):
        tr = big.iloc[tri]; te = big.iloc[tei]
        y1 = (tr.label3 > 0).values.astype(int)
        X1 = tr[fs(CANDS[s1n][0])].values
        est1, p1 = fit_pred(s1n, X1, y1, tr.grp.values, te[fs(CANDS[s1n][0])].values)
        o1 = cross_val_predict(clone(est1), X1, y1, cv=GroupKFold(3), groups=tr.grp.values, method='predict_proba')[:, 1]
        t1 = float(np.quantile(o1[y1 == 1], 0.10))
        a = tr[tr.label3 > 0]; y2 = (a.label3 == 2).values.astype(int)
        X2 = a[fs(CANDS[s2n][0])].values
        est2, p2 = fit_pred(s2n, X2, y2, a.grp.values, te[fs(CANDS[s2n][0])].values)
        o2 = cross_val_predict(clone(est2), X2, y2, cv=GroupKFold(3), groups=a.grp.values, method='predict_proba')[:, 1]
        f_, t_, th = roc_curve(y2, o2); t2 = th[np.argmax(t_ - f_)]
        pr = np.where(p1 >= t1, np.where(p2 >= t2, 2, 1), 0)
        pred[tei] = pr
    acc.append(accuracy_score(y3, pred)); mf1.append(f1_score(y3, pred, average='macro'))
    far.append(((pred > 0) & (y3 == 0)).sum() / (y3 == 0).sum()); rec.append(((pred > 0) & (y3 > 0)).sum() / (y3 > 0).sum())
    cmsum += confusion_matrix(y3, pred, labels=[0, 1, 2])
print('accuracy %.3f +- %.3f | macro-F1 %.3f +- %.3f | anomaly recall %.3f | false alarm rate %.3f' % (np.mean(acc), np.std(acc), np.mean(mf1), np.std(mf1), np.mean(rec), np.mean(far)))
print('summed confusion over %d repeats (rows true N/V/W):' % REPS)
print(pd.DataFrame(cmsum, index=['Normal', 'Violence', 'Weaponized'], columns=['Normal', 'Violence', 'Weaponized']).to_string())

print('\n=== Same cascade on the OFFICIAL split (train -> test once) ===')
tr, te = big[big.split == 'train'], big[big.split == 'test']
y1 = (tr.label3 > 0).values.astype(int)
X1 = tr[fs(CANDS[s1n][0])].values
est1, p1 = fit_pred(s1n, X1, y1, tr.grp.values, te[fs(CANDS[s1n][0])].values)
o1 = cross_val_predict(clone(est1), X1, y1, cv=GroupKFold(5), groups=tr.grp.values, method='predict_proba')[:, 1]
t1 = float(np.quantile(o1[y1 == 1], 0.10))
a = tr[tr.label3 > 0]; y2 = (a.label3 == 2).values.astype(int)
X2 = a[fs(CANDS[s2n][0])].values
est2, p2 = fit_pred(s2n, X2, y2, a.grp.values, te[fs(CANDS[s2n][0])].values)
o2 = cross_val_predict(clone(est2), X2, y2, cv=GroupKFold(5), groups=a.grp.values, method='predict_proba')[:, 1]
f_, t_, th = roc_curve(y2, o2); t2 = th[np.argmax(t_ - f_)]
yt = te.label3.values
pr = np.where(p1 >= t1, np.where(p2 >= t2, 2, 1), 0)
ate = te.label3.values > 0
print('stage 1 test AUC %.3f | stage 2 test AUC (anomalous clips) %.3f' % (roc_auc_score(ate.astype(int), p1), roc_auc_score((yt[ate] == 2).astype(int), p2[ate])))
print('accuracy %.3f | macro-F1 %.3f | anomaly recall %.3f | false alarm rate %.3f' % (accuracy_score(yt, pr), f1_score(yt, pr, average='macro'),
      ((pr > 0) & (yt > 0)).sum() / (yt > 0).sum(), ((pr > 0) & (yt == 0)).sum() / (yt == 0).sum()))
print(pd.DataFrame(confusion_matrix(yt, pr, labels=[0, 1, 2]), index=['Normal', 'Violence', 'Weaponized'], columns=['Normal', 'Violence', 'Weaponized']).to_string())
