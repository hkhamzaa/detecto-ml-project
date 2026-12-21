import os, ast, importlib
import numpy as np, pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
import finalexp as fx, zoo_tab as zt, npmlp, baselines as bl
importlib.reload(fx); importlib.reload(zt)
OUT = os.path.join(fx.W, 'results_final'); S = fx.SEED
mt = pd.read_csv(os.path.join(OUT, 'master_table.csv'))
big, cols = zt.table()
tr = big[big.split == 'train'].reset_index(drop=True)
E = tr[cols['clip']].values; E = E / np.linalg.norm(E, axis=1, keepdims=True)
sim = E @ E.T
print('=== Near-duplicate groups inside the TRAIN split (CLIP cosine) ===')
for t in [0.90, 0.95, 0.97]:
    n, g = connected_components(sim >= t, directed=False)
    sz = np.bincount(g)
    print('  threshold %.2f: %d groups for %d clips | largest group %d | clips sharing a group %d' % (t, n, len(tr), sz.max(), (sz[g] > 1).sum()))
TH = 0.95
_, grp = connected_components(sim >= TH, directed=False)
tr['grp'] = grp
mix = tr.groupby('grp').label3.nunique()
print('groups at %.2f that mix classes: %d of %d multi-clip groups' % (TH, (mix > 1).sum(), (tr.groupby('grp').size() > 1).sum()))

rows = []
zoo = zt.zoo()
for k in (1, 2):
    d = tr if k == 1 else tr[tr.label3 > 0]
    y = (d.label3 > 0).values.astype(int) if k == 1 else (d.label3 == 2).values.astype(int)
    for fs in ['pose', 'r3d', 'clip', 'zs', 'fuse']:
        b_ = mt[(mt.stage == k) & (mt.fset == fs)].sort_values('cv_auc', ascending=False).iloc[0]
        est = clone(zoo[b_.model][0]) if b_.model in zoo else bl.pipe(npmlp.NpMlp(ep=300))
        if isinstance(b_.params, str): est.set_params(**ast.literal_eval(b_.params))
        X = d[cols[fs]].values
        p0 = cross_val_predict(est, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=S), method='predict_proba')[:, 1]
        p1 = cross_val_predict(est, X, y, cv=StratifiedGroupKFold(5, shuffle=True, random_state=S), groups=d.grp.values, method='predict_proba')[:, 1]
        rows.append(dict(stage=k, fset=fs, model=b_.model, cv_random=roc_auc_score(y, p0), cv_grouped=roc_auc_score(y, p1),
                         m_auc_grouped=fx.matched_auc(y, p1, d.t_duration_s.values)[0], test_auc=b_.test_auc))
        print('S%d %-5s %-8s random-CV %.3f | grouped-CV %.3f | grouped matched %.3f | test %.3f' % (k, fs, b_.model, rows[-1]['cv_random'], rows[-1]['cv_grouped'], rows[-1]['m_auc_grouped'], b_.test_auc), flush=True)
res = pd.DataFrame(rows); res['drop'] = res.cv_random - res.cv_grouped
res.to_csv(os.path.join(OUT, 'grouped_cv.csv'), index=False)
print('\nmean optimism of random CV (random - grouped):', res.groupby('stage')['drop'].mean().round(3).to_dict())
print('saved grouped_cv.csv')
