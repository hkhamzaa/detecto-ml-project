import os
WFILE = os.environ.get('WFILE', 'weapon_feats.csv')
import numpy as np, pandas as pd, importlib, finalexp as fx
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
importlib.reload(fx)

wp, pose = fx.load(WFILE), fx.load('features.csv')
both = pose.merge(wp[['clip_path'] + [c for c in wp.columns if c.startswith('f_')]], on='clip_path')
print('clips with weapon feats:', len(wp), '| merged:', len(both))

rows = []
for k in (1, 2):
    tr, _, fc, ytr, _ = fx.stage(wp, k)
    for c in fc:
        rows.append(dict(stage=k, feat=c, auc=roc_auc_score(ytr, tr[c]), rho_dur=fx.dur_rho(ytr, tr[c], tr.t_duration_s)))
uni = pd.DataFrame(rows).round(3)
print('\nSingle-feature AUC on train (0.5 = useless):')
print(uni.pivot(index='feat', columns='stage', values='auc').sort_values(2, ascending=False).to_string())

cv = StratifiedKFold(5, shuffle=True, random_state=fx.SEED)
lr = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
res = []
for k in (1, 2):
    for nm, d in [('pose', pose), ('weapon', wp), ('pose+weapon', both)]:
        tr, _, fc, ytr, _ = fx.stage(d, k)
        p = cross_val_predict(lr, tr[fc].values, ytr, cv=cv, method='predict_proba')[:, 1]
        r = fx.shortcut_row(nm, ytr, p, tr.t_duration_s.values); r['stage'] = k; res.append(r)
print('\nQuick logistic regression, 5-fold CV on train:')
print(pd.DataFrame(res).round(3)[['stage', 'model', 'auc', 'm_auc_0.5', 'rho_dur']].to_string(index=False))
