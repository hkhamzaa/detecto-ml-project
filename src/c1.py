import numpy as np, pandas as pd, importlib, finalexp as fx
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
importlib.reload(fx)

pose, emb = fx.load('features.csv'), fx.load('embed_r3d18.csv')
cv = StratifiedKFold(5, shuffle=True, random_state=fx.SEED)
def oof(est, X, y):
    return cross_val_predict(est, X, y, cv=cv, method='predict_proba')[:, 1]

rows = []
for k in (1, 2):
    tr, te, fc, ytr, yte = fx.stage(pose, k)
    etr, _, efc, _, _ = fx.stage(emb, k)
    assert (tr.clip_path.values == etr.clip_path.values).all()
    dur = tr.t_duration_s.values
    sc = {
        'duration_only': oof(make_pipeline(StandardScaler(), LogisticRegression()), tr[['t_duration_s']].values, ytr),
        'forest_pose': oof(make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(300, max_depth=6, random_state=fx.SEED, n_jobs=-1)), tr[fc].values, ytr),
        'logreg_r3d': oof(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)), etr[efc].values, ytr),
    }
    for name, s in sc.items():
        r = fx.shortcut_row(name, ytr, s, dur); r['stage'] = k; rows.append(r)
out = pd.DataFrame(rows).round(3)
print(out[['stage', 'model', 'auc', 'm_auc_0.25', 'm_auc_0.5', 'm_auc_1', 'pairs_0.5', 'rho_dur']].to_string(index=False))
