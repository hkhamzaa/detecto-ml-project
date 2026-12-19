import os, importlib
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, precision_recall_fscore_support
import baselines as b, finalexp as fx
importlib.reload(fx)
W = fx.W; OUT = os.path.join(W, 'results_final')
d = pd.read_csv(os.path.join(W, 'ft_preds.csv')).set_index('clip_path')
rows = []
for k in (1, 2):
    y = np.load(os.path.join(OUT, 'preds', 'y_s%d.npz' % k), allow_pickle=True)
    tr, te = d.loc[y['ptr']], d.loc[y['pte']]
    sc = lambda q: (1 - q.p_norm.values) if k == 1 else q.p_weap.values / (q.p_viol.values + q.p_weap.values + 1e-9)
    oof, p = sc(tr), sc(te)
    thr = b.recall_first_threshold(oof, y['ytr'])
    pr, rc, f1, _ = precision_recall_fscore_support(y['yte'], (p >= thr).astype(int), average='binary', zero_division=0)
    lo, hi = b.boot_auc(y['yte'], p)
    r = dict(model='r3d18_finetuned', stage=k, fset='video', cv_auc=roc_auc_score(y['ytr'], oof), cv_pr=average_precision_score(y['ytr'], oof),
             test_auc=roc_auc_score(y['yte'], p), ci_lo=lo, ci_hi=hi, test_pr=average_precision_score(y['yte'], p),
             test_brier=brier_score_loss(y['yte'], p), thr=thr, test_prec=pr, test_rec=rc, test_f1=f1,
             m_auc=fx.matched_auc(y['ytr'], oof, y['dtr'], 0.5)[0], m_auc_te=fx.matched_auc(y['yte'], p, y['dte'], 1.0)[0],
             rho_dur=fx.dur_rho(y['ytr'], oof, y['dtr']))
    rows.append(r)
    np.savez(os.path.join(OUT, 'preds', 's%d_video_r3d18_ft.npz' % k), oof=oof, te=p)
res = pd.DataFrame(rows); res.to_csv(os.path.join(OUT, 'r3d18_ft.csv'), index=False)
print(res[['stage', 'cv_auc', 'm_auc', 'test_auc', 'ci_lo', 'ci_hi', 'm_auc_te', 'test_f1', 'rho_dur']].round(3).to_string(index=False))
