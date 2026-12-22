import os, importlib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, precision_score
import baselines as b, finalexp as fx, zoo_tab as zt
importlib.reload(fx); importlib.reload(zt)
OUT = os.path.join(fx.W, 'results_final'); S = fx.SEED
big, cols = zt.table()
tr, te = big[big.split == 'train'], big[big.split == 'test']
ytr_all, yte_all = (tr.label3 > 0).values.astype(int), (te.label3 > 0).values.astype(int)
MODELS = {
    'logreg': lambda cw: b.pipe(LogisticRegression(C=0.1, max_iter=4000, class_weight=cw)),
    'svm_rbf': lambda cw: b.pipe(SVC(C=1, probability=True, class_weight=cw, random_state=S)),
    'forest': lambda cw: b.pipe(RandomForestClassifier(300, max_depth=8, class_weight=cw, random_state=S, n_jobs=-1)),
}
rows = []
for fs in ['pose', 'clip']:
    for prev in [0.5, 0.2, 0.1, 0.05]:
        for rep in range(5):
            rng = np.random.RandomState(S + rep)

            def sub(y):
                pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
                npos = max(3, int(round(prev * len(neg) / (1 - prev))))
                return np.r_[neg, rng.choice(pos, min(npos, len(pos)), replace=False)]
            itr, ite = sub(ytr_all), sub(yte_all)
            Xtr, ytr = tr[cols[fs]].values[itr], ytr_all[itr]
            Xte, yte = te[cols[fs]].values[ite], yte_all[ite]
            for mn, mk in MODELS.items():
                for cw in [None, 'balanced']:
                    est = mk(cw).fit(Xtr, ytr)
                    p = est.predict_proba(Xte)[:, 1]
                    pr = (p >= 0.5).astype(int)
                    rows.append(dict(fset=fs, prev=prev, rep=rep, model=mn, weight='balanced' if cw else 'none', test_auc=roc_auc_score(yte, p),
                                     pr_auc=average_precision_score(yte, p), recall05=recall_score(yte, pr, zero_division=0),
                                     prec05=precision_score(yte, pr, zero_division=0), n_pos_tr=int(ytr.sum())))
res = pd.DataFrame(rows); res.to_csv(os.path.join(OUT, 'imbalance.csv'), index=False)
agg = res.groupby(['fset', 'model', 'weight', 'prev'])[['test_auc', 'pr_auc', 'recall05', 'prec05']].mean().round(3)
print('Stage 1 under simulated imbalance (anomalies subsampled in train AND test, mean of 5 draws):')
print(agg.to_string())
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for (fs, mn, w), g in res.groupby(['fset', 'model', 'weight']):
    if w == 'none':
        m = g.groupby('prev').mean(numeric_only=True)
        ax[0].plot(m.index, m.pr_auc, 'o-', label='%s %s' % (fs, mn))
        ax[0].plot(m.index, m.index, 'k:', lw=0.6)
    m = g.groupby('prev').mean(numeric_only=True)
    if fs == 'clip':
        ax[1].plot(m.index, m.recall05, 'o-' if w == 'none' else 's--', label='%s %s' % (mn, w))
ax[0].set_xscale('log'); ax[0].set_xlabel('anomaly prevalence'); ax[0].set_ylabel('PR-AUC (dotted = chance)'); ax[0].legend(fontsize=7); ax[0].set_title('PR-AUC vs prevalence')
ax[1].set_xscale('log'); ax[1].set_xlabel('anomaly prevalence'); ax[1].set_ylabel('recall at p >= 0.5'); ax[1].legend(fontsize=7); ax[1].set_title('CLIP: recall with and without class weights')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'imbalance.png'), dpi=140); plt.close()
print('saved imbalance.csv, imbalance.png')
