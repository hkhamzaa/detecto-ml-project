import os, importlib
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
import baselines as b, finalexp as fx, zoo_tab as zt
importlib.reload(fx); importlib.reload(zt)
OUT = os.path.join(fx.W, 'results_final'); os.makedirs(OUT + '/preds', exist_ok=True)


class Parzen(ClassifierMixin, BaseEstimator):
    def __init__(self, h=1.0, nc=10):
        self.h, self.nc = h, nc

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.pca_ = PCA(min(self.nc, X.shape[1], len(X) - 1), random_state=fx.SEED).fit(X)
        Z = self.pca_.transform(X)
        self.sd_ = Z.std(0) + 1e-9
        Z = Z / self.sd_
        self.kd_ = [KernelDensity(bandwidth=self.h).fit(Z[y == c]) for c in (0, 1)]
        self.lp_ = np.log(np.bincount(y, minlength=2) / len(y))
        return self

    def predict_proba(self, X):
        Z = self.pca_.transform(np.asarray(X, float)) / self.sd_
        ll = np.c_[self.kd_[0].score_samples(Z), self.kd_[1].score_samples(Z)] + self.lp_
        ll -= ll.max(1, keepdims=True)
        p = np.exp(ll); return p / p.sum(1, keepdims=True)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


big, cols = zt.table()
rows = []
for k in (1, 2):
    d = big if k == 1 else big[big.label3 > 0]
    tr, te = d[d.split == 'train'], d[d.split == 'test']
    ytr = (tr.label3 > 0).values.astype(int) if k == 1 else (tr.label3 == 2).values.astype(int)
    yte = (te.label3 > 0).values.astype(int) if k == 1 else (te.label3 == 2).values.astype(int)
    for fs in ['pose', 'r3d', 'clip']:
        r, oof, p = b.evaluate('parzen', b.pipe(Parzen()), {'clf__h': [0.3, 0.6, 1.0, 2.0, 4.0], 'clf__nc': [5, 10, 20]},
                               tr[cols[fs]].values, ytr, te[cols[fs]].values, yte)
        r.update(stage=k, fset=fs, m_auc=fx.shortcut_row('x', ytr, oof, tr.t_duration_s.values)['m_auc_0.5'])
        rows.append(r)
        np.savez(os.path.join(OUT, 'preds', 's%d_%s_parzen.npz' % (k, fs)), oof=oof, te=p)
        print('S%d %-5s parzen  cv %.3f  m %.3f  test %.3f [%.2f-%.2f]  f1 %.3f  %s' % (k, fs, r['cv_auc'], r['m_auc'], r['test_auc'], r['ci_lo'], r['ci_hi'], r['test_f1'], r['params']), flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'parzen.csv'), index=False)
print('\nParzen window = class-conditional Gaussian kernel density in a whitened PCA space, Bayes rule with class priors; h = kernel width.')
