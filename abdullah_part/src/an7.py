import os, importlib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, adjusted_rand_score
import finalexp as fx, zoo_tab as zt
importlib.reload(fx); importlib.reload(zt)
OUT = os.path.join(fx.W, 'results_final'); S = fx.SEED
big, cols = zt.table()
tr, te = big[big.split == 'train'], big[big.split == 'test']
cv = StratifiedKFold(5, shuffle=True, random_state=S)

print('=== PCA (Week 15) ===')
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for st in ['pose', 'r3d', 'clip']:
    X = make_pipeline(SimpleImputer(strategy='median'), StandardScaler()).fit_transform(tr[cols[st]].values)
    ev = PCA(random_state=S).fit(X).explained_variance_ratio_.cumsum()
    n90 = int(np.searchsorted(ev, 0.90) + 1)
    ax[0].plot(np.arange(1, len(ev) + 1), ev, label='%s (90%% at %d of %d)' % (st, n90, len(ev)))
    print('%-5s dims %4d | components for 90%% variance: %d' % (st, len(ev), n90))
ax[0].set_xscale('log'); ax[0].set_xlabel('components'); ax[0].set_ylabel('cumulative explained variance'); ax[0].legend(fontsize=8); ax[0].set_title('PCA spectrum')

rows = []
for k in (1, 2):
    d = tr if k == 1 else tr[tr.label3 > 0]
    y = (d.label3 > 0).values.astype(int) if k == 1 else (d.label3 == 2).values.astype(int)
    for st in ['pose', 'r3d', 'clip']:
        for n in [2, 5, 10, 20, 50, 100, 200]:
            if n > min(len(cols[st]), len(d) * 0.8):
                continue
            est = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), PCA(n, random_state=S), LogisticRegression(C=0.1, max_iter=4000))
            oof = cross_val_predict(est, d[cols[st]].values, y, cv=cv, method='predict_proba')[:, 1]
            rows.append(dict(stage=k, fset=st, n=n, cv_auc=roc_auc_score(y, oof), m_auc=fx.matched_auc(y, oof, d.t_duration_s.values)[0]))
pc = pd.DataFrame(rows); pc.to_csv(os.path.join(OUT, 'pca_curve.csv'), index=False)
print('\nCV AUC of PCA(n) + logistic regression:')
print(pc.pivot_table(index=['stage', 'fset'], columns='n', values='cv_auc').round(3).to_string())
for k in (1, 2):
    for st, g in pc[pc.stage == k].groupby('fset'):
        ax[1].plot(g.n, g.cv_auc, 'o-' if k == 1 else 's--', label='S%d %s' % (k, st))
ax[1].set_xscale('log'); ax[1].set_xlabel('PCA components'); ax[1].set_ylabel('CV AUC'); ax[1].legend(fontsize=7); ax[1].set_title('Accuracy vs dimensions')
Z = PCA(2, random_state=S).fit_transform(StandardScaler().fit_transform(tr[cols['clip']].values))
sc = ax[2].scatter(Z[:, 0], Z[:, 1], c=tr.t_duration_s, cmap='viridis', s=14)
for c, mk in zip([0, 1, 2], ['o', '^', 's']):
    m = tr.label3.values == c
    ax[2].scatter(Z[m, 0], Z[m, 1], facecolors='none', edgecolors='r' if c else 'k', marker=mk, s=30, lw=0.5, label=['Normal', 'Violence', 'Weaponized'][c])
plt.colorbar(sc, ax=ax[2], label='clip length (s)'); ax[2].legend(fontsize=7); ax[2].set_title('CLIP features, first 2 PCs')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'pca.png'), dpi=140); plt.close()
for st in ['pose', 'r3d', 'clip']:
    X = make_pipeline(SimpleImputer(strategy='median'), StandardScaler()).fit_transform(tr[cols[st]].values)
    z = PCA(5, random_state=S).fit_transform(X)
    print('%-5s |corr(PC_i, clip length)| for PC1-5:' % st, np.round([abs(np.corrcoef(z[:, i], tr.t_duration_s)[0, 1]) for i in range(5)], 2))

print('\n=== Unsupervised anomaly detection, trained on NORMAL clips only (Week 14) ===')
yte = (te.label3 > 0).values.astype(int)
urows = []
for st in ['pose', 'r3d', 'clip']:
    pre = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), PCA(10, random_state=S)).fit(tr[tr.label3 == 0][cols[st]].values)
    Zn, Zt = pre.transform(tr[tr.label3 == 0][cols[st]].values), pre.transform(te[cols[st]].values)
    for g in [1, 2, 4]:
        gm = GaussianMixture(g, covariance_type='full', random_state=S, reg_covar=1e-3).fit(Zn)
        s = -gm.score_samples(Zt)
        urows.append(dict(fset=st, method='GMM k=%d' % g, test_auc=roc_auc_score(yte, s), m_auc_te=fx.matched_auc(yte, s, te.t_duration_s.values, 1.0)[0]))
    for kk in [3, 8]:
        km = KMeans(kk, n_init=10, random_state=S).fit(Zn)
        s = km.transform(Zt).min(1)
        urows.append(dict(fset=st, method='k-means dist k=%d' % kk, test_auc=roc_auc_score(yte, s), m_auc_te=fx.matched_auc(yte, s, te.t_duration_s.values, 1.0)[0]))
ur = pd.DataFrame(urows); ur.to_csv(os.path.join(OUT, 'unsupervised.csv'), index=False)
print('Stage 1 test AUC with no anomaly labels used in training:')
print(ur.round(3).to_string(index=False))

print('\nk-means (k=3) on all train clips vs true 3 classes, adjusted Rand index:')
for st in ['pose', 'r3d', 'clip']:
    Z = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), PCA(10, random_state=S)).fit_transform(tr[cols[st]].values)
    lab = KMeans(3, n_init=10, random_state=S).fit_predict(Z)
    print('  %-5s ARI %.3f | cluster sizes %s' % (st, adjusted_rand_score(tr.label3, lab), np.bincount(lab).tolist()))

print('\n=== Leakage check: near-duplicate clips across train and test ===')
E = lambda d: (lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))(d[cols['clip']].values)
sim = E(te) @ E(tr).T
nn = sim.max(1); nn_j = sim.argmax(1)
same = tr.label3.values[nn_j] == te.label3.values
for t in [0.90, 0.95, 0.98]:
    m = nn >= t
    print('  test clips with a train neighbour of cosine >= %.2f: %d of %d (same label: %d)' % (t, m.sum(), len(te), (m & same).sum()))
trs = E(tr) @ E(tr).T; np.fill_diagonal(trs, -1)
print('  median nearest-neighbour cosine: test->train %.3f | train->train %.3f' % (np.median(nn), np.median(trs.max(1))))
lk = te[['clip_path', 'label3']].copy(); lk['nn_cos'] = nn; lk['nn_train'] = tr.clip_path.values[nn_j]; lk['nn_label'] = tr.label3.values[nn_j]
lk.sort_values('nn_cos', ascending=False).to_csv(os.path.join(OUT, 'leakage_nn.csv'), index=False)
print('saved pca.png, pca_curve.csv, unsupervised.csv, leakage_nn.csv')
