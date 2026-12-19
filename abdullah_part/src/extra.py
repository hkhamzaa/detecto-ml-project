import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
import finalexp as fx, zoo_tab as zt

W = fx.W; OUT = os.path.join(W, 'results_final'); S = fx.SEED
big, cols = zt.table()
big['y1'] = (big.label3 > 0).astype(int); big['y2'] = (big.label3 == 2).astype(int)


def ent(p):
    p = np.asarray(p, float); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


print('=== Information theory (Week 6) ===')
rows = []
for k in (1, 2):
    d = big if k == 1 else big[big.label3 > 0]
    tr = d[d.split == 'train']; y = tr['y%d' % k].values
    hy = ent(np.bincount(y) / len(y))
    X = tr[cols['pose'] + ['t_duration_s']].fillna(tr[cols['pose'] + ['t_duration_s']].median())
    mi = mutual_info_classif(X.values, y, random_state=S) / np.log(2)
    for c, v in zip(X.columns, mi):
        rows.append(dict(stage=k, feature=c, mi_bits=v, frac_of_hy=v / hy))
    print('Stage %d: label entropy H(Y) = %.3f bits (n=%d)' % (k, hy, len(y)))
mi = pd.DataFrame(rows)
mi.to_csv(os.path.join(OUT, 'mutual_info.csv'), index=False)
for k in (1, 2):
    m = mi[mi.stage == k].sort_values('mi_bits', ascending=False)
    rk = int((m.feature.values == 't_duration_s').argmax()) + 1
    print('Stage %d top 8 by I(X;Y) in bits (duration rank %d of %d):' % (k, rk, len(m)))
    print(m.head(8)[['feature', 'mi_bits', 'frac_of_hy']].round(3).to_string(index=False))

print('\n=== Logistic regression by batch gradient descent from scratch (Weeks 2-4) ===')
print('Loss = mean negative log-likelihood (cross-entropy) + L2; same as maximum likelihood with a Gaussian prior.')


def gd_logreg(X, y, lr=0.5, lam=1e-3, it=600):
    w = np.zeros(X.shape[1]); b = 0.0; hist = []
    for _ in range(it):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        hist.append(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)) + 0.5 * lam * w @ w)
        w -= lr * (X.T @ (p - y) / len(y) + lam * w); b -= lr * np.mean(p - y)
    return w, b, np.array(hist)


fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
gdr = []
for k in (1, 2):
    d = big if k == 1 else big[big.label3 > 0]
    tr, te = d[d.split == 'train'], d[d.split == 'test']
    prep = make_pipeline(StandardScaler(), PCA(50, random_state=S), StandardScaler()).fit(tr[cols['clip']].values)
    Xtr, Xte = prep.transform(tr[cols['clip']].values), prep.transform(te[cols['clip']].values)
    ytr, yte = tr['y%d' % k].values, te['y%d' % k].values
    for lr in (0.05, 0.5, 2.0):
        w, bb, h = gd_logreg(Xtr, ytr, lr=lr)
        ax[k - 1].plot(h, label='lr=%g' % lr)
    w, bb, h = gd_logreg(Xtr, ytr, lr=1.0, it=20000)
    pg = 1 / (1 + np.exp(-(Xte @ w + bb)))
    sk = LogisticRegression(C=1 / (1e-3 * len(ytr)), max_iter=5000).fit(Xtr, ytr)
    ps = sk.predict_proba(Xte)[:, 1]
    gdr.append(dict(stage=k, gd_test_auc=roc_auc_score(yte, pg), sklearn_test_auc=roc_auc_score(yte, ps),
                    max_prob_gap=float(np.abs(pg - ps).max()), final_loss=h[-1]))
    ax[k - 1].set_title('Stage %d: GD on CLIP-PCA50' % k); ax[k - 1].set_xlabel('iteration'); ax[k - 1].set_ylabel('training loss')
    ax[k - 1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'gd_loss.png'), dpi=150); plt.close()
print(pd.DataFrame(gdr).round(4).to_string(index=False))

print('\n=== Probability calibration of the Stage 1 model (Week 4) ===')
d = big; tr, te = d[d.split == 'train'], d[d.split == 'test']
ytr, yte = tr.y1.values, te.y1.values
cv = StratifiedKFold(5, shuffle=True, random_state=S)
mods = {'clip logreg': LogisticRegression(C=0.1, max_iter=4000),
        'clip svm_lin (Platt)': SVC(kernel='linear', C=0.01, probability=True, random_state=S)}


def ece(y, p, nb=10):
    e = 0.0; q = np.linspace(0, 1, nb + 1)
    for a, b_ in zip(q[:-1], q[1:]):
        m = (p >= a) & (p < b_ if b_ < 1 else p <= b_)
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


fig, ax = plt.subplots(figsize=(4, 3.6)); ax.plot([0, 1], [0, 1], 'k--', lw=1)
cal = []
for nm, m in mods.items():
    pipe = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), m)
    oof = cross_val_predict(pipe, tr[cols['clip']].values, ytr, cv=cv, method='predict_proba')[:, 1]
    pt = pipe.fit(tr[cols['clip']].values, ytr).predict_proba(te[cols['clip']].values)[:, 1]
    for part, y, p in (('train OOF', ytr, oof), ('test', yte, pt)):
        cal.append(dict(model=nm, part=part, auc=roc_auc_score(y, p), brier=brier_score_loss(y, p), log_loss=log_loss(y, p), ece=ece(y, p)))
    q = np.linspace(0, 1, 11); mid = []; obs = []
    for a, b_ in zip(q[:-1], q[1:]):
        mm = (oof >= a) & (oof <= b_)
        if mm.sum() >= 5: mid.append(oof[mm].mean()); obs.append(ytr[mm].mean())
    ax.plot(mid, obs, 'o-', label=nm)
ax.set_xlabel('predicted P(anomalous)'); ax.set_ylabel('observed fraction'); ax.set_title('Reliability, Stage 1 (train OOF)'); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'reliability.png'), dpi=150); plt.close()
cal = pd.DataFrame(cal); cal.to_csv(os.path.join(OUT, 'calibration.csv'), index=False)
print(cal.round(3).to_string(index=False))
print('saved mutual_info.csv, gd_loss.png, reliability.png, calibration.csv')
