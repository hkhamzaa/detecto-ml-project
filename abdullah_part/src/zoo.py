import os, time, importlib
import numpy as np, pandas as pd
from functools import reduce
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA, QuadraticDiscriminantAnalysis as QDA
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import baselines as b, finalexp as fx
importlib.reload(b); importlib.reload(fx)

W = fx.W
OUT = os.path.join(W, 'results_final'); os.makedirs(OUT + '/preds', exist_ok=True)
S = fx.SEED
SETS = os.environ.get('ZSETS', 'pose,r3d,clip,zs,fuse').split(',')
ONLY = os.environ.get('ZMODELS', '')


def zoo():
    return {
        'logreg': (b.pipe(LogisticRegression(max_iter=4000)), {'clf__C': [0.01, 0.1, 1]}),
        'lda': (b.pipe(LDA(solver='lsqr', shrinkage='auto')), {}),
        'qda': (b.pipe(QDA(), PCA(10, random_state=S)), {'clf__reg_param': [0.1, 0.5, 0.9]}),
        'gauss_nb': (b.pipe(GaussianNB()), {}),
        'knn': (b.pipe(KNeighborsClassifier(weights='distance')), {'clf__n_neighbors': [5, 15, 31]}),
        'tree': (b.pipe(DecisionTreeClassifier(random_state=S)), {'clf__max_depth': [3, 5], 'clf__min_samples_leaf': [5, 10]}),
        'forest': (b.pipe(RandomForestClassifier(n_estimators=300, random_state=S, n_jobs=-1)), {'clf__max_depth': [4, 8, None]}),
        'boost': (b.pipe(HistGradientBoostingClassifier(max_iter=200, random_state=S)), {'clf__max_depth': [2, 3], 'clf__learning_rate': [0.05, 0.1]}),
        'svm_lin': (b.pipe(SVC(kernel='linear', probability=True, random_state=S)), {'clf__C': [0.01, 0.1, 1]}),
        'svm_rbf': (b.pipe(SVC(kernel='rbf', probability=True, random_state=S)), {'clf__C': [0.1, 1, 10], 'clf__gamma': ['scale', 0.01]}),
        'mlp': (b.pipe(MLPClassifier(hidden_layer_sizes=(64,), max_iter=800, random_state=S)), {'clf__alpha': [1e-3, 1e-1, 1.0]}),
    }


def table():
    pose = pd.read_csv(os.path.join(W, 'features.csv'))
    keep = ['clip_path', 'label3', 'split', 't_duration_s']
    parts = {'pose': pose}
    for nm, f in [('r3d', 'embed_r3d18.csv'), ('clip', 'clip_emb.csv'), ('zs', 'clip_zs.csv')]:
        p = os.path.join(W, f)
        if os.path.exists(p):
            parts[nm] = pd.read_csv(p)
    cols = {nm: [c for c in d.columns if c.startswith('f_')] for nm, d in parts.items()}
    big = reduce(lambda a, c: a.merge(c[['clip_path'] + [x for x in c.columns if x.startswith('f_')]], on='clip_path'),
                 [parts[k] for k in parts if k != 'pose'], pose[keep + cols['pose']])
    cols['fuse'] = sum([cols[k] for k in cols], [])
    return big, cols


big, cols = table()
print('clips', len(big), '| sets', {k: len(v) for k, v in cols.items()})
rows = []
for k in (1, 2):
    d = big if k == 1 else big[big.label3 > 0]
    tr, te = d[d.split == 'train'], d[d.split == 'test']
    ytr = (tr.label3 > 0).values.astype(int) if k == 1 else (tr.label3 == 2).values.astype(int)
    yte = (te.label3 > 0).values.astype(int) if k == 1 else (te.label3 == 2).values.astype(int)
    np.savez(os.path.join(OUT, 'preds', 'y_s%d.npz' % k), ytr=ytr, yte=yte, dtr=tr.t_duration_s.values, dte=te.t_duration_s.values,
             ptr=tr.clip_path.values, pte=te.clip_path.values)
    for st in SETS:
        if st not in cols:
            print('skip set', st); continue
        Xtr, Xte = tr[cols[st]].values, te[cols[st]].values
        for nm, (est, grid) in zoo().items():
            if ONLY and nm not in ONLY.split(','):
                continue
            t0 = time.time()
            r, oof, p = b.evaluate(nm, est, grid, Xtr, ytr, Xte, yte)
            sc = fx.shortcut_row(nm, ytr, oof, tr.t_duration_s.values)
            r.update(stage=k, fset=st, m_auc=sc['m_auc_0.5'], m_auc_te=fx.matched_auc(yte, p, te.t_duration_s.values, 1.0)[0],
                     rho_dur=sc['rho_dur'], secs=round(time.time() - t0, 1))
            rows.append(r)
            np.savez(os.path.join(OUT, 'preds', 's%d_%s_%s.npz' % (k, st, nm)), oof=oof, te=p)
            print('s%d %-5s %-8s cv %.3f  m %.3f  test %.3f [%.2f-%.2f]  f1 %.3f  %ss' % (
                k, st, nm, r['cv_auc'], r['m_auc'], r['test_auc'], r['ci_lo'], r['ci_hi'], r['test_f1'], r['secs']), flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, 'zoo_%s.csv' % '_'.join(SETS)), index=False)
res = pd.DataFrame(rows)
print('\nBEST PER STAGE x SET (by CV AUC):')
best = res.sort_values('cv_auc', ascending=False).groupby(['stage', 'fset']).head(1)
print(best[['stage', 'fset', 'model', 'cv_auc', 'm_auc', 'test_auc', 'ci_lo', 'ci_hi', 'test_f1']].round(3).sort_values(['stage', 'cv_auc'], ascending=[True, False]).to_string(index=False))
