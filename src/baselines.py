import os
from functools import partial
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             precision_recall_fscore_support, roc_curve, precision_recall_curve)

SEED = 42
BINS = [0, 4.5, 7.0, 99]


def pipe(clf, sel=None):
    steps = [('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]
    if sel is not None:
        steps.append(('sel', sel))
    return Pipeline(steps + [('clf', clf)])


def model_zoo():
    mi = SelectKBest(partial(mutual_info_classif, random_state=SEED))
    return {
        'logreg': (pipe(LogisticRegression(max_iter=2000)), {'clf__C': [0.01, 0.1, 1, 10]}),
        'logreg_mi': (pipe(LogisticRegression(max_iter=2000), mi),
                      {'sel__k': [5, 10, 20, 'all'], 'clf__C': [0.1, 1]}),
        'gauss_nb': (pipe(GaussianNB()), {}),
        'knn': (pipe(KNeighborsClassifier()),
                {'clf__n_neighbors': [3, 5, 9, 15], 'clf__weights': ['uniform', 'distance']}),
        'tree': (pipe(DecisionTreeClassifier(random_state=SEED)),
                 {'clf__max_depth': [2, 3, 4, 6], 'clf__min_samples_leaf': [2, 5, 10]}),
        'forest': (pipe(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
                   {'clf__max_depth': [3, 6, None]}),
    }


def recall_first_threshold(oof, y, target=0.90):
    pos = (y == 1).sum()
    for t in np.sort(np.unique(oof))[::-1]:
        if ((oof >= t) & (y == 1)).sum() / pos >= target:
            return float(t)
    return float(oof.min())


def boot_auc(y, p, n=1000):
    rng = np.random.RandomState(SEED)
    out = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            out.append(roc_auc_score(y[i], p[i]))
    return np.percentile(out, [2.5, 97.5])


def evaluate(name, est, grid, Xtr, ytr, Xte, yte):
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)
    gs = GridSearchCV(est, grid, scoring='roc_auc', cv=inner, n_jobs=-1)
    oof = cross_val_predict(gs, Xtr, ytr, cv=outer, method='predict_proba')[:, 1]
    gs.fit(Xtr, ytr)
    p = gs.predict_proba(Xte)[:, 1]
    thr = recall_first_threshold(oof, ytr)
    pr, rc, f1, _ = precision_recall_fscore_support(yte, (p >= thr).astype(int), average='binary', zero_division=0)
    lo, hi = boot_auc(yte, p)
    row = dict(model=name, cv_auc=roc_auc_score(ytr, oof), cv_pr=average_precision_score(ytr, oof),
               test_auc=roc_auc_score(yte, p), ci_lo=lo, ci_hi=hi, test_pr=average_precision_score(yte, p),
               test_brier=brier_score_loss(yte, p), thr=thr, test_prec=pr, test_rec=rc, test_f1=f1,
               params=str(gs.best_params_))
    return row, oof, p


def binned_auc(dur, y, score, label):
    print('  duration-binned AUC (%s):' % label)
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (dur >= lo) & (dur < hi)
        n1, n0 = int((y[m] == 1).sum()), int((y[m] == 0).sum())
        a = roc_auc_score(y[m], score[m]) if min(n0, n1) >= 8 else float('nan')
        print('    %4.1f-%4.1fs  pos %3d  neg %3d  AUC %s' % (lo, hi, n1, n0, 'n/a (too few)' if np.isnan(a) else '%.3f' % a))


def run_stage(title, df, ylab, fcols, out_dir):
    print('\n=== %s ===' % title)
    tr, te = df[df.split == 'train'], df[df.split == 'test']
    ytr, yte = tr[ylab].values.astype(int), te[ylab].values.astype(int)
    print('train n=%d pos=%.3f | test n=%d pos=%.3f (PR-AUC floor = prevalence)' % (len(tr), ytr.mean(), len(te), yte.mean()))
    rows, curves, oofs = [], {}, {}
    Xtr, Xte = tr[fcols].values, te[fcols].values
    for name, (est, grid) in model_zoo().items():
        r, oof, p = evaluate(name, est, grid, Xtr, ytr, Xte, yte)
        rows.append(r); curves[name] = p; oofs[name] = oof
    dcols = ['t_duration_s']
    r, oof_d, p_d = evaluate('DURATION_ONLY', pipe(LogisticRegression(max_iter=2000)), {},
                             tr[dcols].values, ytr, te[dcols].values, yte)
    rows.append(r); curves['DURATION_ONLY'] = p_d
    for base in ['logreg', 'forest']:
        est, grid = model_zoo()[base]
        r, _, _ = evaluate(base + '+duration', est, grid, tr[fcols + dcols].values, ytr, te[fcols + dcols].values, yte)
        rows.append(r)
    res = pd.DataFrame(rows).round(3)
    os.makedirs(out_dir, exist_ok=True)
    res.to_csv(os.path.join(out_dir, title.split(':')[0].replace(' ', '_').lower() + '_results.csv'), index=False)
    print(res.drop(columns=['params']).to_string(index=False))
    best = res[res.model.isin(oofs)].sort_values('cv_auc', ascending=False).iloc[0].model
    print('best feature-only model by nested CV AUC:', best)
    dur = tr['t_duration_s'].values
    binned_auc(dur, ytr, oofs[best], best + ' (features only)')
    binned_auc(dur, ytr, oof_d, 'duration only')
    Xi = SimpleImputer(strategy='median').fit_transform(Xtr)
    mi = pd.Series(mutual_info_classif(Xi, ytr, random_state=SEED), index=fcols).sort_values(ascending=False)
    print('top mutual-information features:\n', mi.head(8).round(3).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in curves.items():
        fpr, tpr, _ = roc_curve(yte, p); ax[0].plot(fpr, tpr, label=name, ls='--' if name == 'DURATION_ONLY' else '-')
        pr_, rc_, _ = precision_recall_curve(yte, p); ax[1].plot(rc_, pr_, label=name, ls='--' if name == 'DURATION_ONLY' else '-')
    ax[0].plot([0, 1], [0, 1], 'k:', lw=0.8); ax[0].set_title(title + ' ROC (test)'); ax[0].legend(fontsize=7)
    ax[1].axhline(yte.mean(), color='k', ls=':', lw=0.8); ax[1].set_title('PR (test)')
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, title.split(':')[0].replace(' ', '_').lower() + '_curves.png'), dpi=130); plt.show()
    return res


def run_all(features_csv, out_dir='/kaggle/working/results'):
    df = pd.read_csv(features_csv)
    fcols = [c for c in df.columns if c.startswith('f_')]
    print('rows', len(df), '| feature columns', len(fcols))
    df['y_stage1'] = (df.label3 > 0).astype(int)
    s1 = run_stage('Stage1: Normal vs Anomalous', df, 'y_stage1', fcols, out_dir)
    an = df[df.label3 > 0].copy()
    an['y_stage2'] = (an.label3 == 2).astype(int)
    s2 = run_stage('Stage2: Violence vs Weaponized (1=Weaponized)', an, 'y_stage2', fcols, out_dir)
    return s1, s2
