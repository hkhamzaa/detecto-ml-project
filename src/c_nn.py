import os, importlib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
import npmlp, baselines as b, finalexp as fx, zoo_tab as zt
importlib.reload(npmlp); importlib.reload(b); importlib.reload(fx); importlib.reload(zt)
OUT = os.path.join(fx.W, 'results_final'); os.makedirs(OUT + '/preds', exist_ok=True)

print('Gradient check (relative error, should be < 1e-6):')
for nm, rel in npmlp.grad_check():
    print('  %-3s %.2e' % (nm, rel))

big, cols = zt.table()
cv = StratifiedKFold(5, shuffle=True, random_state=fx.SEED)
rows, curves = [], {}
SETS = [s for s in os.environ.get('NNSETS', 'pose,r3d,clip').split(',') if s in cols]
for k in (1, 2):
    d = big if k == 1 else big[big.label3 > 0]
    tr, te = d[d.split == 'train'], d[d.split == 'test']
    ytr = (tr.label3 > 0).values.astype(int) if k == 1 else (tr.label3 == 2).values.astype(int)
    yte = (te.label3 > 0).values.astype(int) if k == 1 else (te.label3 == 2).values.astype(int)
    for st in SETS:
        Xtr, Xte = tr[cols[st]].values, te[cols[st]].values
        sweep = []
        for h in [2, 4, 8, 16, 32, 64, 128, 256]:
            est = b.pipe(npmlp.NpMlp(h=h, lam=1e-3, lr=1e-2, ep=300))
            oof = cross_val_predict(est, Xtr, ytr, cv=cv, method='predict_proba')[:, 1]
            est.fit(Xtr, ytr)
            sweep.append(dict(h=h, train_auc=roc_auc_score(ytr, est.predict_proba(Xtr)[:, 1]), cv_auc=roc_auc_score(ytr, oof)))
        sw = pd.DataFrame(sweep); curves[(k, st)] = sw
        print('\nStage %d %s  hidden-size sweep:' % (k, st)); print(sw.round(3).to_string(index=False))
        r, oof, p = b.evaluate('np_mlp', b.pipe(npmlp.NpMlp(ep=300)), {'clf__h': [8, 32, 128], 'clf__lam': [1e-3, 1e-1]}, Xtr, ytr, Xte, yte)
        r.update(stage=k, fset=st, m_auc=fx.shortcut_row('x', ytr, oof, tr.t_duration_s.values)['m_auc_0.5'])
        rows.append(r)
        np.savez(os.path.join(OUT, 'preds', 's%d_%s_np_mlp.npz' % (k, st)), oof=oof, te=p)
        print('  tuned np_mlp: cv %.3f  m %.3f  test %.3f [%.2f-%.2f] f1 %.3f  %s' % (r['cv_auc'], r['m_auc'], r['test_auc'], r['ci_lo'], r['ci_hi'], r['test_f1'], r['params']))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'np_mlp.csv'), index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for (k, st), sw in curves.items():
    a = ax[k - 1]
    l, = a.plot(sw.h, sw.cv_auc, 'o-', label='%s CV' % st)
    a.plot(sw.h, sw.train_auc, '--', color=l.get_color(), alpha=0.6, label='%s train' % st)
for k, a in zip((1, 2), ax):
    a.set_xscale('log', base=2); a.set_xlabel('hidden units'); a.set_ylabel('AUC'); a.set_title('Stage %d: capacity vs AUC' % k); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'mlp_capacity.png'), dpi=130)
print('saved mlp_capacity.png')
