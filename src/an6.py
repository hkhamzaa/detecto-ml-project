import os, glob, importlib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import finalexp as fx
importlib.reload(fx)
OUT = os.path.join(fx.W, 'results_final')
P = os.path.join(OUT, 'preds')

parts = [pd.read_csv(f) for f in glob.glob(os.path.join(OUT, 'zoo_*.csv')) + [os.path.join(OUT, 'np_mlp.csv'), os.path.join(OUT, 'r3d18_ft.csv')] if os.path.exists(f)]
res = pd.concat(parts, ignore_index=True).drop_duplicates(['stage', 'fset', 'model'], keep='last')
res['key'] = res.apply(lambda r: 's%d_%s_%s' % (r.stage, r.fset, 'r3d18_ft' if r.model == 'r3d18_finetuned' else r.model), axis=1)
cols = ['stage', 'fset', 'model', 'cv_auc', 'm_auc', 'rho_dur', 'test_auc', 'ci_lo', 'ci_hi', 'm_auc_te', 'test_pr', 'test_brier', 'test_f1']
res[cols + ['key', 'params']].to_csv(os.path.join(OUT, 'master_table.csv'), index=False)

for k in (1, 2):
    y = np.load(os.path.join(P, 'y_s%d.npz' % k), allow_pickle=True)
    r = res[res.stage == k].copy()
    du = fx.shortcut_row('duration_only', y['ytr'], y['dtr'], y['dtr'])
    print('\n===== Stage %d =====' % k)
    print('duration only (raw length as score): cv %.3f  matched %.3f' % (du['auc'], du['m_auc_0.5']))
    print('\nBest model per feature set (chosen by CV AUC):')
    best = r.sort_values('cv_auc', ascending=False).groupby('fset').head(1)
    print(best[cols].round(3).sort_values('cv_auc', ascending=False).to_string(index=False))
    print('\nAll models, sorted by CV AUC:')
    print(r[cols].round(3).sort_values('cv_auc', ascending=False).to_string(index=False))
    print('\nCV-to-matched drop (cv_auc - m_auc), mean by feature set:')
    print((r.cv_auc - r.m_auc).groupby(r.fset).mean().round(3).to_string())

    top = best.iloc[0]
    tp = np.load(os.path.join(P, top.key + '.npz'))
    print('\nPaired bootstrap vs top model (%s / %s). OOF on 399/199 train clips and on test:' % (top.fset, top.model))
    for _, o in best.iloc[1:].iterrows():
        op = np.load(os.path.join(P, o.key + '.npz'))
        d1 = fx.paired_boot(y['ytr'], tp['oof'], op['oof'])
        d2 = fx.paired_boot(y['yte'], tp['te'], op['te'])
        print('  vs %-5s %-15s  OOF dAUC %+.3f [%+.3f,%+.3f] p=%.3f | test dAUC %+.3f [%+.3f,%+.3f] p=%.3f' % (o.fset, o.model, *d1, *d2))

    fig, ax = plt.subplots(figsize=(6, 5))
    for fs, g in r.groupby('fset'):
        ax.scatter(g.cv_auc, g.m_auc, label=fs, s=28)
    ax.scatter([du['auc']], [du['m_auc_0.5']], marker='X', s=120, c='k', label='duration only')
    ax.plot([0.4, 1], [0.4, 1], 'k:', lw=0.8); ax.axhline(0.5, color='grey', lw=0.6)
    ax.set_xlabel('CV AUC'); ax.set_ylabel('duration-matched AUC (|dt| < 0.5 s)')
    ax.set_title('Stage %d: does the score survive length matching?' % k); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'shortcut_audit_s%d.png' % k), dpi=140); plt.close()
print('\nsaved master_table.csv and shortcut_audit_s1/s2.png')
