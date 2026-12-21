import os, importlib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score, accuracy_score, roc_curve
import finalexp as fx, zoo_tab as zt
importlib.reload(fx); importlib.reload(zt)
OUT = os.path.join(fx.W, 'results_final'); P = os.path.join(OUT, 'preds'); S = fx.SEED
mt = pd.read_csv(os.path.join(OUT, 'master_table.csv'))
big, cols = zt.table()
feat = pd.read_csv(os.path.join(fx.W, 'features.csv')).set_index('clip_path')


def best(k, fset=None, sklearn_only=False):
    r = mt[mt.stage == k]
    if fset: r = r[r.fset == fset]
    if sklearn_only: r = r[r.fset != 'video']
    return r.sort_values('cv_auc', ascending=False).iloc[0]


print('=== Learning curves (bias vs variance, Week 5) ===')
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
zoo = zt.zoo()
for k in (1, 2):
    d = big[big.split == 'train'] if k == 1 else big[(big.split == 'train') & (big.label3 > 0)]
    y = (d.label3 > 0).values.astype(int) if k == 1 else (d.label3 == 2).values.astype(int)
    for fs in [f for f in ['pose', 'clip', 'fuse'] if f in set(mt.fset)]:
        b_ = best(k, fs)
        import ast, npmlp, baselines as bl
        from sklearn.base import clone
        est = clone(zoo[b_.model][0]) if b_.model in zoo else bl.pipe(npmlp.NpMlp(ep=300))
        if isinstance(b_.params, str): est.set_params(**ast.literal_eval(b_.params))
        sz, trs, vas = learning_curve(est, d[cols[fs]].values, y, cv=StratifiedKFold(5, shuffle=True, random_state=S),
                                      train_sizes=np.linspace(0.2, 1.0, 5), scoring='roc_auc', n_jobs=-1, shuffle=True, random_state=S)
        l, = ax[k - 1].plot(sz, vas.mean(1), 'o-', label='%s %s CV' % (fs, b_.model))
        ax[k - 1].plot(sz, trs.mean(1), '--', color=l.get_color(), alpha=0.6)
        print('S%d %-5s %-8s train AUC %s | CV AUC %s | gap at full size %.3f' % (k, fs, b_.model, np.round(trs.mean(1), 3), np.round(vas.mean(1), 3), trs.mean(1)[-1] - vas.mean(1)[-1]))
    ax[k - 1].set_title('Stage %d learning curves (dashed = train)' % k); ax[k - 1].set_xlabel('training clips'); ax[k - 1].set_ylabel('AUC'); ax[k - 1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'learning_curves.png'), dpi=140); plt.close()

print('\n=== Slice analysis of the best Stage 1 model (OOF on train) ===')
b1 = best(1)
y1 = np.load(os.path.join(P, 'y_s1.npz'), allow_pickle=True)
o1 = np.load(os.path.join(P, b1.key + '.npz'))
tg = feat.loc[y1['ptr'], ['t_n_persons_mean', 't_kp_conf_mean', 't_luma_mean']].reset_index(drop=True)
tg['y'], tg['p'], tg['dur'] = y1['ytr'], o1['oof'], y1['dtr']
thr = float(np.quantile(tg.p[tg.y == 1], 0.10))
tg['pred'] = (tg.p >= thr).astype(int)
print('model: %s / %s, threshold for 90%% OOF recall = %.3f' % (b1.fset, b1.model, thr))
rows = []
for tag, cuts, labs in [('t_n_persons_mean', [0, 1.5, 3.5, 99], ['few <1.5', 'some 1.5-3.5', 'crowd >=3.5']), ('t_luma_mean', None, ['dark', 'mid', 'bright']),
                        ('t_kp_conf_mean', None, ['low', 'mid', 'high']), ('dur', [0, 4.5, 7, 99], ['short <4.5s', 'mid 4.5-7s', 'long >7s'])]:
    g = pd.cut(tg[tag], cuts, labels=labs, right=False) if cuts else pd.qcut(tg[tag], 3, labels=labs)
    for lv, d in tg.groupby(g, observed=True):
        n1, n0 = int(d.y.sum()), int((1 - d.y).sum())
        rows.append(dict(slice=tag.replace('t_', '').replace('_mean', ''), bin=lv, n=len(d), pos=n1, neg=n0,
                         auc=roc_auc_score(d.y, d.p) if min(n0, n1) >= 8 else np.nan,
                         miss=((d.pred == 0) & (d.y == 1)).sum() / max(n1, 1), false_alarm=((d.pred == 1) & (d.y == 0)).sum() / max(n0, 1)))
sl = pd.DataFrame(rows); sl.to_csv(os.path.join(OUT, 'slices_best.csv'), index=False)
print(sl.round(3).to_string(index=False))

print('\n=== Worst failures (train OOF, best Stage 1 model) ===')
tg['clip'] = [os.path.basename(c) for c in y1['ptr']]
tg['label3'] = feat.loc[y1['ptr'], 'label3'].values
fn = tg[(tg.y == 1)].sort_values('p').head(8); fp = tg[(tg.y == 0)].sort_values('p', ascending=False).head(8)
print('Missed anomalies (lowest score):'); print(fn[['clip', 'label3', 'p', 'dur', 't_n_persons_mean', 't_luma_mean']].round(2).to_string(index=False))
print('False alarms (highest score on normal clips):'); print(fp[['clip', 'p', 'dur', 't_n_persons_mean', 't_luma_mean']].round(2).to_string(index=False))

print('\n=== End-to-end 3-class cascade on the TEST set ===')
b2 = best(2)
y2 = np.load(os.path.join(P, 'y_s2.npz'), allow_pickle=True)
o2 = np.load(os.path.join(P, b2.key + '.npz'))
s2_oof = pd.Series(o2['oof'], index=y2['ptr']); s2_te = pd.Series(o2['te'], index=y2['pte'])
f, t, th = roc_curve(y2['ytr'], o2['oof']); thr2 = th[np.argmax(t - f)]
ft = pd.read_csv(os.path.join(fx.W, 'ft_preds.csv')).set_index('clip_path') if b2.fset == 'video' else None


def s2_score(paths, te=True):
    if b2.fset == 'video':
        q = ft.loc[paths]; return (q.p_weap / (q.p_viol + q.p_weap + 1e-9)).values
    return s2_te.reindex(paths).values


pte = y1['pte']; lab = feat.loc[pte, 'label3'].values
s1 = o1['te']; anom = s1 >= thr
pred = np.zeros(len(pte), int)
if b2.fset == 'video':
    s2all = s2_score(pte)
else:
    import ast, npmlp, baselines as bl
    from sklearn.base import clone
    d2 = big[(big.split == 'train') & (big.label3 > 0)]
    est = clone(zt.zoo()[b2.model][0]) if b2.model in zt.zoo() else bl.pipe(npmlp.NpMlp(ep=300))
    est.set_params(**ast.literal_eval(b2.params))
    est.fit(d2[cols[b2.fset]].values, (d2.label3 == 2).astype(int).values)
    s2all = est.predict_proba(big.set_index('clip_path').loc[pte, cols[b2.fset]].values)[:, 1]
pred[anom] = np.where(s2all[anom] >= thr2, 2, 1)
cm = confusion_matrix(lab, pred, labels=[0, 1, 2])
print('Stage 1: %s/%s (thr %.3f) -> Stage 2: %s/%s (thr %.3f, Youden on OOF)' % (b1.fset, b1.model, thr, b2.fset, b2.model, thr2))
print('confusion (rows true N/V/W, cols predicted):'); print(pd.DataFrame(cm, index=['Normal', 'Violence', 'Weaponized'], columns=['Normal', 'Violence', 'Weaponized']).to_string())
print('accuracy %.3f | macro-F1 %.3f | anomaly recall %.3f | false alarm rate %.3f' % (
    accuracy_score(lab, pred), f1_score(lab, pred, average='macro'), ((pred > 0) & (lab > 0)).sum() / (lab > 0).sum(), ((pred > 0) & (lab == 0)).sum() / (lab == 0).sum()))
pd.DataFrame(cm).to_csv(os.path.join(OUT, 'cascade_confusion.csv'))
print('saved learning_curves.png, slices_best.csv, cascade_confusion.csv')
