import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.size': 8})
lab = ['Normal', 'Violence', 'Weaponized']
cms = {'Scene-grouped CV (5 repeats, summed)': np.array([[1084, 62, 84], [36, 377, 142], [68, 93, 459]]),
       'Official test split (82 clips)': np.array([[46, 0, 0], [1, 7, 4], [6, 4, 14]])}
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
for a, (t, cm) in zip(ax, cms.items()):
    r = cm / cm.sum(1, keepdims=True)
    a.imshow(r, cmap='Blues', vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            a.text(j, i, '%d\n(%.0f%%)' % (cm[i, j], 100 * r[i, j]), ha='center', va='center', color='white' if r[i, j] > 0.55 else 'black', fontsize=7)
    a.set_xticks(range(3)); a.set_xticklabels(lab, rotation=20, ha='right'); a.set_yticks(range(3)); a.set_yticklabels(lab)
    a.set_xlabel('predicted'); a.set_ylabel('true'); a.set_title(t, fontsize=8)
plt.tight_layout(); plt.savefig('results_final/cascade_confusion.png', dpi=300)
print('ok')
