import pandas as pd
z = pd.read_csv('/kaggle/working/clip_zs.csv')
e = pd.read_csv('/kaggle/working/clip_emb.csv')
print('clip_emb.csv', e.shape, '| clip_zs.csv', z.shape)
print('Mean zero-shot probability per class (0 = Normal, 1 = Violence, 2 = Weaponized):')
print(z.groupby('label3')[[c for c in z.columns if c.endswith('_mean')]].mean().round(3).to_string())
