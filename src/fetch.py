import os, glob, shutil, kagglehub
W = '/kaggle/working'
need = ['features.csv', 'features_30.csv', 'manifest.csv', 'embed_r3d18.csv', 'posefeat.py', 'baselines.py']
p = kagglehub.notebook_output_download('hkhamza/cctv-anomaly-part1')
print('downloaded to', p)
for f in need:
    hits = glob.glob(os.path.join(p, '**', f), recursive=True)
    if hits:
        shutil.copy(hits[0], os.path.join(W, f))
    print(f, 'OK' if os.path.exists(os.path.join(W, f)) else 'MISSING')
import pandas as pd
m = pd.read_csv(os.path.join(W, 'manifest.csv'))
print('manifest rows', len(m), '| first clip exists:', os.path.exists(m.clip_path.iloc[0]))
