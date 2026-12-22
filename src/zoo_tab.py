import os
import pandas as pd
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
import baselines as b
import finalexp as fx
W = fx.W
S = fx.SEED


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
