import json, os, base64
CH = os.environ.get('DW', '/kaggle/working').rstrip('/') + '/'
L = CH + 'logs/'
I = CH + 'results_final/'


def src(f):
    return open(CH + f).read()


def md(t):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': t.strip('\n')}


def code(t, log=None, imgs=()):
    outs = []
    if log and os.path.exists(L + log):
        txt = open(L + log).read()
        txt = '\n'.join(l for l in txt.replace('\r', '\n').split('\n') if 'Warning' not in l and 'warnings.warn' not in l and l.strip() != '' or True)
        outs.append({'output_type': 'stream', 'name': 'stdout', 'text': txt})
    for im in imgs:
        if os.path.exists(I + im):
            outs.append({'output_type': 'display_data', 'metadata': {}, 'data': {'image/png': base64.b64encode(open(I + im, 'rb').read()).decode(), 'text/plain': '<Figure>'}})
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': outs, 'source': t.strip('\n')}


def wf(f):
    return code('%%writefile ' + f + '\n' + src(f))


def show(*ims):
    return code('from IPython.display import Image, display\n' + '\n'.join("display(Image('/kaggle/working/results_final/%s'))" % i for i in ims), imgs=ims)


def nb(cells):
    return {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}


RESTORE = '''import os, glob, shutil, pandas as pd
W = '/kaggle/working'
for f in ['features.csv', 'features_30.csv', 'manifest.csv', 'embed_r3d18.csv', 'weapon_feats.csv', 'weapon_feats2.csv',
          'clip_emb.csv', 'clip_zs.csv', 'crop_emb.csv', 'crop_zs.csv', 'ft_preds.csv', 'posefeat.py', 'baselines.py']:
    dst = os.path.join(W, f)
    if not os.path.exists(dst):
        hits = glob.glob(f'/kaggle/input/**/{f}', recursive=True)
        if hits:
            shutil.copy(hits[0], dst)
    print(f, 'OK' if os.path.exists(dst) else 'MISSING')
os.chdir(W)'''

cells = [
    md('''# Part 2: Final paper experiments
Everything below builds on Part 1 (`features.csv`, `embed_r3d18.csv`, `posefeat.py`, `baselines.py`).

| Chunk | What | Course week |
|---|---|---|
| 1 | Duration-matched AUC: a shortcut test | 5 |
| 2 | Weapon detector features (YOLO-World) | — |
| 3 | CLIP image features + zero-shot scores | — |
| 4 | Fine-tuned R3D-18 (**separate notebook** `cctv-finetune`) | 12-13 |
| 5 | Full model comparison on 5 feature sets | 3, 4, 6, 7, 8, 10, 11, 12 |
| 6 | Neural network from scratch in NumPy | 12-13 |
| 6b | Parzen window classifier | 8 |
| 7 | Shortcut audit of every model + significance | 5 |
| 8 | PCA, clustering, leakage check | 14-15 |
| 9 | Learning curves, error analysis, 3-class cascade | 5 |
| 9b | Scene-grouped cross-validation (leakage) | 5 |
| 10 | Imbalance study, deployment and drift | 4, 7, 16 |
| 11 | Person-crop CLIP features | — |
| 12 | Robust final evaluation + improved cascade | 5 |
| 13 | Mutual information, gradient descent, calibration | 2, 3, 4, 6 |

Each experiment is a small `.py` file written with `%%writefile`, then run with `!python`, so a crash in one chunk never breaks the others.
Settings: GPU T4, Internet ON, inputs = SCVD dataset + the output of the Part 1 notebook `cctv-anomaly-part1` (Add Input → Notebooks).'''),
    md('## 0. Setup\nCopies the saved Part 1 files from the attached inputs into the working folder, so nothing is re-extracted.'),
    code(RESTORE),
    code('!pip install -q ultralytics git+https://github.com/ultralytics/CLIP.git'),

    md('''# Chunk 1: Duration-matched AUC (the shortcut test)
Normal AUC compares every anomalous clip with every normal clip, so a model can win just because anomalous clips are longer.
**Matched AUC** only compares pairs whose lengths are almost equal (within 0.25, 0.5 or 1 s). Length gives no help inside those pairs.
- a pure length model should fall to about 0.5
- a model that learned content keeps its score

`rho_dur` = how strongly a model's score follows clip length inside each class (0 = not at all, 1 = completely).'''),
    wf('finalexp.py'),
    wf('c1.py'),
    code('!python c1.py', 'c1.txt'),
    md('''**Reading:** duration-only drops from 0.94 to about 0.54 (chance) on matched pairs, so the test works. The pose forest (0.79) and the frozen R3D-18 (0.92) keep their scores, so they learned more than length.'''),

    md('''# Chunk 2: Weapon features (YOLO-World)
Stage 2 asks "is there a weapon?", which is about an object, not movement. We tried an open-vocabulary detector as a separate cue.
- **v1:** yolov8s-worldv2, 640 px, 16 frames per clip
- **v2:** yolov8l-worldv2, 1280 px, plus zoomed person crops, no score cut-off, more prompts'''),
    wf('weapfeat.py'),
    code('''import weapfeat as wf
mdl, scan = wf.make_world()
wf.run('/kaggle/working/manifest.csv', '/kaggle/working/weapon_feats.csv', scan)'''),
    wf('w2run.py'),
    code('!python w2run.py'),
    md('### Do the weapon features help? (train clips only)'),
    wf('c25.py'),
    code('!WFILE=weapon_feats.csv python c25.py', 'c25_v1.txt'),
    code('!WFILE=weapon_feats2.csv python c25.py', 'c25.txt'),
    md('''**Reading:** both versions are at chance (single-feature AUC about 0.5). In 1280x720 wide-angle CCTV, a gun is a few pixels and often blurred. A generic open-vocabulary detector cannot see it. This is a negative result, and we keep it in the paper. The weapon features are not used further.'''),

    md('''# Chunk 3: CLIP image features
CLIP ViT-L/14 is a pretrained image-text model, used here as a **fixed feature extractor** (no training), like the pose model.
- 16 frames spread evenly over the whole clip. Same count for every clip, so the count cannot leak length.
- `clip_emb.csv`: the 768-d image embedding, averaged over frames
- `clip_zs.csv`: 12 zero-shot scores (mean and max over frames of 6 text prompts, e.g. "a CCTV image of people fighting")'''),
    wf('clipfeat.py'),
    code('!python clipfeat.py', 'clipfeat.txt'),

    md('''# Chunk 4: Fine-tuned R3D-18
🟢 This chunk runs in a **separate notebook**, `cctv-finetune.ipynb` (GPU heavy). Its output `ft_preds.csv` is attached here as an input. Here we only evaluate it.'''),
    wf('ft_eval.py'),

    md('''# Chunk 5: Full model comparison
11 models x 5 feature sets x 2 stages, same nested CV protocol as Part 1 (5-fold grid search inside 5-fold CV; the test set is used once).

| Model | Week |
|---|---|
| Logistic regression | 3 |
| LDA, QDA (Gaussian generative classifiers) | 4, 11 |
| Gaussian naive Bayes | 4 |
| KNN | 8 |
| Decision tree, random forest, gradient boosting | 7 |
| SVM linear, SVM RBF | 10 |
| MLP | 12 |

Feature sets: `pose` (31), `r3d` (512, frozen), `clip` (768), `zs` (12 zero-shot), `fuse` (all, 1323).
Every model saves its out-of-fold and test probabilities in `results_final/preds/` for the later chunks.'''),
    wf('zoo_tab.py'),
    wf('zoo.py'),
    code('!python zoo.py', 'zoo.txt'),
    code('!python ft_eval.py', 'ft_eval.txt'),

    md('''# Chunk 6: Neural network from scratch (Weeks 12-13)
A one-hidden-layer MLP written in NumPy: ReLU hidden layer, sigmoid output, binary cross-entropy with L2, hand-written backprop (chain rule), Adam.
1. **Gradient check:** analytic gradients vs finite differences (relative error should be below 1e-6)
2. **Capacity sweep:** hidden size 2 to 256, train AUC vs CV AUC
3. Tuned model in the same nested CV as Chunk 5'''),
    wf('npmlp.py'),
    wf('c_nn.py'),
    code('!python c_nn.py', 'c_nn.txt', ['mlp_capacity.png']),

    md('''# Chunk 6b: Parzen window classifier (Week 8)
Non-parametric Bayes classifier: each class density p(x | class) is a sum of Gaussian kernels of width h centred on the training points of that class (Parzen window), computed in a whitened PCA space; the prediction uses Bayes rule with the class priors.
Grid: h in {0.3, 0.6, 1, 2, 4}, PCA components in {5, 10, 20}; same nested CV as Chunk 5.'''),
    wf('parzen.py'),
    code('!python parzen.py', 'parzen.txt'),

    md('''# Chunk 7: Shortcut audit and significance
For every model: CV AUC vs duration-matched AUC. Points near the diagonal learned content; points that fall toward 0.5 learned length.
Paired bootstrap (2000 resamples) tests whether the best model is really better than the best model of every other feature set.'''),
    wf('an6.py'),
    code('!python an6.py', 'an6.txt'),
    show('shortcut_audit_s1.png', 'shortcut_audit_s2.png'),

    md('''# Chunk 8: PCA, clustering and leakage (Weeks 14-15)
- **PCA:** how many dimensions each feature set really needs, accuracy vs number of components, and a 2D view coloured by clip length
- **Unsupervised:** GMM and k-means trained on **normal clips only**; distance from "normal" is the anomaly score
- **Leakage:** nearest-neighbour CLIP similarity between test and train clips, to look for near-duplicates across the split'''),
    wf('an7.py'),
    code('!python an7.py', 'an7.txt', ['pca.png']),

    md('''# Chunk 9: Error analysis (Week 5)
- learning curves (bias vs variance) for the best model of each feature set
- slices of the best Stage 1 model: crowd size, brightness, pose confidence, clip length
- the clips it gets most wrong
- the full 3-class cascade on the test set (Stage 1 then Stage 2), with accuracy and macro-F1'''),
    wf('an8.py'),
    code('!python an8.py', 'an8.txt', ['learning_curves.png']),

    md('''# Chunk 9b: Grouped cross-validation (leakage inside the training split)
Chunk 8 found that training clips are far more similar to each other (median nearest-neighbour cosine about 0.96) than test clips are to training clips (about 0.85). SCVD clips are cut from longer source videos, so near-copies of one scene can sit in both the training and validation folds of ordinary CV.
Here we link training clips whose CLIP cosine is at least 0.95 into groups and rerun CV with `StratifiedGroupKFold`, so a group never spans two folds. The drop from random CV to grouped CV measures how optimistic ordinary CV was.'''),
    wf('an11.py'),
    code('!python an11.py', 'an11.txt'),

    md('''# Chunk 10: Imbalance, deployment and drift (Weeks 4, 7, 16)
**Imbalance:** real CCTV is mostly normal. Anomalies are subsampled (train and test) to 50, 20, 10 and 5 percent, 5 random draws each, with and without class weights.
**Deployment:** time per clip for each pipeline step on the T4, model sizes, and a drift check (population stability index, train vs test) as a monitoring example.'''),
    wf('an9.py'),
    code('!python an9.py', 'an9.txt', ['imbalance.png']),
    wf('an10.py'),
    code('!python an10.py', 'an10.txt'),
    md('''# Chunk 11: Person-crop CLIP features (improvement attempt for Stage 2)
A weapon is small in the full frame. Here every detected person (YOLOv8m, top 4 per frame, 24 frames) is cropped with a 20 percent margin and encoded with CLIP, so the hands and anything held fill more of the image.
- `crop_emb.csv`: mean CLIP embedding of all person crops (768)
- `crop_zs.csv`: zero-shot scores on crops ("a person holding a gun / knife / stick", "punching", "standing", "holding a phone"), as mean, max and top-5 mean'''),
    wf('cropfeat.py'),
    code('!python cropfeat.py', 'cropfeat.txt'),

    md('''# Chunk 12: Robust final evaluation and the improved system
The official split has only 82 test clips (36 for Stage 2) and its scenes differ from the training scenes, so one test number is noisy.
Here we use **all 481 clips** with **scene-grouped 5-fold CV repeated 5 times** (near-duplicate clips always stay in the same fold), with hyper-parameters tuned in inner grouped folds. We compare single feature sets, concatenations and averaged ensembles, then evaluate the full 3-class cascade the same way, and once more on the official split.'''),
    wf('improve.py'),
    code('!REPS=5 python improve.py', 'improve.txt'),
    md('''**Reading:**
- Final system: CLIP (+ person crops) with logistic regression for Stage 1, CLIP with a linear SVM for Stage 2.
- Robust estimate: Stage 1 AUC **0.963 +- 0.007**, Stage 2 AUC **0.849 +- 0.018**, 3-class accuracy **0.80 +- 0.01**, anomaly recall 0.91.
- Clip length alone also scores 0.95 on Stage 1 under this protocol, but only 0.56 on length-matched pairs, while CLIP keeps 0.94, so the CLIP models are not using length.
- Person crops and ensembles add at most +0.003 AUC: the remaining Stage 2 error is not fixed by more pretrained features of the same kind.'''),

    wf('figs.py'),
    code('!python figs.py', imgs=['cascade_confusion.png']),

    md('''# Chunk 13: Information theory, gradient descent and calibration (Weeks 2, 3, 4, 6)
Three checks that tie the results back to the early course weeks.
1. **Mutual information** I(X;Y) in bits between each pose feature (plus clip length) and the label, on the training clips. H(Y) is 1 bit, so I(X;Y)/H(Y) is the share of label uncertainty one feature removes.
2. **Logistic regression trained by batch gradient descent, written from scratch**, on CLIP reduced to 50 PCA components. The loss is the mean negative log-likelihood plus L2, i.e. maximum likelihood with a Gaussian prior. Loss curves for three learning rates, then a long run compared with scikit-learn.
3. **Calibration** of the Stage 1 model: reliability curve, Brier score, log-loss and expected calibration error (ECE), on out-of-fold training predictions and on the test set.'''),
    wf('extra.py'),
    code('!python extra.py', 'extra.txt', ['gd_loss.png', 'reliability.png']),
    md('''**Reading:**
- Clip length carries **0.74 bits** of the 1-bit Stage 1 label, almost 5x the best pose feature (0.16 bits). This is the shortcut of Chunk 1, measured in information terms. For Stage 2 length still ranks first (0.36 bits).
- Gradient descent reaches the same solution as scikit-learn (largest probability difference 0.005, identical test AUC), so the from-scratch implementation is correct. lr=0.05 converges slowly, lr=2.0 is fastest without diverging.
- The Stage 1 probabilities are usable as alarm confidences: ECE 0.03 out-of-fold and 0.07 on test for logistic regression; Platt-scaled SVM is slightly worse (test ECE 0.09). The curve is noisy in the middle because few clips get scores between 0.3 and 0.7.'''),

    md('## Export\nZips everything needed for the paper.'),
    code("!cd /kaggle/working && zip -qr results_final.zip results_final logs *.csv -x 'ft_cache.npy' && ls -lh results_final.zip"),
]
json.dump(nb(cells), open(CH + 'cctv-anomaly-part2.ipynb', 'w'), indent=1)

ftc = [
    md('''# 🟢 NEW NOTEBOOK STARTS HERE: `cctv-finetune`
Chunk 4 of the final paper: fine-tuning R3D-18 on SCVD.
**Settings:** GPU T4 x1, Internet ON. **Inputs:** SCVD dataset + the Part 1 notebook output (needs `manifest.csv`, `posefeat.py`).
Run time: about 11 minutes.'''),
    code(RESTORE),
    md('''## How it works
- 16 frames from the same 3 s centre window as Part 1, resized to 128x171, random 112x112 crop and flip for training
- Kinetics-400 pretrained R3D-18, new 3-class head (Normal / Violence / Weaponized), AdamW, one-cycle LR, class-weighted loss, mixed precision, 8 epochs
- 5-fold CV on the training clips gives out-of-fold predictions; a final model trained on all training clips predicts the test clips once
- Stage 1 score = 1 - p(normal); Stage 2 score = p(weapon) / (p(violence) + p(weapon))'''),
    wf('ft.py'),
    code('!python ft.py', 'ft.txt'),
    md('''# 🔴 NEW NOTEBOOK ENDS HERE
Download `ft_preds.csv` (and `r3d18_ft.pt` if you want the weights) and attach this notebook's output as an input of the main notebook.
**↩️ Back to the main notebook, Chunk 4 evaluation.**'''),
]
json.dump(nb(ftc), open(CH + 'cctv-finetune.ipynb', 'w'), indent=1)
print('built')
