import os, time
import numpy as np, pandas as pd, torch, cv2
import torch.nn as nn, torch.nn.functional as F
from torchvision.models.video import r3d_18, R3D_18_Weights
from sklearn.model_selection import StratifiedKFold
import posefeat

W = os.environ.get('DW', '/kaggle/working')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
T, HH, WW, CROP = 16, 128, 171, 112
EP, BS, SEED = int(os.environ.get('FT_EP', 8)), 8, 42
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1, 1)

m = pd.read_csv(os.path.join(W, 'manifest.csv')).reset_index(drop=True)
cache = os.path.join(W, 'ft_cache.npy')
if os.path.exists(cache):
    vids = np.load(cache)
else:
    vids = np.zeros((len(m), T, HH, WW, 3), np.uint8)
    for i, p in enumerate(m.clip_path):
        frs = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (WW, HH)) for f in posefeat.read_samples(p)]
        idx = np.linspace(0, len(frs) - 1, T).round().astype(int)
        vids[i] = np.stack([frs[j] for j in idx])
    np.save(cache, vids)
print('cached clips', vids.shape, flush=True)
y3 = m.label3.values


def batch(ix, train):
    x = torch.from_numpy(vids[ix]).float().div(255).permute(0, 4, 1, 2, 3)
    if train:
        oy, ox = np.random.randint(0, HH - CROP + 1), np.random.randint(0, WW - CROP + 1)
        x = x[..., oy:oy + CROP, ox:ox + CROP]
        if np.random.rand() < 0.5:
            x = x.flip(-1)
    else:
        oy, ox = (HH - CROP) // 2, (WW - CROP) // 2
        x = x[..., oy:oy + CROP, ox:ox + CROP]
    return ((x - MEAN) / STD).to(dev)


def fit(tr_ix):
    torch.manual_seed(SEED); np.random.seed(SEED)
    net = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
    net.fc = nn.Linear(512, 3)
    net = net.to(dev)
    head = list(net.fc.parameters())
    body = [p for n, p in net.named_parameters() if not n.startswith('fc.')]
    opt = torch.optim.AdamW([{'params': body, 'lr': 1e-4}, {'params': head, 'lr': 1e-3}], weight_decay=1e-4)
    steps = EP * int(np.ceil(len(tr_ix) / BS))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-4, 1e-3], total_steps=steps, pct_start=0.2)
    cw = torch.tensor(len(tr_ix) / (3 * np.bincount(y3[tr_ix], minlength=3)), dtype=torch.float, device=dev)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == 'cuda')
    for ep in range(EP):
        net.train(); perm = np.random.permutation(tr_ix); tot = 0
        for s in range(0, len(perm), BS):
            ix = perm[s:s + BS]
            with torch.autocast(device_type='cuda', enabled=dev == 'cuda'):
                loss = F.cross_entropy(net(batch(ix, True)), torch.from_numpy(y3[ix]).to(dev), weight=cw)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item() * len(ix)
        print('   ep %d loss %.3f' % (ep + 1, tot / len(tr_ix)), flush=True)
    return net


def pred(net, ix):
    net.eval(); out = []
    with torch.no_grad(), torch.autocast(device_type='cuda', enabled=dev == 'cuda'):
        for s in range(0, len(ix), 16):
            x = batch(ix[s:s + 16], False)
            pr = (F.softmax(net(x), 1) + F.softmax(net(x.flip(-1)), 1)) / 2
            out.append(pr.float().cpu().numpy())
    return np.concatenate(out)


tr_all = np.where(m.split == 'train')[0]
te_all = np.where(m.split == 'test')[0]
P = np.zeros((len(m), 3)); fold = np.full(len(m), -1)
t0 = time.time()
for f, (a, b_) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr_all, y3[tr_all])):
    print('fold', f + 1, flush=True)
    net = fit(tr_all[a]); P[tr_all[b_]] = pred(net, tr_all[b_]); fold[tr_all[b_]] = f
    del net; torch.cuda.empty_cache()
print('final model on all train', flush=True)
net = fit(tr_all); P[te_all] = pred(net, te_all)
torch.save(net.state_dict(), os.path.join(W, 'r3d18_ft.pt'))
out = m[['clip_path', 'label3', 'split', 'duration_s']].copy()
out['fold'] = fold; out[['p_norm', 'p_viol', 'p_weap']] = P
out.to_csv(os.path.join(W, 'ft_preds.csv'), index=False)
print('fine-tune done in %.1f min' % ((time.time() - t0) / 60))
