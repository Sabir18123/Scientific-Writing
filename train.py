import sys, json, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from efficientnet_pytorch import EfficientNet
from sklearn.metrics import f1_score
torch.set_num_threads(2)
SEED = 42
RES = 160
K_FROZEN = 8
EPOCHS = 6
BS = 32
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CFG = {'baseline': dict(strong_aug=False, bg=False, mix=False, weighted=False, ls=0.0, wd=0.0, clip=None, cosine=False, early=False), 'full': dict(strong_aug=True, bg=True, mix=True, weighted=True, ls=0.1, wd=0.05, clip=1.0, cosine=True, early=True), 'full_nobg': dict(strong_aug=True, bg=False, mix=True, weighted=True, ls=0.1, wd=0.05, clip=1.0, cosine=True, early=True)}

def splits():
    tr = np.load('train.npz')
    va = np.load('valid.npz')
    rng = np.random.default_rng(SEED)
    val_idx, test_idx = ([], [])
    for c in np.unique(va['Y']):
        ids = rng.permutation(np.where(va['Y'] == c)[0])
        h = len(ids) // 2
        val_idx += ids[:h].tolist()
        test_idx += ids[h:].tolist()
    sub = lambda d, ix: {k: d[k][ix] for k in ('X', 'Y', 'M', 'LAB')}
    return ({k: tr[k] for k in ('X', 'Y', 'M', 'LAB')}, sub(va, np.array(val_idx)), sub(va, np.array(test_idx)))

def bg_bank(n, family, seed, S=176):
    rng = np.random.default_rng(seed)
    out = []
    yy, xx = np.mgrid[0:S, 0:S] / S
    for i in range(n):
        if family == 'train':
            k = i % 3
            if k == 0:
                g = torch.tensor(rng.uniform(0, 255, (1, 3, rng.integers(3, 9), rng.integers(3, 9))), dtype=torch.float32)
                b = F.interpolate(g, size=(S, S), mode='bicubic', align_corners=False)[0].permute(1, 2, 0).numpy()
            elif k == 1:
                c1, c2 = (rng.uniform(0, 255, 3), rng.uniform(0, 255, 3))
                a = rng.uniform(0, 2 * np.pi)
                t = np.cos(a) * xx + np.sin(a) * yy
                t = (t - t.min()) / (t.max() - t.min())
                b = c1 * (1 - t[..., None]) + c2 * t[..., None]
            else:
                b = np.ones((S, S, 3)) * rng.uniform(0, 255, 3)
            b = b + rng.normal(0, rng.uniform(2, 18), (S, S, 3))
        else:
            from PIL import Image, ImageDraw, ImageFilter
            pal = [(34, 85, 34), (60, 110, 40), (95, 140, 60), (120, 90, 50), (80, 60, 40), (150, 120, 80), (30, 40, 25), (170, 170, 140)]
            im = Image.new('RGB', (S, S), pal[rng.integers(len(pal))])
            d = ImageDraw.Draw(im)
            for _ in range(rng.integers(25, 60)):
                x0, y0 = rng.integers(-30, S, 2)
                w, h = rng.integers(10, 70, 2)
                col = tuple((int(np.clip(v + rng.normal(0, 15), 0, 255)) for v in pal[rng.integers(len(pal))]))
                d.ellipse([int(x0), int(y0), int(x0 + w), int(y0 + h)], fill=col)
            b = np.asarray(im.filter(ImageFilter.GaussianBlur(1.5))).astype(np.float64)
        out.append(np.clip(b, 0, 255).astype(np.uint8))
    return np.stack(out)

def replace_bg(x, m, bg):
    a = m[..., None].astype(np.float32) / 255.0
    return (x * a + bg * (1 - a)).astype(np.uint8)

def to_t(xb):
    return torch.from_numpy(xb).permute(0, 3, 1, 2).float() / 255.0

def augment(x, strong, rng):
    N = x.shape[0]
    out = []
    for i in range(N):
        xi = x[i:i + 1]
        s = rng.uniform(0.7, 1.0)
        r = math.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3)))
        h = int(min(176, round(176 * math.sqrt(s / r))))
        w = int(min(176, round(176 * math.sqrt(s * r))))
        top = rng.integers(0, 176 - h + 1)
        left = rng.integers(0, 176 - w + 1)
        xi = F.interpolate(xi[:, :, top:top + h, left:left + w], size=(RES, RES), mode='bilinear', align_corners=False)
        if rng.random() < 0.5:
            xi = xi.flip(3)
        if rng.random() < 0.5:
            xi = xi.flip(2)
        if strong:
            ang = rng.uniform(-25, 25) * math.pi / 180
            th = torch.tensor([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0]], dtype=torch.float32)[None]
            xi = F.grid_sample(xi, F.affine_grid(th, xi.shape, align_corners=False), padding_mode='reflection', align_corners=False)
            xi = xi * rng.uniform(0.7, 1.3)
            mu = xi.mean()
            xi = (xi - mu) * rng.uniform(0.7, 1.3) + mu
            g = xi.mean(1, keepdim=True)
            xi = (xi - g) * rng.uniform(0.7, 1.3) + g
            if rng.random() < 0.2:
                k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0])
                k = k[:, None] * k[None] / 256
                xi = F.conv2d(F.pad(xi, (2, 2, 2, 2), mode='reflect'), k.expand(3, 1, 5, 5).contiguous(), groups=3)
            if rng.random() < 0.2:
                xi = xi + torch.randn_like(xi) * rng.uniform(0.01, 0.05)
            if rng.random() < 0.25:
                cell = int(rng.integers(24, 48))
                hole = cell // 2
                ox, oy = rng.integers(0, cell, 2)
                mask = torch.ones(1, 1, RES, RES)
                for yy in range(int(oy), RES, cell):
                    for xx in range(int(ox), RES, cell):
                        if rng.random() < 0.5:
                            mask[..., yy:yy + hole, xx:xx + hole] = 0
                xi = xi * mask
            xi = xi.clamp(0, 1)
        out.append(xi)
    return torch.cat(out)

def center(x):
    return F.interpolate(x, size=(RES, RES), mode='bilinear', align_corners=False)

def build():
    m = EfficientNet.from_name('efficientnet-b0')
    m.load_state_dict(torch.load('weights/effb0.pth', map_location='cpu'))
    m._fc = nn.Linear(1280, 11)
    for p in m._conv_stem.parameters():
        p.requires_grad = False
    for p in m._bn0.parameters():
        p.requires_grad = False
    for b in m._blocks[:K_FROZEN]:
        for p in b.parameters():
            p.requires_grad = False
    return m

def forward(m, x):
    x = (x - MEAN) / STD
    nb = len(m._blocks)
    dcr = m._global_params.drop_connect_rate
    with torch.no_grad():
        x = m._swish(m._bn0(m._conv_stem(x)))
        for i in range(K_FROZEN):
            x = m._blocks[i](x, drop_connect_rate=dcr * i / nb)
    for i in range(K_FROZEN, nb):
        x = m._blocks[i](x, drop_connect_rate=dcr * i / nb)
    x = m._swish(m._bn1(m._conv_head(x)))
    return m._fc(m._dropout(m._avg_pooling(x).flatten(1)))

def set_mode(m, train):
    m.train(train)
    m._conv_stem.eval()
    m._bn0.eval()
    for b in m._blocks[:K_FROZEN]:
        b.eval()

@torch.no_grad()
def predict(m, X, bs=64):
    set_mode(m, False)
    P = []
    for i in range(0, len(X), bs):
        P.append(F.softmax(forward(m, center(to_t(X[i:i + bs]))), 1))
    return torch.cat(P).numpy()

def run(name):
    cfg = CFG[name]
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    tr, va, te = splits()
    m = build()
    bgs = bg_bank(300, 'train', 1)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=cfg['wd'])
    n = len(tr['Y'])
    steps_per_epoch = math.ceil(n / BS)
    total = steps_per_epoch * EPOCHS
    counts = np.bincount(tr['Y'], minlength=11)
    probs = (1.0 / counts)[tr['Y']]
    probs /= probs.sum()
    log = []
    best = (-1, None, -1)
    bad = 0
    step = 0
    t0 = time.time()
    for ep in range(EPOCHS):
        set_mode(m, True)
        order = rng.choice(n, n, replace=True, p=probs) if cfg['weighted'] else rng.permutation(n)
        tl, tn = (0.0, 0)
        for bi in range(steps_per_epoch):
            ix = order[bi * BS:(bi + 1) * BS]
            xb = tr['X'][ix].copy()
            if cfg['bg']:
                for j, k in enumerate(ix):
                    if tr['LAB'][k] and rng.random() < 0.5:
                        xb[j] = replace_bg(xb[j], tr['M'][k], bgs[rng.integers(len(bgs))])
            x = augment(to_t(xb), cfg['strong_aug'], rng)
            y = torch.from_numpy(tr['Y'][ix]).long()
            yt = F.one_hot(y, 11).float() * (1 - cfg['ls']) + cfg['ls'] / 11
            if cfg['mix'] and rng.random() < 0.3:
                perm = torch.randperm(len(y))
                if rng.random() < 0.5:
                    lam = float(rng.beta(0.4, 0.4))
                    x = lam * x + (1 - lam) * x[perm]
                else:
                    lam = float(rng.beta(1.0, 1.0))
                    ch, cw = (int(RES * math.sqrt(1 - lam)), int(RES * math.sqrt(1 - lam)))
                    cy, cx = (rng.integers(0, RES), rng.integers(0, RES))
                    y0, y1, x0, x1 = (max(cy - ch // 2, 0), min(cy + ch // 2, RES), max(cx - cw // 2, 0), min(cx + cw // 2, RES))
                    x = x.clone()
                    x[:, :, y0:y1, x0:x1] = x[perm][:, :, y0:y1, x0:x1]
                    lam = 1 - (y1 - y0) * (x1 - x0) / (RES * RES)
                yt = lam * yt + (1 - lam) * yt[perm]
            if cfg['cosine']:
                lr = 1e-05 + 0.5 * (0.001 - 1e-05) * (1 + math.cos(math.pi * step / total))
                for g in opt.param_groups:
                    g['lr'] = lr
            loss = -(yt * F.log_softmax(forward(m, x), 1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            if cfg['clip']:
                torch.nn.utils.clip_grad_norm_(params, cfg['clip'])
            opt.step()
            step += 1
            tl += loss.item() * len(y)
            tn += len(y)
        P = predict(m, va['X'])
        pred = P.argmax(1)
        acc = float((pred == va['Y']).mean())
        mf1 = float(f1_score(va['Y'], pred, average='macro'))
        vloss = float(-np.log(P[np.arange(len(pred)), va['Y']] + 1e-09).mean())
        rec = dict(epoch=ep + 1, train_loss=tl / tn, val_loss=vloss, val_acc=acc, val_macro_f1=mf1, lr=opt.param_groups[0]['lr'], minutes=(time.time() - t0) / 60)
        log.append(rec)
        print(name, json.dumps(rec), flush=True)
        if mf1 > best[0]:
            best = (mf1, {k: v.clone() for k, v in m.state_dict().items()}, ep + 1)
            bad = 0
        else:
            bad += 1
            if cfg['early'] and bad >= 2:
                print(name, 'early stop', flush=True)
                break
    torch.save(best[1], f'{name}.pt')
    json.dump(dict(cfg=cfg, log=log, best_epoch=best[2], best_val_macro_f1=best[0]), open(f'{name}_log.json', 'w'), indent=1)
    print(name, 'done best epoch', best[2], flush=True)
if __name__ == '__main__':
    for name in sys.argv[1:]:
        run(name)
