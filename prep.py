import os, glob, numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as ndi
S = 176
ROOT = 'data'
CLASSES = sorted(os.listdir(f'{ROOT}/train'))

def otsu(v):
    h, _ = np.histogram(v, 256, (0, 256))
    p = h / h.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    sb = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-09)
    return int(np.argmax(sb))

def leaf_mask(img):
    hsv = np.asarray(img.convert('HSV')).astype(np.int32)
    s, v = (hsv[..., 1], hsv[..., 2])
    t = max(otsu(s), 45)
    m = (s > t) & (v > 35)
    m = ndi.binary_opening(m, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return (None, 0.0, 0.0)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    m = lab == 1 + int(np.argmax(sizes))
    m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=3))
    area = m.mean()
    border = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]).mean()
    return (m, area, border)

def load(split):
    X, Y, M, LAB = ([], [], [], [])
    for ci, c in enumerate(CLASSES):
        for f in sorted(glob.glob(f'{ROOT}/{split}/{c}/*')):
            try:
                im = Image.open(f).convert('RGB').resize((S, S), Image.BILINEAR)
            except Exception:
                continue
            m, area, border = leaf_mask(im)
            is_lab = m is not None and 0.12 < area < 0.75 and (border < 0.25)
            if is_lab:
                hsv = np.asarray(im.convert('HSV')).astype(np.float32)
                bg = ~ndi.binary_dilation(m, iterations=4)
                vb = hsv[..., 2][bg & (hsv[..., 2] > 35)]
                is_lab = vb.size > 500 and vb.std() < 28 and (hsv[..., 1][bg].mean() < 70)
            if is_lab:
                m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))) / 255.0
            else:
                m = np.zeros((S, S))
            X.append(np.asarray(im))
            Y.append(ci)
            M.append((m * 255).astype(np.uint8))
            LAB.append(is_lab)
    return (np.stack(X), np.array(Y), np.stack(M), np.array(LAB))
if __name__ == '__main__':
    for split in ('train', 'valid'):
        X, Y, M, LAB = load(split)
        np.savez(f'{split}.npz', X=X, Y=Y, M=M, LAB=LAB)
        print(split, X.shape, 'lab-style:', LAB.sum(), 'per class:', np.bincount(Y).tolist())
        print('  lab-style per class:', [int(LAB[Y == c].sum()) for c in range(len(CLASSES))])
    print(CLASSES)
