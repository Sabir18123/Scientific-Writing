import json, numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score
import train as T
RUNS = [('baseline', 'Baseline'), ('full', 'Full pipeline'), ('full_nobg', 'Full w/o background repl.')]
COL = {'baseline': '#257de0', 'full': '#f47230', 'full_nobg': '#00b894'}
MARK = {'baseline': 'o', 'full': 's', 'full_nobg': '^'}
SHORT = ['Bacterial spot', 'Early blight', 'Late blight', 'Leaf mold', 'Septoria leaf spot', 'Spider mites', 'Target spot', 'Yellow leaf curl virus', 'Mosaic virus', 'Healthy', 'Powdery mildew']
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#888888', 'axes.labelcolor': '#222222', 'xtick.color': '#444444', 'ytick.color': '#444444'})

def metrics(y, p):
    P, R, F, S = precision_recall_fscore_support(y, p, labels=range(11), zero_division=0)
    Pw, Rw, Fw, _ = precision_recall_fscore_support(y, p, average='weighted', zero_division=0)
    return dict(acc=accuracy_score(y, p), macro_p=P.mean(), macro_r=R.mean(), macro_f1=F.mean(), weighted_p=Pw, weighted_r=Rw, weighted_f1=Fw, per_class=dict(P=P.tolist(), R=R.tolist(), F=F.tolist(), support=S.tolist()))
tr, va, te = T.splits()
rng = np.random.default_rng(99)
bank = T.bg_bank(200, 'test', 7)
lab = np.where(te['LAB'])[0]
X_shift = te['X'][lab].copy()
for j, k in enumerate(lab):
    X_shift[j] = T.replace_bg(X_shift[j], te['M'][k], bank[rng.integers(len(bank))])
res = dict(sizes=dict(train=int(len(tr['Y'])), val=int(len(va['Y'])), test=int(len(te['Y'])), test_lab=int(len(lab)), train_lab=int(tr['LAB'].sum()), train_per_class=np.bincount(tr['Y']).tolist(), val_per_class=np.bincount(va['Y']).tolist(), test_per_class=np.bincount(te['Y']).tolist()), classes=SHORT, runs={})
logs = {}
for key, label in RUNS:
    m = T.build()
    m.load_state_dict(torch.load(f'{key}.pt', map_location='cpu'))
    logs[key] = json.load(open(f'{key}_log.json'))
    pt = T.predict(m, te['X']).argmax(1)
    pc = T.predict(m, te['X'][lab]).argmax(1)
    ps = T.predict(m, X_shift).argmax(1)
    yl = te['Y'][lab]
    r = metrics(te['Y'], pt)
    r['cm'] = confusion_matrix(te['Y'], pt, labels=range(11)).tolist()
    r['bg_clean'] = dict(acc=accuracy_score(yl, pc), macro_f1=float(np.mean(precision_recall_fscore_support(yl, pc, labels=np.unique(yl), zero_division=0)[2])))
    r['bg_shift'] = dict(acc=accuracy_score(yl, ps), macro_f1=float(np.mean(precision_recall_fscore_support(yl, ps, labels=np.unique(yl), zero_division=0)[2])))
    r['bg_shift_pred_counts'] = np.bincount(ps, minlength=11).tolist()
    r['best_epoch'] = logs[key]['best_epoch']
    r['epochs_run'] = len(logs[key]['log'])
    r['train_minutes'] = logs[key]['log'][-1]['minutes']
    res['runs'][key] = r
    print(f"{label:28s} acc {r['acc']:.4f}  macroF1 {r['macro_f1']:.4f}  wF1 {r['weighted_f1']:.4f} | bg clean {r['bg_clean']['acc']:.4f} -> shift {r['bg_shift']['acc']:.4f}  (best ep {r['best_epoch']}/{r['epochs_run']})")
ntrain = sum((p.numel() for p in T.build().parameters() if p.requires_grad))
res['trainable_params'] = int(ntrain)
res['total_params'] = int(sum((p.numel() for p in T.build().parameters())))
json.dump(res, open('results.json', 'w'), indent=1, default=float)
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
for key, label in RUNS:
    L = logs[key]['log']
    e = [r['epoch'] for r in L]
    ax[0].plot(e, [r['train_loss'] for r in L], color=COL[key], marker=MARK[key], ms=4, lw=1.6, label=label)
    ax[1].plot(e, [r['val_macro_f1'] for r in L], color=COL[key], marker=MARK[key], ms=4, lw=1.6, label=label)
ax[0].set_title('(a) Training loss', fontsize=9)
ax[1].set_title('(b) Validation macro-F1', fontsize=9)
for a in ax:
    a.set_xlabel('Epoch')
    a.grid(axis='y', color='#e6e6e6', lw=0.6)
    a.set_xticks(range(1, 7))
ax[1].legend(frameon=False, fontsize=7.5, loc='lower right')
fig.tight_layout()
fig.savefig('fig_curves.pdf')
fig.savefig('fig_curves.png', dpi=200)
plt.close(fig)
from matplotlib.colors import LinearSegmentedColormap
blues = LinearSegmentedColormap.from_list('b', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
cm = np.array(res['runs']['full']['cm'])
cmn = cm / cm.sum(1, keepdims=True)
fig, a = plt.subplots(figsize=(4.9, 4.3))
a.imshow(cmn, cmap=blues, vmin=0, vmax=1)
for i in range(11):
    for j in range(11):
        if cm[i, j]:
            a.text(j, i, cm[i, j], ha='center', va='center', fontsize=6.5, color='white' if cmn[i, j] > 0.55 else '#222222')
a.set_xticks(range(11))
a.set_yticks(range(11))
a.set_xticklabels(SHORT, rotation=55, ha='right', fontsize=7)
a.set_yticklabels(SHORT, fontsize=7)
a.set_xlabel('Predicted class')
a.set_ylabel('True class')
for s in a.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig('fig_cm.pdf')
fig.savefig('fig_cm.png', dpi=200)
plt.close(fig)
fig, a = plt.subplots(figsize=(4.6, 2.5))
w = 0.36
xs = np.arange(len(RUNS))
for i, (key, label) in enumerate(RUNS):
    c = res['runs'][key]['bg_clean']['acc'] * 100
    s = res['runs'][key]['bg_shift']['acc'] * 100
    a.bar(i - w / 2 - 0.01, c, w, color=COL[key], alpha=0.45, edgecolor='white', lw=1)
    a.bar(i + w / 2 + 0.01, s, w, color=COL[key], edgecolor='white', lw=1, hatch='////')
    a.text(i - w / 2, c + 1, f'{c:.1f}', ha='center', fontsize=7.5)
    a.text(i + w / 2, s + 1, f'{s:.1f}', ha='center', fontsize=7.5)
a.set_xticks(xs)
a.set_xticklabels([l for _, l in RUNS], fontsize=8)
a.set_ylabel('Accuracy (%)')
a.set_ylim(0, 108)
from matplotlib.patches import Patch
a.legend(handles=[Patch(facecolor='#999999', alpha=0.45, label='Original background'), Patch(facecolor='#999999', hatch='////', label='Unseen cluttered background')], frameon=False, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, 1.2), ncol=2)
a.grid(axis='y', color='#e6e6e6', lw=0.6)
a.set_axisbelow(True)
fig.tight_layout()
fig.savefig('fig_robust.pdf')
fig.savefig('fig_robust.png', dpi=200)
plt.close(fig)
from PIL import Image
pick = [lab[i] for i in np.random.default_rng(5).choice(len(lab), 4, replace=False)]
row1 = np.concatenate([te['X'][k] for k in pick], 1)
row2 = np.concatenate([X_shift[list(lab).index(k)] for k in pick], 1)
Image.fromarray(np.concatenate([row1, np.full((6, row1.shape[1], 3), 255, np.uint8), row2], 0)).save('fig_bgshift_examples.png')
print('saved figures')
