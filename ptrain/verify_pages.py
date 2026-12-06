"""Check words cut from paragraph pages with a trained model: each word's ink is scored under its own label and under
the labels of the words before and after it in the sentence. A word is kept only when its own label fits its ink best
by a clear lead; a cut that slid by one word (the ink of the next word under this word's label) fails.
Words not from paragraph pages pass through unchanged.

  python verify_pages.py out/p5/best.pt poh8raw.hand.parquet poh8.sentences.json poh8.hand.parquet [--lead 0.05]"""
import argparse, json, sys
sys.path.insert(0, '../pengpt')
from collections import Counter
import numpy as np, torch, torch.nn.functional as F
import pengpt as P
from strokes import Strokes, save_strokes

ap = argparse.ArgumentParser()
ap.add_argument('ckpt'); ap.add_argument('src'); ap.add_argument('sentences'); ap.add_argument('out')
ap.add_argument('--lead', type=float, default=0.05, help='own label must beat the best neighbour by this much per pen move')
ap.add_argument('--cuts', default='', help="build.py's .cuts.json: test each page word against its ink one piece longer or shorter")
ap.add_argument('--worse', type=float, default=0.97, help='and fit its own label no worse than this share of the other words do')
a = ap.parse_args()
model, ds, cfg, ck = P.load_for_sampling(a.ckpt, 'mps'); model.eval()
data = Strokes(a.src); f = data.files[0]; bank = P.Bank(data, False)
col = lambda k: [f.tables[k][j] for j in f.cols[k]]
ids, labels, writers = col('id'), col('label'), col('writer')
sent = json.load(open(a.sentences))
cuts = json.load(open(a.cuts)) if a.cuts else {}
sys.path.insert(1, '../pohdb')
import poh, build
pads = {}


def variants(i):
    """The page word's ink one piece longer or shorter, normalised the way build.py normalised the word itself."""
    c = cuts.get(ids[i])
    if not c or not c['alts']: return []
    if c['path'] not in pads: pads[c['path']] = [q[:, :2] for q in poh.pad(c['path'])['strokes'] if len(q)]
    raw = pads[c['path']]
    own = np.concatenate([raw[j] for j in c['ix']]); norm = np.concatenate([np.asarray(q, float) for q in data.strokes(i)])
    if not np.ptp(own[:, 1]) > 0: return []
    scale = np.ptp(norm[:, 1]) / np.ptp(own[:, 1])
    y0 = own[:, 1].min() * scale - norm[:, 1].min()
    out = []
    for ix in c['alts']:
        st_ = [raw[j] * scale for j in ix]
        x0 = np.concatenate(st_)[:, 0].max()
        out.append(P.to_points([build.resample(q - [x0, y0], build.SPACING) for q in st_]))
    return out


src_ix = {w: i for i, w in enumerate(ds.sources)}
anyone = src_ix.get('', 0)
st = ds.stroke_tok
items, owner = [], []          # owner: (record, label is own?)
fits = lambda s: len(s.encode()) <= cfg.max_text_length
for i in range(len(data)):
    pad, line, t = ids[i].rsplit('/', 2)
    pts = bank[i]; tok = np.asarray(st.encode_word(pts), np.int64); moves = st.moves(pts)
    w = src_ix.get(writers[i], anyone)
    if line != 't':           # a word from the word-list pages: only its own score, for the scale
        if ids[i].startswith('synth/') or not fits(labels[i]) or not moves: continue
        items.append(ds.make_item(tok, ds.encode_text(labels[i]), w)); owner.append((i, True, moves)); continue
    ws = sent[pad]; t = int(t)
    for lab, own in [(ws[t], True)] + [(ws[j], False) for j in (t - 1, t + 1) if 0 <= j < len(ws) and ws[j] != ws[t]]:
        if fits(lab): items.append(ds.make_item(tok, ds.encode_text(lab), w)); owner.append((i, own, moves))
    if fits(ws[t]):
        for v in variants(i):
            vm = st.moves(v)
            if vm: items.append(ds.make_item(np.asarray(st.encode_word(v), np.int64), ds.encode_text(ws[t]), w)); owner.append((i, 'alt', vm))
losses = []
with torch.inference_mode():
    for k in range(0, len(items), 128):
        X, C, Y, W = (torch.stack(t) for t in zip(*items[k:k + 128]))
        X, C, Y, W = P.trim((X, C, Y, W), st.PAD)
        logits, _ = model(X.to('mps'), C.to('mps'), source=W.to('mps'))
        losses += F.cross_entropy(logits.transpose(1, 2), Y.to('mps'), ignore_index=P.IGNORE_INDEX, reduction='none').sum(1).cpu().tolist()
own, other, alt = {}, {}, {}
for (i, is_own, moves), l in zip(owner, losses):
    s = l / moves
    if is_own == 'alt': alt[i] = min(alt.get(i, np.inf), s)
    elif is_own: own[i] = s
    else: other[i] = min(other.get(i, np.inf), s)
page = lambda i: ids[i].rsplit('/', 2)[1] == 't'
cap = float(np.quantile([v for i, v in own.items() if not page(i)], a.worse))
print(f'own-label score cap {cap:.3f} ({a.worse:.0%} of word-list words fit at least this well)')
json.dump({ids[i]: [own[i], other.get(i)] for i in own if page(i)}, open(a.out + '.scores.json', 'w'))
why, out = Counter(), []
for i in range(len(data)):
    if ids[i].rsplit('/', 2)[1] == 't':
        if i not in own: why['label too long'] += 1; continue
        if not own[i] + a.lead < other.get(i, np.inf): why['a neighbour fits better'] += 1; continue
        if alt.get(i, np.inf) < own[i]: why['a piece more or less fits better'] += 1; continue
        if own[i] > cap: why['fits its label badly'] += 1; continue
        why['page word kept'] += 1
    out.append(dict(id=ids[i], label=labels[i], writer=writers[i], strokes=[np.asarray(s, float) for s in data.strokes(i)]))
print(dict(why))
save_strokes(out, a.out, unit=2e-3)
print('saved', a.out, len(out), 'records')
