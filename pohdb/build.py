"""POH-Db words -> PenGPT's handwriting file (one word a row, labelled, with its writer).

  python build.py out.hand.parquet [--inputs Pen,TouchPen,Touch]

WordGroup pads hold one word a line; WordGroup2/3 two or three, split at the widest gaps between the pieces of ink.
Every word is put in PenGPT's frame: y down, the baseline (the densest row of ink) at y = 0, the word's right edge at
x = 0 (Persian starts there), points 0.01 apart, and each writer's words scaled together so that their median ink
height is PenGPT's 0.22 (a writer's tall and short words keep their sizes against each other)."""
import argparse, glob, sys, os
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import poh

INK_HEIGHT, SPACING = 0.22, 0.01
SIGNS = set('×÷+-=')


def pieces(strokes, idx):
    """Pieces of ink along x: strokes whose x-ranges overlap (a dot above its letter) merge into one."""
    iv = sorted((strokes[i][:, 0].min(), strokes[i][:, 0].max(), i) for i in idx)
    out = []
    for a, b, i in iv:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b); out[-1][2].append(i)
        else:
            out.append([a, b, [i]])
    return out


def split_words(strokes, idx, k):
    """Cut one line into k words at its k-1 widest gaps; refuse when those gaps are not clearly wider than the rest."""
    if k == 1: return [sorted(idx)]
    p = pieces(strokes, idx)
    if len(p) < k: return None
    gaps = np.array([p[j + 1][0] - p[j][1] for j in range(len(p) - 1)])
    order = np.argsort(gaps)[::-1]
    cut, rest = gaps[order[:k - 1]], gaps[order[k - 1:]]
    if rest.size and cut.min() < 1.3 * rest.max(): return None
    cuts = sorted(order[:k - 1])
    words, start = [], 0
    for c in list(cuts) + [len(p) - 1]:
        words.append(sorted(i for q in p[start:c + 1] for i in q[2])); start = c + 1
    return words[::-1]   # right to left: the first word of the line is the rightmost


def sign_ok(strokes, piece, sign, p):
    """A sign's piece should look like one: '-' flat, × ÷ + about square, none much wider than the line's digits."""
    pts = np.concatenate([strokes[i] for i in piece]); w, h = np.ptp(pts, 0) + 1e-6
    digit_w = np.median([q[1] - q[0] for q in p]) if p else w
    if not 0.3 * digit_w < w < (1.5 if sign == '-' else 2.5) * digit_w: return False
    n = len(piece)                                          # strokes: '-' one, '×' '+' two, '÷' a bar and two dots
    if not {'-': n == 1, '×': n in (1, 2), '+': n == 2, '÷': n >= 2}.get(sign, True): return False
    return h < 0.4 * w if sign == '-' else 0.4 < h / w < 2.5


NARROW, WIDE = set('اآأدذرزژوة'), set('سشصضقفکگ')


def letters(word):
    """How wide a word should be, in letters: narrow ones (ا د ر و) count half, the wide (س ش ص ک) one and a half."""
    return max(0.5, sum(0.5 if c in NARROW else 1.5 if c in WIDE else 1.0 for c in word if c.isalpha()) + 0.3 * sum(c in '،.:!؟' for c in word))


def split_fit(strokes, idx, ws, fit=2.0, margin=0.4):
    """Cut a line into its k words at the gaps that make each word about as wide as its letters ask, and are wide gaps:
    every way of choosing k-1 of the gaps between pieces of ink is scored, the best kept. Refused when a chosen gap is
    not a real space, or a word comes out under half or over twice the width its letters ask."""
    import itertools
    k = len(ws)
    if k == 1: return [sorted(idx)]
    p = pieces(strokes, idx)
    if len(p) < k: return None
    gaps = np.array([p[j + 1][0] - p[j][1] for j in range(len(p) - 1)])
    pos = gaps[gaps > 0]
    if len(pos) < k - 1: return None
    med = np.median(pos)
    want = np.array([letters(w) for w in ws[::-1]])          # left to right on the page
    unit = (p[-1][1] - p[0][0] - 0) / want.sum()
    best, second = None, -np.inf
    for cuts in itertools.combinations(range(len(gaps)), k - 1):
        if (gaps[list(cuts)] <= 0).any(): continue
        edges = [0, *[c + 1 for c in cuts], len(p)]
        w = np.array([p[b - 1][1] - p[a][0] for a, b in zip(edges, edges[1:])])
        r = w / (want * unit)
        score = np.log(gaps[list(cuts)] / med).sum() - fit * (np.log(np.maximum(r, 1e-3)) ** 2).sum()
        if best is None or score > best[0]: second, best = (best[0] if best else -np.inf), (score, edges, r)
        elif score > second: second = score
    if best is None: return None
    # a close second way to cut: unsure. A half-space word (آن‌ها) has a gap of its own inside it, so asks for a wider lead
    if best[0] - second < (margin * 4 if any('\u200c' in w for w in ws) else margin): return None
    _, edges, r = best
    if (r < 0.5).any() or (r > 2.0).any(): return None
    words = [sorted(i for q in p[a:b] for i in q[2]) for a, b in zip(edges, edges[1:])]
    return words[::-1]   # right to left: the first word of the line is the rightmost


def split_sum(strokes, idx, ws):
    """'۶۹۷٫۷۱۲۸ × ۰٫۷۹۶۴': the sign and the two numbers. Every sum whose order could be told was written as maths,
    first number on the left (checked on a sheet), so the pieces of ink are read that way. Cut at the two widest gaps,
    or else one piece per character with the sign the piece at its place; the sign's shape is checked either way."""
    if len(ws) != 3: return [], 'not 3 words'
    p = pieces(strokes, idx)
    parts = split_words(strokes, idx, 3)                    # right to left
    if parts is not None:
        right, mid, left = parts
        if len(pieces(strokes, mid)) != 1 or not sign_ok(strokes, mid, ws[1], p): return [], 'sign not a sign'
        if (len(pieces(strokes, left)), len(pieces(strokes, right))) == (len(ws[0]), len(ws[2])):
            return [(ws[1], mid), (ws[0], left), (ws[2], right)], 'gaps'
        return [], 'numbers do not fit'
    n0, n2 = len(ws[0]), len(ws[2])
    if len(p) != n0 + 1 + n2: return [], 'pieces != characters'
    if [min(q[2]) for q in p] != sorted(min(q[2]) for q in p): return [], 'not written left to right'
    if not sign_ok(strokes, p[n0][2], ws[1], p): return [], 'sign not a sign'
    grp = lambda a, b: sorted(i for q in p[a:b] for i in q[2])
    return [(ws[1], p[n0][2]), (ws[0], grp(0, n0)), (ws[2], grp(n0 + 1, len(p)))], 'pieces'


def split_by_time(strokes, idx, k):
    """Words are written one after another, right to left: the k runs in writing order whose strokes' x vary least
    (poh.lines_by_time turned on its side), kept only when each word lies clearly left of the one before."""
    idx = sorted(idx)
    sub = [np.c_[strokes[i][:, 1], -strokes[i][:, 0]] for i in idx]   # 'down the page' becomes 'leftward'
    g = poh.lines_by_time(sub, k)
    if g is None: return None
    words = [[idx[j] for j in w] for w in g]
    if any(not w for w in words): return None
    xs = [np.concatenate([strokes[i] for i in w])[:, 0] for w in words]
    h = np.median([np.ptp(strokes[i][:, 1]) for i in idx])
    for a, b in zip(xs, xs[1:]):   # b is left of a: little overlap allowed (a long tail, a dot)
        if np.quantile(b, 0.9) > np.quantile(a, 0.1) + 0.1 * h: return None
    return words


def resample(st, step):
    if len(st) < 2: return st
    seg = np.hypot(*np.diff(st, axis=0).T); cum = np.r_[0, np.cumsum(seg)]
    if cum[-1] < step: return st[[0, -1]] if cum[-1] > step / 4 else st[:1]
    n = int(np.ceil(cum[-1] / step))
    t = np.linspace(0, cum[-1], n + 1)
    return np.c_[np.interp(t, cum, st[:, 0]), np.interp(t, cum, st[:, 1])]


def baseline(pts, bin_):
    """The row with the most ink: Persian letters sit on and join along it."""
    y = pts[:, 1]
    lo = y.min()
    h = np.bincount(((y - lo) / bin_).astype(int))
    h = np.convolve(h, np.ones(3) / 3, 'same')
    return lo + (np.argmax(h) + 0.5) * bin_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--inputs', default='Pen,TouchPen,Touch')
    ap.add_argument('--min-words', type=int, default=40)
    ap.add_argument('--fit', action=argparse.BooleanOptionalAction, default=True)   # cut by letter-count widths
    ap.add_argument('--by-time', action=argparse.BooleanOptionalAction, default=False)   # tried: too many wrong cuts
    ap.add_argument('--text', default='', help='also cut the paragraph pages (page.py); their words go here, as their own file')
    a = ap.parse_args()
    inputs = set(a.inputs.split(','))
    gt = poh.truths()
    raw, why = [], Counter()
    for path in sorted(glob.glob(f'{poh.ROOT}/Writepads/*/*.inkml')):
        p = poh.pad(path)
        if p['input'] not in inputs or p['type'] not in ('WordGroup', 'WordGroup2', 'WordGroup3', 'NumberGroup') or p['truth'] not in gt:
            continue
        lines = gt[p['truth']]
        strokes = [s[:, :2] for s in p['strokes'] if len(s)]
        groups = poh.lines_by_time(strokes, len(lines))
        if groups is None: why['line split'] += len(lines); continue
        for li, (text, g) in enumerate(zip(lines, groups)):
            ws = text.split()
            if not ws or not g: continue
            if p['type'] == 'NumberGroup' and len(ws) != 1:
                got = split_sum(strokes, g, ws); why[f'sum {got[1]}'] += 1
                for wi, (w, ix) in enumerate(got[0]):
                    raw.append(dict(text=w, writer=f"{p['input'].lower()}-{p['writer']}", pad=p['id'], line=li, word=wi,
                                    strokes=[strokes[i] for i in ix], ref=[strokes[i] for i in g]))
                continue
            parts = split_fit(strokes, g, ws) if a.fit else split_words(strokes, g, len(ws))
            if parts is None and a.by_time:
                parts = split_by_time(strokes, g, len(ws)); why['by time'] += parts is not None
            if parts is None: why['word split'] += len(ws); continue
            for wi, (w, ix) in enumerate(zip(ws, parts)):
                raw.append(dict(text=w, writer=f"{p['input'].lower()}-{p['writer']}", pad=p['id'], line=li, word=wi,
                                strokes=[strokes[i] for i in ix]))
    if a.text:
        import page, json, xml.etree.ElementTree as ET
        txt = {}
        for f in glob.glob(f'{poh.ROOT}/GroundTruths/Text/*.xml'):
            for t in ET.parse(f).getroot().iter('text'): txt[t.get('id')] = t.find('content').text or ''
        sentences, cuts = {}, {}
        for path in sorted(glob.glob(f'{poh.ROOT}/Writepads/Text/*.inkml')):
            p = poh.pad(path)
            if p['input'] not in inputs or p['truth'] not in txt: continue
            strokes = [s[:, :2] for s in p['strokes'] if len(s)]
            ws = txt[p['truth']].split()
            got, _ = page.cut_page(strokes, ws, variants=True)
            sentences[p['id']] = ws
            for t, ix, alts in got:
                cuts[f"{p['id']}/t/{t}"] = dict(ix=ix, alts=alts, path=path)
                raw.append(dict(text=ws[t], writer=f"{p['input'].lower()}-{p['writer']}", pad=p['id'], line='t', word=t,
                                strokes=[strokes[i] for i in ix], page=True))
        print('paragraph pages:', dict(page.WHY))
        json.dump(sentences, open(a.text, 'w'), ensure_ascii=False)
        json.dump(cuts, open(a.text.replace('.json', '') + '.cuts.json', 'w'))
    print(f'{len(raw)} words cut;', dict(why))
    by = defaultdict(list)
    for r in raw: by[r['writer']].append(r)
    out = []
    for writer, rs in by.items():
        if len(rs) < a.min_words: why['writer too few words'] += len(rs); continue
        hts = [np.ptp(np.quantile(np.concatenate(r['strokes'])[:, 1], [0.02, 0.98])) for r in rs]
        med = float(np.median(hts))
        if not med > 0: continue
        scale = INK_HEIGHT / med
        for r, h in zip(rs, hts):
            sign = r['text'] in SIGNS
            if not (sign or 0.25 < h / med < 4): why['size'] += 1; continue
            st = [s * scale for s in r['strokes']]
            pts = np.concatenate(st)
            if np.ptp(pts[:, 0]) > 3.0: why['too wide'] += 1; continue
            # a sum's words sit on the sum's own line (a lone sign has none of its own)
            y0, x0 = baseline(np.concatenate(r['ref']) * scale if 'ref' in r else pts, 0.01), pts[:, 0].max()
            st = [resample(s - [x0, y0], SPACING) for s in st]
            out.append(dict(id=f"{r['pad']}/{r['line']}/{r['word']}", label=r['text'], writer=writer, strokes=st))
    print(f'{len(out)} words from {len({r["writer"] for r in out})} writers;', dict(why))
    print('by input:', Counter(r['writer'].split('-')[0] for r in out))
    print('numbers:', sum(r['label'][0] in '-۰۱۲۳۴۵۶۷۸۹' and r['label'] not in SIGNS for r in out),
          'signs:', Counter(r['label'] for r in out if r['label'] in SIGNS))
    n = Counter(r['writer'] for r in out)
    print('writers with >=150 words', sum(v >= 150 for v in n.values()), '>=300', sum(v >= 300 for v in n.values()))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../pengpt'))
    from strokes import save_strokes
    save_strokes(out, a.out, unit=2e-3)
    print('saved', a.out)


if __name__ == '__main__':
    main()
