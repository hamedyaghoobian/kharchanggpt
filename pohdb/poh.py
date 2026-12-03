"""Read POH-Db (InkML writepads + XML ground truths) and split WordGroup pads into labelled words by line."""
import glob, os, re, xml.etree.ElementTree as ET
from collections import Counter, defaultdict
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
NS = '{http://www.w3.org/2003/InkML}'


def truths():
    gt = {}
    for f in glob.glob(f'{ROOT}/GroundTruths/*/*.xml'):
        for t in ET.parse(f).getroot().iter('text'):
            gt[t.get('id')] = [l.text or '' for l in t.iter('line')]
    return gt


def pad(path):
    r = ET.parse(path).getroot()
    chans = [c.get('name') for c in r.iter(f'{NS}channel')]
    meta = {e.tag: (e.text or '').strip() for e in r.find(f'{NS}annotationXML')}
    strokes = []
    for tr in r.iter(f'{NS}trace'):
        rows = [p.split() for p in tr.text.strip().split(',') if p.strip()]
        a = np.array(rows, float)
        strokes.append(a)
    return {'id': os.path.basename(path)[:-6], 'type': meta.get('type'), 'writer': meta.get('writerId'), 'input': meta.get('input'),
            'hand': meta.get('hand'), 'truth': meta.get('truthId'), 'chans': chans, 'strokes': strokes}


def lines_of(strokes, k):
    """Split a WordGroup pad's strokes into k lines: one word per line, written top to bottom. Strokes are grouped by
    the gaps between their vertical centres (largest k-1 gaps), then kept in writing order within each line."""
    if k <= 1: return [list(range(len(strokes)))]
    cy = np.array([np.median(s[:, 1]) for s in strokes])
    order = np.argsort(cy)
    gaps = np.diff(cy[order])
    if len(gaps) < k - 1: return None
    cuts = sorted(np.argsort(gaps)[-(k - 1):])
    # a real line break is much bigger than the spread of a word's own strokes (dots, kaf bars)
    h = np.median([np.ptp(s[:, 1]) for s in strokes if len(s) > 3] or [1])
    if gaps[cuts].min() < 0.6 * h: return None
    groups, start = [], 0
    for c in cuts + [len(order) - 1]:
        groups.append(sorted(order[start:c + 1].tolist())); start = c + 1
    return groups


if __name__ == '__main__':
    gt = truths()
    pads = [pad(p) for p in sorted(glob.glob(f'{ROOT}/Writepads/*/*.inkml'))]
    print(len(pads), 'pads;', len(gt), 'ground truths; channels', Counter(tuple(p['chans']) for p in pads).most_common(2))
    print('by type x input:')
    for t in sorted({p['type'] for p in pads}):
        print(' ', t, dict(Counter(p['input'] for p in pads if p['type'] == t)))
    words = defaultdict(int)
    for p in pads:
        if p['truth'] in gt: words[(p['writer'], p['input'])] += sum(len(l.split()) for l in gt[p['truth']])
    pen = {w: n for (w, i), n in words.items() if i in ('Pen',)}
    print('writers', len({p['writer'] for p in pads}), '; writers with Pen input', len(pen), '; Pen words', sum(pen.values()),
          '; pen writers with >=300 words', sum(n >= 300 for n in pen.values()), '>=600', sum(n >= 600 for n in pen.values()))
    ok = bad = 0
    for p in pads:
        if p['type'] != 'WordGroup' or p['truth'] not in gt: continue
        g = lines_of(p['strokes'], len(gt[p['truth']]))
        ok += g is not None; bad += g is None
    print('WordGroup pads split into lines:', ok, 'ok,', bad, 'not')


def lines_by_time(strokes, k):
    """Split a pad's strokes into k lines, written one after another: the k contiguous runs (in writing order) whose
    strokes' heights vary least, weighted by ink. Short strokes (dots, small marks often added late) then join the
    line whose centre is nearest. None when the runs do not step down the page clearly."""
    n = len(strokes)
    if k <= 1: return [list(range(n))]
    if n < k: return None
    c = np.array([np.median(s[:, 1]) for s in strokes])
    ln = np.array([np.hypot(*np.diff(s[:, :2], axis=0).T).sum() if len(s) > 1 else 0 for s in strokes])
    w = np.maximum(ln, 0.05 * max(np.median(ln), 1e-6))
    W, S, Q = (np.r_[0, np.cumsum(v)] for v in (w, w * c, w * c * c))
    cost = lambda a, b: Q[b] - Q[a] - (S[b] - S[a]) ** 2 / (W[b] - W[a])
    INF = float('inf')
    D = np.full((k + 1, n + 1), INF); B = np.zeros((k + 1, n + 1), int); D[0, 0] = 0
    for j in range(1, k + 1):
        for b in range(j, n - (k - j) + 1):
            best, arg = INF, 0
            for a in range(j - 1, b):
                v = D[j - 1, a] + cost(a, b)
                if v < best: best, arg = v, a
            D[j, b], B[j, b] = best, arg
    cuts, b = [], n
    for j in range(k, 0, -1):
        a = B[j, b]; cuts.append((a, b)); b = a
    groups = [list(range(a, b)) for a, b in cuts[::-1]]
    means = np.array([np.average(c[g], weights=w[g]) for g in groups])
    h = np.median([np.ptp(s[:, 1]) for s, l in zip(strokes, ln) if l >= np.median(ln)] or [1])
    if (np.diff(means) < 0.5 * h).any(): return None
    short = ln < 0.25 * np.median(ln)
    out = [[i for i in g if not short[i]] for g in groups]
    for i in np.flatnonzero(short):
        out[int(np.argmin(np.abs(means - c[i])))].append(int(i))
    return [sorted(g) for g in out]
