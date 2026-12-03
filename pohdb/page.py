"""Paragraph pages (POH-Db 'Text' pads): one sentence, wrapped by the writer onto however many lines it took. The label
is the sentence with no line breaks, so the lines are found from the ink, then the whole page is cut into its words in
one pass, the same way build.split_fit scores a line: words about as wide as their letters ask, cut at real spaces.

Each word is kept or dropped on its own: kept when no other way of cutting it comes close (its max-marginal lead)."""
import numpy as np
from build import letters


def pieces(strokes, idx, frac=0.25):
    """Pieces of ink along x, as build.pieces, but a stroke joins the piece before it only when they overlap by more
    than a quarter of the narrower one: a dot over its letter joins, the tail of a kaf's bar over the next word does not."""
    iv = sorted((strokes[i][:, 0].min(), strokes[i][:, 0].max(), i) for i in idx)
    out = []
    for a, b, i in iv:
        if out:
            ov = out[-1][1] - a
            if ov > 0 and ov > frac * min(b - a, out[-1][1] - out[-1][0]) or ov >= b - a:
                out[-1][1] = max(out[-1][1], b); out[-1][2].append(i); continue
        out.append([a, b, [i]])
    return out

NEG = -1e18
from collections import Counter
WHY = Counter()


def lines_of_page(strokes, kmax=14):
    """Lines in writing order (poh.lines_by_time: runs of strokes at one height, stepping down the page): the most
    lines whose every break is a real one, where the pen goes back to the right: the new line's first long strokes
    start well right of where the last line's long strokes ended."""
    import poh
    if len(strokes) < 2: return None
    ln = np.array([np.hypot(*np.diff(s[:, :2], axis=0).T).sum() if len(s) > 1 else 0 for s in strokes])
    long_ = ln >= 0.25 * np.median(ln)
    xs = np.concatenate([s[:, 0] for s in strokes]); width = np.ptp(xs)

    def real(g):
        for g0, g1 in zip(g, g[1:]):
            a = [i for i in g0 if long_[i]][-2:]; b = [i for i in g1 if long_[i]][:2]
            if not a or not b: return False
            if max(strokes[i][:, 0].max() for i in b) - min(strokes[i][:, 0].min() for i in a) < 0.3 * width: return False
        return True

    best = None
    for k in range(1, min(kmax, len(strokes)) + 1):
        g = poh.lines_by_time(strokes, k)
        if g is not None and real(g): best = g
    return best


def cut_page(strokes, ws, fit=2.0, margin=0.4, variants=False):
    """[(word index, stroke indices)] for the words that cut clearly; also returns the number of lines found (0: none)."""
    L = lines_of_page(strokes)
    if L is None: WHY['no lines'] += 1; return [], 0
    # every piece of ink on the page, in reading order: each line right to left, lines top to bottom
    P, line_of = [], []
    for li, g in enumerate(L):
        for q in pieces(strokes, g)[::-1]:
            P.append(q); line_of.append(li)
    m, n = len(P), len(ws)
    if m < n: WHY['fewer pieces than words'] += 1; return [], len(L)
    gaps = np.full(m + 1, np.nan)                 # gaps[a]: the space before piece a (between a-1 and a), same line only
    for a in range(1, m):
        if line_of[a] == line_of[a - 1]: gaps[a] = P[a - 1][0] - P[a][1]   # right to left: previous is to the right
    pos = gaps[~np.isnan(gaps)]; pos = pos[pos > 0]
    if len(pos) == 0: return [], len(L)
    med = np.median(pos)
    want = np.array([letters(w) for w in ws])
    span = sum(max(P[a][1] for a in range(m) if line_of[a] == li) - min(P[a][0] for a in range(m) if line_of[a] == li)
               for li in range(len(L)))
    unit = span / want.sum()
    line_start = {a for a in range(m) if a == 0 or line_of[a] != line_of[a - 1]}

    def cut_ok(a):        # a word may start at piece a: a space, or two words that touch only a little
        return a in line_start or gaps[a] > -0.5 * med

    def cut_score(a):
        return 0.0 if a in line_start or a == m else np.log(max(gaps[a], 0.15 * med) / med)

    MAXP = 25
    edge = {}             # (a, b, t): score of word t covering pieces [a, b), its own width term plus the cut after it
    for t in range(n):
        for a in range(m):
            if not cut_ok(a): continue
            x0, x1 = P[a][0], P[a][1]
            for b in range(a + 1, min(m, a + MAXP) + 1):
                if b - 1 > a and line_of[b - 1] != line_of[a]: break
                x0, x1 = min(x0, P[b - 1][0]), max(x1, P[b - 1][1])
                if b < m and not cut_ok(b): continue
                r = (x1 - x0) / (want[t] * unit)
                if r > 3.0: break
                if r < 0.33: continue
                edge[a, b, t] = -fit * np.log(r) ** 2 + cut_score(b), r
    F = np.full((m + 1, n + 1), NEG); F[0, 0] = 0
    back = {}
    by_a = {}
    for (a, b, t), v in edge.items(): by_a.setdefault((a, t), []).append((b, v[0]))
    for t in range(n):
        for a in range(m):
            if F[a, t] <= NEG / 2: continue
            for b, s in by_a.get((a, t), ()):
                if F[a, t] + s > F[b, t + 1]: F[b, t + 1] = F[a, t] + s; back[b, t + 1] = a
    if F[m, n] <= NEG / 2: WHY['no cut fits'] += 1; return [], len(L)
    B = np.full((m + 1, n + 1), NEG); B[m, n] = 0
    for t in range(n - 1, -1, -1):
        for a in range(m - 1, -1, -1):
            for b, s in by_a.get((a, t), ()):
                if B[b, t + 1] > NEG / 2: B[a, t] = max(B[a, t], s + B[b, t + 1])
    best = F[m, n]
    path, b = [], m
    for t in range(n, 0, -1):
        a = back[b, t]; path.append((a, b)); b = a
    path = path[::-1]
    alt = np.full(n, NEG)                         # best score of any cut that puts word t elsewhere
    for (a, b, t), (s, r) in edge.items():
        if (a, b) == path[t]: continue
        if F[a, t] > NEG / 2 and B[b, t + 1] > NEG / 2: alt[t] = max(alt[t], F[a, t] + s + B[b, t + 1])
    # every line must hold about as many letters as its ink is wide, or the lines (or the words on them) are wrong
    for li in range(len(L)):
        ts = [t for t, (a, b) in enumerate(path) if line_of[a] == li]
        if not ts: WHY['empty line'] += 1; return [], len(L)
        xs = [x for a in range(m) if line_of[a] == li for x in P[a][:2]]
        r = (max(xs) - min(xs)) / (want[ts].sum() * unit)
        if not 0.67 <= r <= 1.5: WHY['line width'] += 1; return [], -len(L)
    out = []
    for t, (a, b) in enumerate(path):
        r = edge[a, b, t][1]
        need = margin * 4 if '‌' in ws[t] else margin
        if best - alt[t] < need: WHY['word unsure'] += 1; continue
        if not 0.5 <= r <= 2.0: WHY['word width'] += 1; continue
        grp = lambda a, b: sorted(i for q in P[a:b] for i in q[2])
        alts = []                                  # the same word one piece longer or shorter at either end
        if a > 0 and line_of[a - 1] == line_of[a]: alts.append(grp(a - 1, b))
        if b < m and line_of[b] == line_of[a]: alts.append(grp(a, b + 1))
        if b - a > 1: alts += [grp(a + 1, b), grp(a, b - 1)]
        out.append((t, grp(a, b)) if not variants else (t, grp(a, b), alts))
    WHY['pages cut'] += 1
    return out, len(L)
