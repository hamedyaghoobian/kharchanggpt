"""Cut paragraph pages into words with a trained model choosing the cuts.

page.py cuts a page by geometry alone (words about as wide as their letters ask, cut at real spaces) and keeps a word
only when no other cut comes close; verify_pages.py then checks those words with a model. Here geometry only proposes:
every way of placing each word on the pieces of ink that geometry finds plausible (within --beam of the best
geometric cut). The model scores each proposal, log p(ink | word, writer) summed over the pen moves, and the cut of
the whole page is the one whose summed log-likelihood is highest. Every piece of ink belongs to exactly one word in
every cut, so whole cuts compare fairly. A word is kept when moving it costs the page at least --lead nats (its
max-marginal lead) and its own fit is no worse than the word-list words' (--worse).

  python page_model.py CKPT OUT.hand.parquet [--pages N] [--beam 6] [--lead 2]
  python page_model.py CKPT --test N      # precision on made-up lines of held-out writers' one-word ink, cuts known

The scoring model should not have trained on the words it judges; for --test the writers are the held-out ones."""
import argparse, glob, json, os, sys, zlib
from collections import Counter, defaultdict
import numpy as np, torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'pengpt'), os.path.join(HERE, '..', 'pohdb')]
import pengpt as P  # noqa: E402
import poh, build, page  # noqa: E402

NEG = -1e18
WHY = Counter()


def lattice(strokes, ws, fit=2.0, rmin=0.25, rmax=4.0, maxp=25):
    """page.cut_page's pieces and proposals, without its decisions: (pieces, line of each piece, {(a, b, t): geometric
    score}, forward, backward), or None. Width bounds are looser than page.py's: the model, not the width, decides."""
    L = page.lines_of_page(strokes)
    if L is None: WHY['no lines'] += 1; return None
    Pc, line_of = [], []
    for li, g in enumerate(L):
        for q in page.pieces(strokes, g)[::-1]:
            Pc.append(q); line_of.append(li)
    m, n = len(Pc), len(ws)
    if m < n: WHY['fewer pieces than words'] += 1; return None
    gaps = np.full(m + 1, np.nan)
    for a in range(1, m):
        if line_of[a] == line_of[a - 1]: gaps[a] = Pc[a - 1][0] - Pc[a][1]
    pos = gaps[~np.isnan(gaps)]; pos = pos[pos > 0]
    if len(pos) == 0: WHY['no gaps'] += 1; return None
    med = np.median(pos)
    want = np.array([build.letters(w) for w in ws])
    span = sum(max(Pc[a][1] for a in range(m) if line_of[a] == li) - min(Pc[a][0] for a in range(m) if line_of[a] == li)
               for li in range(len(L)))
    unit = span / want.sum()
    starts = {a for a in range(m) if a == 0 or line_of[a] != line_of[a - 1]}
    ok = lambda a: a in starts or gaps[a] > -0.5 * med
    cut = lambda a: 0.0 if a in starts or a == m else np.log(max(gaps[a], 0.15 * med) / med)
    edge = {}
    for t in range(n):
        for a in range(m):
            if not ok(a): continue
            x0, x1 = Pc[a][0], Pc[a][1]
            for b in range(a + 1, min(m, a + maxp) + 1):
                if b - 1 > a and line_of[b - 1] != line_of[a]: break
                x0, x1 = min(x0, Pc[b - 1][0]), max(x1, Pc[b - 1][1])
                if b < m and not ok(b): continue
                r = (x1 - x0) / (want[t] * unit)
                if r > rmax: break
                if r < rmin: continue
                edge[a, b, t] = -fit * np.log(r) ** 2 + cut(b)
    Fw, Bw = paths(edge, m, n)
    if Fw[m, n] <= NEG / 2: WHY['no cut fits'] += 1; return None
    return Pc, line_of, edge, Fw, Bw


def paths(score, m, n):
    """Forward and backward best scores over cuts that place words 0..n-1 in order on pieces 0..m-1."""
    by = defaultdict(list)
    for (a, b, t), s in score.items(): by[a, t].append((b, s))
    Fw = np.full((m + 1, n + 1), NEG); Fw[0, 0] = 0
    for t in range(n):
        for a in range(m):
            if Fw[a, t] <= NEG / 2: continue
            for b, s in by.get((a, t), ()):
                Fw[b, t + 1] = max(Fw[b, t + 1], Fw[a, t] + s)
    Bw = np.full((m + 1, n + 1), NEG); Bw[m, n] = 0
    for t in range(n - 1, -1, -1):
        for a in range(m - 1, -1, -1):
            for b, s in by.get((a, t), ()):
                if Bw[b, t + 1] > NEG / 2: Bw[a, t] = max(Bw[a, t], s + Bw[b, t + 1])
    return Fw, Bw


def best_cut(score, m, n):
    """The best cut, each word's max-marginal lead (how much worse the best cut that moves it is), and its total."""
    Fw, Bw = paths(score, m, n)
    total = Fw[m, n]
    if total <= NEG / 2: return None, None, None
    path, b = [], m
    for t in range(n, 0, -1):
        a = max((a for (a, bb, tt) in score if bb == b and tt == t - 1 and Fw[a, t - 1] > NEG / 2),
                key=lambda a: Fw[a, t - 1] + score[a, b, t - 1])
        path.append((a, b)); b = a
    path = path[::-1]
    alt = np.full(n, NEG)
    for (a, b, t), s in score.items():
        if (a, b) == path[t] or Fw[a, t] <= NEG / 2 or Bw[b, t + 1] <= NEG / 2: continue
        alt[t] = max(alt[t], Fw[a, t] + s + Bw[b, t + 1])
    return path, total - alt, total


def frame(strokes_of_word, scale):
    """A word's strokes in the model's frame, as build.py puts them: scaled, baseline and right edge at 0, resampled."""
    st = [s * scale for s in strokes_of_word]
    pts = np.concatenate(st)
    y0, x0 = build.baseline(pts, 0.01), pts[:, 0].max()
    return [build.resample(s - [x0, y0], build.SPACING) for s in st]


class Scorer:
    def __init__(self, ckpt, device):
        self.model, self.ds, self.cfg, ck = P.load_for_sampling(ckpt, device)
        self.model.eval(); self.device = device
        self.src = {w: i for i, w in enumerate(ck['sources'])}
        self.st = self.ds.stroke_tok

    def fits(self, text):
        return len(text.encode()) <= self.cfg.max_text_length

    @torch.inference_mode()
    def nll(self, inks, texts, writer, batch=128):
        """Summed negative log-likelihood (nats) and pen moves of each ink under its text, in this writer's hand."""
        w = self.src.get(writer, self.src.get('', 0))
        items, moves = [], []
        for ink, text in zip(inks, texts):
            items.append(self.ds.make_item(np.asarray(self.st.encode_word(ink), np.int64), self.ds.encode_text(text), w))
            moves.append(max(1, self.st.moves(ink)))
        out = []
        for k in range(0, len(items), batch):
            X, C, Y, W = (torch.stack(t) for t in zip(*items[k:k + batch]))
            X, C, Y, W = P.trim((X, C, Y, W), self.st.PAD)
            logits, _ = self.model(X.to(self.device), C.to(self.device), source=W.to(self.device))
            out += F.cross_entropy(logits.transpose(1, 2), Y.to(self.device), ignore_index=P.IGNORE_INDEX,
                                   reduction='none').sum(1).cpu().tolist()
        return np.array(out), np.array(moves)


def cut_with_model(scorer, strokes, ws, writer, scale, beam=6.0):
    """Model-chosen cut of one page: [(word index, stroke indices, lead in nats, nats per move)], or [] with WHY."""
    lat = lattice(strokes, ws)
    if lat is None: return []
    Pc, line_of, edge, Fw, Bw = lat
    m, n = len(Pc), len(ws)
    top = Fw[m, n]
    keep = {k: s for k, s in edge.items() if Fw[k[0], k[2]] + s + Bw[k[1], k[2] + 1] >= top - beam}
    if not all(scorer.fits(w) for w in ws): WHY['label too long'] += 1; return []
    grp = lambda a, b: sorted(i for q in Pc[a:b] for i in q[2])
    keys = list(keep)
    nll, moves = scorer.nll([P.to_points(frame([strokes[i] for i in grp(a, b)], scale)) for a, b, t in keys], [ws[t] for a, b, t in keys], writer)
    score = {k: -v for k, v in zip(keys, nll)}
    rate = {k: v / mv for k, v, mv in zip(keys, nll, moves)}
    path, lead, _ = best_cut(score, m, n)
    if path is None: WHY['no cut in beam'] += 1; return []
    WHY['pages cut'] += 1
    return [(t, grp(a, b), float(lead[t]), float(rate[a, b, t])) for t, (a, b) in enumerate(path)]


def page_scale(strokes, ws):
    """build.py scales each writer to a common word height; a page's own words stand in for the writer's: the median
    2-98% height of page.py's geometric words, else of the page's pieces."""
    got, _ = page.cut_page(strokes, ws)
    hts = [np.ptp(np.quantile(np.concatenate([strokes[i] for i in ix])[:, 1], [0.02, 0.98])) for _, ix in got]
    if len(hts) < 3:
        L = page.lines_of_page(strokes) or [list(range(len(strokes)))]
        hts = [np.ptp(np.quantile(np.concatenate([strokes[i] for i in q[2]])[:, 1], [0.02, 0.98]))
               for g in L for q in page.pieces(strokes, g)]
        hts = [h for h in hts if h > 0]
        if not hts: return None
        return build.INK_HEIGHT / (1.4 * float(np.median(hts)))   # pieces are shorter than words
    return build.INK_HEIGHT / float(np.median(hts))


def made_up_pages(n_pages, seed=0, per=(6, 14), holdout=8):
    """Lines of held-out writers' one-word ink (WordGroup pads, one word a line), laid right to left with gaps drawn
    from tight to loose, wrapped onto 2-3 lines: pages whose true cuts are known."""
    gt = poh.truths()
    by = defaultdict(list)
    for path in sorted(glob.glob(f'{poh.ROOT}/Writepads/WordGroup/*.inkml')):
        p = poh.pad(path)
        writer = f"{p['input'].lower()}-{p['writer']}"
        if p['input'] not in ('Pen', 'TouchPen', 'Touch') or p['truth'] not in gt: continue
        if zlib.crc32(writer.encode()) % holdout: continue
        strokes = [s[:, :2] for s in p['strokes'] if len(s)]
        lines = gt[p['truth']]
        groups = poh.lines_by_time(strokes, len(lines))
        if groups is None: continue
        for text, g in zip(lines, groups):
            if len(text.split()) == 1 and g: by[writer].append((text, [strokes[i] for i in g]))
    rng = np.random.default_rng(seed)
    writers = [w for w, v in by.items() if len(v) >= per[1]]
    out = []
    for k in range(n_pages):
        w = writers[rng.integers(len(writers))]
        pick = rng.choice(len(by[w]), size=rng.integers(*per), replace=False)
        words = [by[w][i] for i in pick]
        h = np.median([np.ptp(np.concatenate(s)[:, 1]) for _, s in words])
        n_lines = rng.integers(2, 4)
        strokes, truth, ws, y = [], [], [], 0.0
        per_line = np.array_split(np.arange(len(words)), n_lines)
        for li, idx in enumerate(per_line):
            x = 0.0
            for i in idx:
                text, st = words[i]
                pts = np.concatenate(st)
                dx = x - pts[:, 0].max(); dy = y - build.baseline(pts, 0.01 * h)
                ix = list(range(len(strokes), len(strokes) + len(st)))
                strokes += [s + [dx, dy] for s in st]          # strokes of one word in their written order
                truth.append(ix); ws.append(text)
                x = x - np.ptp(pts[:, 0]) - h * rng.uniform(-0.05, 0.6)
            y += 2.2 * h
        out.append(dict(writer=w, strokes=strokes, ws=ws, truth=truth))
    return out


def test(scorer, n, lead, worse_cap, beam):
    pages = made_up_pages(n)
    c, cand = Counter(), []
    for pg in pages:
        scale = page_scale(pg['strokes'], pg['ws'])
        geo, _ = page.cut_page(pg['strokes'], pg['ws'])
        for t, ix in geo:
            c['geometric kept'] += 1; c['geometric right'] += sorted(ix) == pg['truth'][t]
        got = cut_with_model(scorer, pg['strokes'], pg['ws'], pg['writer'], scale, beam) if scale else []
        c['words'] += len(pg['ws'])
        for t, ix, ld, rate in got:
            cand.append((ld, rate, sorted(ix) == pg['truth'][t]))
            if ld >= lead and rate <= worse_cap:
                c['model kept'] += 1; c['model right'] += sorted(ix) == pg['truth'][t]
    p = lambda a, b: f"{c[a]}/{c[b]} = {c[a] / max(1, c[b]):.1%}"
    print(f"{n} made-up pages, {c['words']} words, held-out writers")
    print(f"  geometry (page.py):  kept {p('geometric kept', 'words')}, right {p('geometric right', 'geometric kept')}")
    print(f"  model (lead {lead}): kept {p('model kept', 'words')}, right {p('model right', 'model kept')}")
    print('  ', dict(WHY))
    print('  lead  worse  kept   right')
    for L in (2, 1, 0.5, 0):
        for W in (1.135, 1.3, 1.5, 1e9):
            k = [r for ld, rate, r in cand if ld >= L and rate <= W]
            print(f'  {L:<4}  {W:<5.4g}  {len(k) / max(1, c["words"]):5.1%}  {sum(k) / max(1, len(k)):5.1%}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('out', nargs='?', default='')
    ap.add_argument('--test', type=int, default=0)
    ap.add_argument('--pages', type=int, default=0)
    ap.add_argument('--beam', type=float, default=6.0)
    ap.add_argument('--lead', type=float, default=2.0)
    ap.add_argument('--worse', type=float, default=1.135, help='nats per move: no worse than 97%% of word-list words')
    ap.add_argument('--device', default='mps')
    a = ap.parse_args()
    scorer = Scorer(a.ckpt, a.device)
    if a.test:
        return test(scorer, a.test, a.lead, a.worse, a.beam)
    import xml.etree.ElementTree as ET
    txt = {}
    for f in glob.glob(f'{poh.ROOT}/GroundTruths/Text/*.xml'):
        for t in ET.parse(f).getroot().iter('text'): txt[t.get('id')] = t.find('content').text or ''
    paths_ = sorted(glob.glob(f'{poh.ROOT}/Writepads/Text/*.inkml'))[:a.pages or None]
    out, why = [], Counter()
    for k, path in enumerate(paths_):
        p = poh.pad(path)
        if p['input'] not in ('Pen', 'TouchPen', 'Touch') or p['truth'] not in txt: continue
        writer = f"{p['input'].lower()}-{p['writer']}"
        strokes = [s[:, :2] for s in p['strokes'] if len(s)]
        ws = txt[p['truth']].split()
        scale = page_scale(strokes, ws)
        if not scale: why['no scale'] += len(ws); continue
        for t, ix, ld, rate in cut_with_model(scorer, strokes, ws, writer, scale, a.beam):
            if ld < a.lead: why['unsure'] += 1; continue
            if rate > a.worse: why['fits badly'] += 1; continue
            why['kept'] += 1
            out.append(dict(id=f"{p['id']}/t/{t}", label=ws[t], writer=writer, lead=min(float(ld), 1e9), rate=float(rate),
                            strokes=frame([strokes[i] for i in ix], scale)))
        if k % 100 == 0: print(k, len(paths_), dict(why), dict(WHY), flush=True)
    print(dict(why), dict(WHY))
    from strokes import save_strokes
    save_strokes(out, a.out, unit=2e-3)
    print('saved', a.out, len(out), 'page words from', len({r['writer'] for r in out}), 'writers')


if __name__ == '__main__':
    main()
