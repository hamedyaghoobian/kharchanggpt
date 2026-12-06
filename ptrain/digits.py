"""Synthetic handwritten numbers from real ones: cut each writer's real numbers into single characters (digits, ٫, -),
then join that writer's own characters into new numbers.

  python digits.py poh2.hand.parquet poh3.hand.parquet [--per-writer 300] [--sheet cuts.png]

A real number is cut only when it falls into exactly as many separate pieces of ink as it has characters, and the
pieces were written left to right (Persian numbers are written that way, even inside right-to-left text). Each
character keeps its height against the baseline; the gap after it is taken from the same writer's real gaps."""
import argparse, sys, random
sys.path.insert(0, '../pengpt')
from collections import defaultdict, Counter
import numpy as np
from strokes import Strokes, save_strokes

DIGITS = '۰۱۲۳۴۵۶۷۸۹'
CHARS = set(DIGITS + '٫-')


def pieces(st):
    """Separate pieces of ink along x (strokes whose x-ranges overlap merge), each with the time of its first stroke."""
    iv = sorted((s[:, 0].min(), s[:, 0].max(), t) for t, s in enumerate(st))
    out = []
    for a, b, t in iv:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b); out[-1][2].append(t)
        else:
            out.append([a, b, [t]])
    return out


def cut(st, label):
    if not set(label) <= CHARS: return None
    p = pieces(st)
    if len(p) != len(label): return None
    first = [min(q[2]) for q in p]
    if first != sorted(first): return None          # not written left to right: likely a mis-cut, leave it
    # the number's own bottom line: where its tall digits end (۰, ٫ and - float above it)
    bottoms = [max(st[t][:, 1].max() for t in ts) for (a, b, ts), ch in zip(p, label) if ch in DIGITS[1:]]
    if not bottoms: return None
    y0 = float(np.median(bottoms))
    glyphs = []
    for (a, b, ts), ch in zip(p, label):
        glyphs.append((ch, [st[t] - [a, y0] for t in sorted(ts)], b - a))
    gaps = [p[j + 1][0] - p[j][1] for j in range(len(p) - 1)]
    return glyphs, gaps


def random_label(R):
    k = R.random()
    if k < 0.25: s = ''.join(R.choice(DIGITS) for _ in range(R.randint(1, 4)))                 # small numbers
    elif k < 0.40: s = R.choice(['۱۳', '۱۴']) + ''.join(R.choice(DIGITS) for _ in range(2))       # years
    elif k < 0.55: s = '۰۹' + ''.join(R.choice(DIGITS) for _ in range(9))                         # phone numbers
    elif k < 0.80:                                                                                # decimals
        s = (R.choice(['۰'] + list(DIGITS[1:])) + ''.join(R.choice(DIGITS) for _ in range(R.randint(0, 3))) + '٫'
             + ''.join(R.choice(DIGITS) for _ in range(R.randint(1, 4))))
    else: s = ''.join(R.choice(DIGITS) for _ in range(R.randint(5, 11)))                        # long numbers
    if s[0] == '۰' and len(s) > 1 and '٫' not in s and not s.startswith('۰۹'): s = R.choice(DIGITS[1:]) + s[1:]
    if R.random() < 0.1 and len(s) < 10: s = '-' + s
    return s


def compose(label, bank, gaps, R):
    st, x = [], 0.0
    for ch in label:                                  # left to right, as written
        g = R.choice(bank[ch])
        st += [s + [x, 0] for s in g[0]]
        x += g[1] + float(np.clip(R.choice(gaps), *np.quantile(gaps, [0.1, 0.9])))
    pts = np.concatenate(st)
    y = pts[:, 1]; h = np.bincount(((y - y.min()) / 0.01).astype(int))   # baseline as build.py sets it: the densest row
    y0 = y.min() + (np.argmax(np.convolve(h, np.ones(3) / 3, 'same')) + 0.5) * 0.01
    return [s - [pts[:, 0].max(), y0] for s in st]   # right edge at x = 0, as every word in the file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('out')
    ap.add_argument('--per-writer', type=int, default=300)
    ap.add_argument('--sheet', default='')
    a = ap.parse_args()
    S = Strokes(a.src); f = S.files[0]
    col = lambda k: [f.tables[k][j] for j in f.cols[k]]
    ids, labels, writers = col('id'), col('label'), col('writer')
    bank, gaps, why, cuts = defaultdict(lambda: defaultdict(list)), defaultdict(list), Counter(), []
    records = []
    for i in range(len(S)):
        st = [np.asarray(s, float) for s in S.strokes(i)]
        records.append(dict(id=ids[i], label=labels[i], writer=writers[i], strokes=st))
        if labels[i][0] not in DIGITS + '-': continue
        c = cut(st, labels[i])
        if c is None: why['not cut'] += 1; continue
        why['cut'] += 1; cuts.append((labels[i], c[0]))
        for ch, s, w in c[0]: bank[writers[i]][ch].append((s, w))
        gaps[writers[i]] += [g for g in c[1] if g > -0.02]
    print(dict(why))
    R = random.Random(0)
    made, skipped = 0, Counter()
    for w, b in bank.items():
        have = {ch for ch in DIGITS if b[ch]}
        if len(have) < 8 or not gaps[w]: skipped['too few digits'] += 1; continue
        n = 0
        while n < a.per_writer:
            lab = random_label(R)
            if not all(b[ch] for ch in lab): continue
            st = compose(lab, b, gaps[w], R)
            if np.ptp(np.concatenate(st)[:, 0]) > 3.0: continue
            records.append(dict(id=f'synth/{w}/{n}', label=lab, writer=w, strokes=st)); n += 1
        made += n
    print(f'{len(bank)} writers with cut digits; {made} synthetic numbers;', dict(skipped))
    if a.sheet: draw(a.sheet, cuts, [r for r in records if r['id'].startswith('synth/')], R)
    save_strokes(records, a.out, unit=2e-3)
    print('saved', a.out, len(records), 'records')


def draw(path, cuts, synth, R):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf', 18)
    k, rowh = 160, 70
    rows = R.sample(cuts, 14) + [(r['label'], None, r['strokes']) for r in R.sample(synth, 14)]
    im = Image.new('RGB', (1500, rowh * len(rows) + 20), 'white'); d = ImageDraw.Draw(im)
    pal = [(200, 30, 30), (30, 120, 30), (30, 60, 200), (160, 90, 0)]
    for n, row in enumerate(rows):
        oy = 50 + n * rowh
        if row[1] is not None:                         # a real number, each cut character in its own colour
            lab, glyphs = row; x = 1450 - sum(g[2] for g in glyphs) * k - 20 * len(glyphs)
            for j, (ch, st, w) in enumerate(glyphs):
                for s in st: line(d, [(x + px * k, oy + py * k) for px, py in s], pal[j % 4])
                d.text((x + w * k / 2 - 5, oy + 8), ch, fill=pal[j % 4], font=font); x += w * k + 20
            d.text((10, oy - 25), 'cut  ' + lab, fill=(0, 0, 0), font=font)
        else:
            lab, _, st = row
            for s in st: line(d, [(1450 + px * k, oy + py * k) for px, py in s], (0, 0, 0))
            d.text((10, oy - 25), 'made ' + lab, fill=(0, 0, 0), font=font)
    im.save(path); print(path)


def line(d, pts, col):
    if len(pts) <= 2 and abs(pts[0][0] - pts[-1][0]) + abs(pts[0][1] - pts[-1][1]) < 3:
        d.ellipse([pts[0][0] - 2, pts[0][1] - 2, pts[0][0] + 2, pts[0][1] + 2], fill=col)
    else:
        d.line(pts, fill=col, width=2)


if __name__ == '__main__':
    main()
