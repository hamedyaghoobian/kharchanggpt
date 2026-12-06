"""= for the sums. POH-Db has none, so each one is made from two of the writers' real minus bars (one-stroke '-'):
the bars nearly level and about as long as each other, one under the other with a gap of a third to a half of their
length, usually the top one drawn first, at the height the minus signs sit at.

  python equals.py poh11.hand.parquet poh12.hand.parquet [--per-writer 3] [--sheet equals.png]"""
import argparse, sys, random
sys.path.insert(0, '../pengpt'); sys.path.insert(0, '../pohdb')
import numpy as np
from strokes import Strokes, save_strokes
from build import resample, SPACING
from times import wobble


def level(s, R):
    """A bar turned to lie nearly flat (within 5 degrees), about its middle."""
    d = s[-1] - s[0]; a = -np.arctan2(d[1], d[0]) + (np.pi if d[0] < 0 else 0) + np.radians(R.uniform(-5, 5))
    M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); c = s.mean(0)
    return (s - c) @ M.T


def make(bars, ymids, R):
    a, b = (level(R.choice(bars), R) for _ in range(2))
    L = R.choice([np.ptp(x[:, 0]) for x in bars]); L = float(np.clip(L, 0.06, 0.13))
    a = a * L / max(np.ptp(a[:, 0]), 1e-3); b = b * L * R.uniform(0.85, 1.15) / max(np.ptp(b[:, 0]), 1e-3)
    g = L * R.uniform(0.3, 0.55); dx = L * R.uniform(-0.12, 0.12)
    top, bottom = a + [0, -g / 2], b + [dx, g / 2]
    if R.random() < 0.25: top = top[::-1]
    if R.random() < 0.25: bottom = bottom[::-1]
    st = [top, bottom] if R.random() < 0.9 else [bottom, top]
    y = R.choice(ymids)
    return [wobble(s, R, 0.002) + [0, y] for s in st]


def ok(st):
    p, q = st
    if any(np.ptp(s[:, 1]) > 0.3 * np.ptp(s[:, 0]) for s in st): return False
    if any(np.hypot(*np.diff(s, axis=0).T).sum() > 1.4 * np.ptp(s[:, 0]) for s in st): return False   # drawn back and forth
    ov = min(p[:, 0].max(), q[:, 0].max()) - max(p[:, 0].min(), q[:, 0].min())
    return ov > 0.6 * min(np.ptp(p[:, 0]), np.ptp(q[:, 0])) and abs(p[:, 1].mean() - q[:, 1].mean()) > 0.015


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('out')
    ap.add_argument('--per-writer', type=int, default=3)
    ap.add_argument('--sheet', default='')
    a = ap.parse_args()
    S = Strokes(a.src); f = S.files[0]
    col = lambda k: [f.tables[k][j] for j in f.cols[k]]
    ids, labels, writers = col('id'), col('label'), col('writer')
    records = [dict(id=ids[i], label=labels[i], writer=writers[i], strokes=[np.asarray(s, float) for s in S.strokes(i)])
               for i in range(len(S))]
    bars = [r['strokes'][0] for r in records if r['label'] == '-' and len(r['strokes']) == 1 and len(r['strokes'][0]) > 3
            and np.ptp(r['strokes'][0][:, 0]) >= 0.05]
    ymids = [b[:, 1].mean() for b in bars]
    print(len(bars), 'real minus bars to build from; height', np.round(np.quantile(ymids, [0.1, 0.5, 0.9]), 3))
    R, made = random.Random(2), []
    for w in sorted({r['writer'] for r in records}):
        n = 0
        while n < a.per_writer:
            st = make(bars, ymids, R)
            if not ok(st): continue
            x0 = np.concatenate(st)[:, 0].max()
            made.append(dict(id=f'syntheq/{w}/{n}', label='=', writer=w, strokes=[resample(s - [x0, 0], SPACING) for s in st])); n += 1
    print(len(made), 'new =')
    if a.sheet: draw(a.sheet, bars, made, R)
    save_strokes(records + made, a.out, unit=2e-3)
    print('saved', a.out, len(records) + len(made), 'records')


def draw(path, bars, made, R):
    from PIL import Image, ImageDraw
    rows = [('real -', [b]) for b in bars[:10]] + [('made =', r['strokes']) for r in R.sample(made, 30)]
    im = Image.new('RGB', (1500, 130 * 4 + 20), 'white'); d = ImageDraw.Draw(im)
    for n, (kind, st) in enumerate(rows):
        ox, oy, k = (n % 10) * 150 + 110, (n // 10) * 130 + 50, 300
        d.line([(ox - 90, oy), (ox + 20, oy)], fill=(225, 225, 225))
        for j, s in enumerate(st):
            xy = [(ox + x * k, oy + y * k) for x, y in s[:, :2]]
            d.line(xy if len(xy) > 1 else xy * 2, fill=[(200, 0, 0), (0, 0, 200)][j % 2], width=2)
            d.ellipse([xy[0][0] - 3, xy[0][1] - 3, xy[0][0] + 3, xy[0][1] + 3], outline=(0, 0, 0))
        d.text((ox - 100, oy - 45), kind, fill=(0, 120, 0) if kind.startswith('real') else (0, 0, 0))
    im.save(path); print(path)


if __name__ == '__main__':
    main()
