"""More × for the sums: POH-Db's writers drew only 16 of them. Each writer gets a few new ones, made from the real
ones (turned, stretched, slanted, a little wobbly; stroke order and direction sometimes swapped) or drawn from scratch
(two slightly bent strokes crossing), at the real ones' sizes and heights against the sum's baseline.

  python times.py poh9.hand.parquet poh10.hand.parquet [--per-writer 3] [--sheet times.png]"""
import argparse, sys, random
sys.path.insert(0, '../pengpt'); sys.path.insert(0, '../pohdb')
import numpy as np
from strokes import Strokes, save_strokes
from build import resample, SPACING


def affine(st, R):
    a, sc, asp, sh = np.radians(R.uniform(-10, 10)), R.uniform(0.85, 1.15), R.uniform(0.85, 1.18), R.uniform(-0.12, 0.12)
    M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.array([[1, sh], [0, 1]]) @ np.diag([sc * asp, sc / asp])
    c = np.concatenate(st).mean(0)
    return [(s - c) @ M.T + c for s in st]


def wobble(s, R, amp=0.004):
    n = len(s)
    if n < 4: return s
    t = np.linspace(0, 1, n)[:, None]
    k = R.uniform(0.5, 2.0)
    return s + amp * np.c_[np.sin(2 * np.pi * k * t + R.uniform(0, 6)), np.sin(2 * np.pi * k * t + R.uniform(0, 6))] * [R.uniform(-1, 1), R.uniform(-1, 1)]


def from_scratch(R, size, ymid):
    out = []
    for slope in R.sample([1, -1], 2):
        a = np.radians(45 * slope + R.uniform(-12, 12)); L = size * R.uniform(0.85, 1.25)
        d = np.array([np.cos(a), np.sin(a)]) * L / 2
        t = np.linspace(-1, 1, 15)[:, None]
        bend = np.array([-d[1], d[0]]) / np.linalg.norm(d) * R.uniform(-0.08, 0.08) * L * (1 - t ** 2)
        s = t * d + bend
        out.append(s[::-1] if R.random() < 0.5 else s)
    return [s + [0, ymid] for s in out]


def looks_like_x(st):
    """Two strokes that cross near both their middles, at between 55 and 125 degrees, and not too big."""
    if len(st) != 2: return False
    (p, q) = st
    d1, d2 = p[-1] - p[0], q[-1] - q[0]
    ang = np.degrees(np.arccos(abs(d1 @ d2) / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-9)))
    if ang < 55: return False
    A = np.c_[d1, -d2]
    if abs(np.linalg.det(A)) < 1e-9: return False
    t, u = np.linalg.solve(A, q[0] - p[0])
    return 0.2 < t < 0.8 and 0.2 < u < 0.8 and np.ptp(np.concatenate(st), 0).max() < 0.17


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
    real = [r['strokes'] for r in records if r['label'] == '×' and len(r['strokes']) == 2]
    sizes = [min(0.15, np.ptp(np.concatenate(st), 0).max()) for st in real]; ymids = [np.concatenate(st)[:, 1].mean() for st in real]
    print(len(real), 'real two-stroke ×; size', np.round(np.quantile(sizes, [0.1, 0.5, 0.9]), 3), 'height', np.round(np.quantile(ymids, [0.1, 0.5, 0.9]), 3))
    R, made = random.Random(0), []
    for w in sorted({r['writer'] for r in records}):
        n = 0
        while n < a.per_writer:
            if R.random() < 0.6:
                st = [s.copy() for s in R.choice(real)]
                if R.random() < 0.5: st = st[::-1]
                st = [s[::-1] if R.random() < 0.25 else s for s in st]
                st = [wobble(s, R) for s in affine(st, R)]
            else:
                st = from_scratch(R, R.choice(sizes), R.choice(ymids))
            if not looks_like_x(st): continue
            x0 = np.concatenate(st)[:, 0].max()
            st = [resample(s - [x0, 0], SPACING) for s in st]
            made.append(dict(id=f'synthx/{w}/{n}', label='×', writer=w, strokes=st)); n += 1
    print(len(made), 'new ×')
    if a.sheet: draw(a.sheet, real, made, R)
    save_strokes(records + made, a.out, unit=2e-3)
    print('saved', a.out, len(records) + len(made), 'records')


def draw(path, real, made, R):
    from PIL import Image, ImageDraw
    rows = [('real', st) for st in real[:10]] + [('made', r['strokes']) for r in R.sample(made, 30)]
    im = Image.new('RGB', (1500, 130 * 4 + 20), 'white'); d = ImageDraw.Draw(im)
    for n, (kind, st) in enumerate(rows):
        ox, oy, k = (n % 10) * 150 + 110, (n // 10) * 130 + 50, 300
        d.line([(ox - 90, oy), (ox + 20, oy)], fill=(225, 225, 225))
        for j, s in enumerate(st):
            xy = [(ox + x * k, oy + y * k) for x, y in s[:, :2]]
            d.line(xy if len(xy) > 1 else xy * 2, fill=[(200, 0, 0), (0, 0, 200)][j % 2], width=2)
            d.ellipse([xy[0][0] - 3, xy[0][1] - 3, xy[0][0] + 3, xy[0][1] + 3], outline=(0, 0, 0))
        d.text((ox - 100, oy - 45), kind, fill=(0, 120, 0) if kind == 'real' else (0, 0, 0))
    im.save(path); print(path)


if __name__ == '__main__':
    main()
