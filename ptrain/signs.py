"""More ÷ and + for the sums (times.py does ×): POH-Db's writers drew 19 ÷ and 14 +. Each writer gets a few new ones,
reshaped from the real ones or drawn from scratch the way the real ones were drawn:
  ÷  the bar first (left to right or right to left), then a dot above and a dot below it, either first;
  +  the across stroke first, either way, then the down stroke, top to bottom.
Turned only a little (a + turned 45 degrees is a ×), at the real ones' sizes and heights.

  python signs.py poh10.hand.parquet poh11.hand.parquet [--per-writer 3] [--sheet signs_made.png]"""
import argparse, sys, random
sys.path.insert(0, '../pengpt'); sys.path.insert(0, '../pohdb')
import numpy as np
from strokes import Strokes, save_strokes
from build import resample, SPACING
from times import wobble


def affine(st, R):
    a, sc, asp, sh = np.radians(R.uniform(-6, 6)), R.uniform(0.85, 1.15), R.uniform(0.88, 1.14), R.uniform(-0.08, 0.08)
    M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.array([[1, sh], [0, 1]]) @ np.diag([sc * asp, sc / asp])
    c = np.concatenate(st).mean(0)
    return [(s - c) @ M.T + c for s in st]


def line(p, q, n, R, bend=0.05):
    t = np.linspace(0, 1, n)[:, None]
    d = q - p; nrm = np.array([-d[1], d[0]])
    return p + t * d + nrm * R.uniform(-bend, bend) * 4 * t * (1 - t)


def dot(c, R):
    k = R.choice([1, 1, 2, 3])
    steps = np.array([[0.0, 0.0]] + [[R.uniform(-0.004, 0.004), R.uniform(0, 0.006)] for _ in range(k - 1)])
    return c + np.cumsum(steps, 0)


def scratch_div(R, L, ymid):
    bar = line(np.array([-L / 2, 0]), np.array([L / 2, 0]), 12, R, 0.03)
    if R.random() < 0.5: bar = bar[::-1]
    g = L * R.uniform(0.45, 0.75)
    dots = [dot(np.array([R.uniform(-0.15, 0.15) * L, -g]), R), dot(np.array([R.uniform(-0.15, 0.15) * L, g]), R)]
    if R.random() < 0.5: dots = dots[::-1]
    st = [bar] + dots if R.random() < 0.93 else dots[:1] + [bar] + dots[1:]
    return [s + [0, ymid] for s in st]


def scratch_plus(R, L, ymid):
    a = np.array([-L / 2, R.uniform(-0.03, 0.03) * L]); b = np.array([L / 2, R.uniform(-0.03, 0.03) * L])
    across = line(a, b, 14, R)
    if R.random() < 0.6: across = across[::-1]
    h = L * R.uniform(0.75, 1.0); x = R.uniform(-0.12, 0.12) * L; lean = R.uniform(-0.12, 0.12) * h
    down = line(np.array([x - lean, -h / 2 + R.uniform(-0.1, 0.1) * h]), np.array([x + lean, h / 2]), 13, R)
    return [across + [0, ymid], down + [0, ymid]]


def ok_div(st):
    if len(st) != 3: return False
    w = [np.ptp(s, 0).max() for s in st]; b = int(np.argmax(w)); bar = st[b]
    if np.ptp(bar[:, 1]) > 0.3 * np.ptp(bar[:, 0]): return False
    others = [s for j, s in enumerate(st) if j != b]
    if max(np.ptp(s, 0).max() for s in others) > 0.35 * w[b]: return False
    y = bar[:, 1].mean(); ys = sorted(s[:, 1].mean() - y for s in others)
    x0, x1 = bar[:, 0].min(), bar[:, 0].max()
    return ys[0] < -0.02 and ys[1] > 0.02 and all(x0 - 0.1 * (x1 - x0) < s[:, 0].mean() < x1 + 0.1 * (x1 - x0) for s in others)


def ok_plus(st):
    if len(st) != 2: return False
    p, q = st
    d1, d2 = p[-1] - p[0], q[-1] - q[0]
    if abs(d1[1]) > 0.3 * abs(d1[0]) or abs(d2[0]) > 0.4 * abs(d2[1]): return False
    A = np.c_[d1, -d2]
    if abs(np.linalg.det(A)) < 1e-9: return False
    t, u = np.linalg.solve(A, q[0] - p[0])
    return 0.15 < t < 0.85 and 0.15 < u < 0.85


KIND = {'÷': (3, scratch_div, ok_div, lambda st: np.ptp(max(st, key=lambda s: np.ptp(s[:, 0]))[:, 0])),
        '+': (2, scratch_plus, ok_plus, lambda st: np.ptp(st[0][:, 0]))}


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
    R, made, shown = random.Random(1), [], {}
    for sign, (nst, scratch, ok, size) in KIND.items():
        real = [r['strokes'] for r in records if r['label'] == sign and len(r['strokes']) == nst]
        real = [st for st in real if ok(st)]
        sizes = [min(0.15, size(st)) for st in real]; ymids = [np.concatenate(st)[:, 1].mean() for st in real]
        print(sign, len(real), 'real ones kept as models; width', np.round(np.quantile(sizes, [0.1, 0.5, 0.9]), 3),
              'height', np.round(np.quantile(ymids, [0.1, 0.5, 0.9]), 3))
        mine = []
        for w in sorted({r['writer'] for r in records}):
            n = 0
            while n < a.per_writer:
                if R.random() < 0.6:
                    st = [wobble(s, R, 0.003) if len(s) > 6 else s for s in affine([s.copy() for s in R.choice(real)], R)]
                    if sign == '÷' and R.random() < 0.5: st = [st[0], st[2], st[1]]
                else:
                    st = scratch(R, R.choice(sizes), R.choice(ymids))
                if not ok(st): continue
                x0 = np.concatenate(st)[:, 0].max()
                st = [resample(s - [x0, 0], SPACING) if len(s) > 6 else s - [x0, 0] for s in st]
                mine.append(dict(id=f'synth{"div" if sign == "÷" else "plus"}/{w}/{n}', label=sign, writer=w, strokes=st)); n += 1
        print(len(mine), 'new', sign); made += mine; shown[sign] = (real, mine)
    if a.sheet: draw(a.sheet, shown, R)
    save_strokes(records + made, a.out, unit=2e-3)
    print('saved', a.out, len(records) + len(made), 'records')


def draw(path, shown, R):
    from PIL import Image, ImageDraw
    rows = []
    for sign, (real, mine) in shown.items():
        rows += [('real ' + sign, st) for st in real[:10]] + [('made ' + sign, r['strokes']) for r in R.sample(mine, 20)]
    im = Image.new('RGB', (1500, 130 * ((len(rows) + 9) // 10) + 20), 'white'); d = ImageDraw.Draw(im)
    pal = [(200, 0, 0), (0, 0, 200), (0, 140, 0)]
    for n, (kind, st) in enumerate(rows):
        ox, oy, k = (n % 10) * 150 + 110, (n // 10) * 130 + 50, 300
        d.line([(ox - 90, oy), (ox + 20, oy)], fill=(225, 225, 225))
        for j, s in enumerate(st):
            xy = [(ox + x * k, oy + y * k) for x, y in s[:, :2]]
            if len(xy) == 1 or np.ptp(s, 0).max() < 0.008:
                x, y = xy[0]; d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=pal[j % 3])
            else:
                d.line(xy, fill=pal[j % 3], width=2)
                d.ellipse([xy[0][0] - 3, xy[0][1] - 3, xy[0][0] + 3, xy[0][1] + 3], outline=(0, 0, 0))
        d.text((ox - 100, oy - 45), kind, fill=(0, 120, 0) if kind.startswith('real') else (0, 0, 0))
    im.save(path); print(path)


if __name__ == '__main__':
    main()
