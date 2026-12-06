"""Persian lines from a PenGPT checkpoint, laid out right to left, one row per writer (held-in and held-out).
A line may ask for a drawing beside it: 'گربه روی دیوار نشست :: a cat on a wall'. The drawing model only understands
English, so the prompt after '::' is English; it is drawn once per line (the same for every writer), left of the text.

  python write_fa.py out/p1/best.pt sheet.png [--temp 0.8] [--n 6] [--sketch ../sketchmodel/sketch.npz]"""
import argparse, sys, zlib
sys.path.insert(0, '../pengpt')
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
import pengpt as P
sys.path.insert(0, '../pengpt/inference')

SIGNS, DIGITS = set('×÷+-='), set('۰۱۲۳۴۵۶۷۸۹٫-')


def is_sum(line):
    """Numbers joined by signs ('۳۴۷۹ × ۷۸۹۵'): written as maths, first number on the left (as POH-Db's writers did)."""
    ws = line.split()
    return len(ws) > 1 and any(w in SIGNS for w in ws) and all(w in SIGNS or set(w) <= DIGITS for w in ws)


LINES = ['سلام دوست من', 'امروز هوا خیلی خوب است', 'کتاب را روی میز گذاشتم', 'فردا به خانه برمی‌گردم']


def layout_rtl(words, space=0.12):
    placed, x = [], 0.0
    for w in words:
        w = np.asarray(w, float).copy()
        if not len(w): continue
        w[:, 0] += x - w[:, 0].max()
        placed.append(w); x = w[:, 0].min() - space
    return placed


def draw(d, words, ox, oy, k, col=(20, 20, 30)):
    for w in words:
        for a, b in P._stroke_spans(w[:, 2]):
            pts = [(ox + x * k, oy + y * k) for x, y in w[a:b, :2]]
            if len(pts) <= 2 and abs(pts[0][0] - pts[-1][0]) + abs(pts[0][1] - pts[-1][1]) < 3:   # a dot: one point
                x, y = pts[0]; d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=col)
            else:
                d.line(pts, fill=col, width=2)


def sketches(lines, path, seed=0):
    """One drawing per line that asks for one ('text :: english prompt'), scaled to a unit-high box."""
    prompts = {l.split('::')[1].strip() for l in lines if '::' in l}
    if not prompts: return {}
    import pen as S
    m, out = S.Pen(path), {}
    for q in sorted(prompts):
        d = np.asarray(m.draw(q, temperature=0.5, rng=np.random.default_rng(zlib.crc32(q.encode()) + seed)), float)
        if not len(d): continue
        lo, hi = d[:, :2].min(0), d[:, :2].max(0)
        d[:, :2] = (d[:, :2] - lo) / max(hi - lo)
        out[q] = d; print('drew', q)
    return out


def draw_sketch(d, pts, ox, oy, k, col=(40, 40, 120)):
    import pen as S
    for a, b in S.strokes(pts):
        xy = [(ox + x * k, oy + y * k) for x, y in pts[a:b, :2]]
        if len(xy) == 1: xy = xy * 2
        d.line(xy, fill=col, width=2, joint='curve')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('out')
    ap.add_argument('--temp', type=float, default=0.8)
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--lines', default='|'.join(LINES))
    ap.add_argument('--sketch', default='../sketchmodel/sketch.npz')
    ap.add_argument('--sketch-size', type=float, default=1.1, help='drawing height, in the units the words are written in')
    a = ap.parse_args()
    model, ds, cfg, ck = P.load_for_sampling(a.ckpt, 'mps')
    model.eval()
    writers = [w for w in ds.sources if w]
    R = np.random.default_rng(0)
    picks = list(R.choice(writers, a.n, replace=False))
    lines = a.lines.split('|')
    pics = sketches(lines, a.sketch)
    tall = lambda l: '::' in l and l.split('::')[1].strip() in pics
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf', 18)
    k, W, rowh = 110, 1700, 70
    hpic = int(a.sketch_size * k) + 20
    rows = sum(max(rowh, hpic) if tall(l) else rowh for l in lines)
    sheet = Image.new('RGB', (W, 40 + rows * (len(picks) + 1)), 'white'); d = ImageDraw.Draw(sheet)
    y = 30
    for wi, writer in enumerate([''] + picks):
        d.text((10, y - 25), writer or '(no writer)', fill=(150, 150, 150))
        for full in lines:
            line = full.split('::')[0].strip()
            pic = pics.get(full.split('::')[1].strip()) if '::' in full else None
            h = max(rowh, hpic) if pic is not None else rowh
            params = P.SampleParams(temperature=a.temp, source=writer, seed=int(zlib.crc32((writer + line).encode())))
            with torch.no_grad():
                words = P.write_paragraph(model, ds, line, params)
            placed = layout_rtl(words[::-1] if is_sum(line) else words)
            base = y + (h - rowh) // 2 + 20               # the text sits mid-row, beside the drawing
            draw(d, placed, W - 30, base, k)
            if pic is not None:
                left = min(w[:, 0].min() for w in placed) if placed else 0.0
                s = a.sketch_size; wpic = s * np.ptp(pic[:, 0])
                draw_sketch(d, pic, W - 30 + (left - 0.35 - wpic) * k, y + 10, s * k)
            d.text((10, y + 5), full, fill=(200, 0, 0), font=font)
            y += h
        y += 0
    sheet.save(a.out); print(a.out)


if __name__ == '__main__':
    main()
