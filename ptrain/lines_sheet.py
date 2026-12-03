"""Random multi-word lines as written, each word in its own colour, with the label each was given (right to left)."""
import glob, sys, random, numpy as np
sys.path.insert(0, '../pohdb')
import poh, build
from PIL import Image, ImageDraw, ImageFont
R = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
gt = poh.truths(); paths = [p for p in sorted(glob.glob(f'{poh.ROOT}/Writepads/*/*.inkml'))]
R.shuffle(paths); rows = []
for path in paths:
    p = poh.pad(path)
    if p['type'] not in ('WordGroup2', 'WordGroup3') or p['input'] not in ('Pen', 'TouchPen', 'Touch') or p['truth'] not in gt: continue
    lines = gt[p['truth']]; st = [s[:, :2] for s in p['strokes'] if len(s)]
    g = poh.lines_by_time(st, len(lines))
    if g is None: continue
    t, ix = R.choice([(t, ix) for t, ix in zip(lines, g) if len(t.split()) > 1] or [(None, None)])
    if t is None: continue
    parts = build.split_fit(st, ix, t.split())
    if parts: rows.append((t, list(zip(t.split(), parts)), st))
    if len(rows) >= 40: break
font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf', 18)
pal = [(200, 30, 30), (30, 60, 200), (30, 130, 30)]; rowh = 64
im = Image.new('RGB', (1400, rowh * len(rows) + 10), 'white'); d = ImageDraw.Draw(im)
for n, (t, words, st) in enumerate(rows):
    allp = np.concatenate([st[i] for _, ix in words for i in ix]); lo, hi = allp.min(0), allp.max(0)
    k = min(700 / max(hi[0] - lo[0], 1), 50 / max(hi[1] - lo[1], 1)); oy = 8 + n * rowh
    for c, (w, ix) in enumerate(words):
        for i in ix:
            pts = [(1380 - (hi[0] - x) * k, oy + (y - lo[1]) * k) for x, y in st[i]]
            d.line(pts, fill=pal[c], width=2) if len(pts) > 1 else d.ellipse([pts[0][0]-2, pts[0][1]-2, pts[0][0]+2, pts[0][1]+2], fill=pal[c])
    x = 600
    for c, (w, _) in enumerate(words):
        tw = d.textlength(w, font=font); x -= tw; d.text((x, oy + 15), w, fill=pal[c], font=font); x -= 20
im.save(sys.argv[1]); print(len(rows))
