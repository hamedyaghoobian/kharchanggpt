"""Every cut sum drawn as written, each word in its own colour with the label it was given."""
import glob, sys, numpy as np
sys.path.insert(0, '../pohdb')
import poh, build
from PIL import Image, ImageDraw, ImageFont
gt = poh.truths(); rows = []
for path in sorted(glob.glob(f'{poh.ROOT}/Writepads/*/*.inkml')):
    p = poh.pad(path)
    if p['type'] != 'NumberGroup' or p['input'] not in ('Pen', 'TouchPen', 'Touch') or p['truth'] not in gt: continue
    lines = gt[p['truth']]; st = [s[:, :2] for s in p['strokes'] if len(s)]
    g = poh.lines_by_time(st, len(lines))
    if g is None: continue
    for t, ix in zip(lines, g):
        if len(t.split()) == 3:
            out, why = build.split_sum(st, ix, t.split())
            if out: rows.append((t, why, [(w, [st[i] for i in j]) for w, j in out]))
font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf', 16)
rows.sort(key=lambda r: r[1]); rowh = 60
im = Image.new('RGB', (1400, rowh * len(rows) + 20), 'white'); d = ImageDraw.Draw(im)
pal = [(200, 30, 30), (30, 60, 200), (30, 130, 30)]
for n, (t, why, words) in enumerate(rows):
    allp = np.concatenate([s for _, ss in words for s in ss]); lo, hi = allp.min(0), allp.max(0)
    k = min(560 / max(hi[0] - lo[0], 1), 45 / max(hi[1] - lo[1], 1)); oy = 10 + n * rowh
    for c, (w, ss) in enumerate(words):
        for s in ss:
            pts = [(820 + (x - lo[0]) * k, oy + (y - lo[1]) * k) for x, y in s]
            d.line(pts, fill=pal[c], width=2) if len(pts) > 1 else d.ellipse([pts[0][0]-2, pts[0][1]-2, pts[0][0]+2, pts[0][1]+2], fill=pal[c])
    d.text((10, oy + 15), why, fill=(120, 120, 120), font=font)
    d.text((220, oy + 15), '   '.join(w for w, _ in words), fill=(0, 0, 0), font=font)
im.save('../ptrain/sums.png'); print(len(rows), 'rows')
