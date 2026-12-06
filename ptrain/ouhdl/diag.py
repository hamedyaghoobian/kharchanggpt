"""Draw whole OUHD-L lines as the model cut them: each token's ink in its own colour, its text, lead and rate above."""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import load, cut, page_model as M

ckpt, root, out, first, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
sc = M.Scorer(ckpt, 'mps')
f = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf', 15)
cols = [(200, 0, 0), (0, 0, 220), (0, 140, 0), (160, 0, 160)]
rows = []
for ln in list(load.pages(root))[first:first + n]:
    st = load.page_strokes(ln['lines']); ws = cut.tokens(ln['text'])
    shown = [w.translate(cut.STAND_IN) or w for w in ws]
    scale = M.page_scale(st, shown)
    got = M.cut_with_model(sc, st, shown, 'ouhdl-' + ln['writer'], scale, 6.0) if scale else []
    p = np.concatenate(st); lo = p.min(0); k = 1500 / max(np.ptp(p[:, 0]), 1)
    H = int(np.ptp(p[:, 1]) * k) + 110
    im = Image.new('RGB', (1540, H), 'white'); d = ImageDraw.Draw(im)
    owner = {i: t for t, ix, _, _ in got for i in ix}
    for i, s in enumerate(st):
        c = cols[owner[i] % 4] if i in owner else (150, 150, 150)
        d.line([tuple((q - lo) * k + [20, 100]) for q in s], fill=c, width=2)
    for t, ix, ld, rate in got:
        q = np.concatenate([st[i] for i in ix]); x = (q[:, 0].mean() - lo[0]) * k + 20
        lab = ws[t][::-1] if any(c.isalpha() for c in ws[t]) else ws[t]
        yy = (q[:, 1].min() - lo[1]) * k + 100 - 40 - 18 * (t % 2)
        d.text((x - 20, yy), f"{t}{lab}", font=f, fill=cols[t % 4])
        pass
    d.text((1300, H - 20), f"{ln['split']}{ln['key']} {len(ws)} tokens, {'cut' if got else 'NOT cut'}", font=f, fill='black')
    rows.append(im)
W = max(r.width for r in rows); sheet = Image.new('RGB', (W, sum(r.height for r in rows)), 'white'); y = 0
for r in rows: sheet.paste(r, (0, y)); y += r.height
sheet.save(out); print(out)
