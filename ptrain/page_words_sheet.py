"""Random page words kept (left half) and rejected (right half) by verify_pages, each with its label."""
import sys, random, numpy as np
sys.path.insert(0, '../pengpt')
from strokes import Strokes
from PIL import Image, ImageDraw, ImageFont
raw, ver, out = sys.argv[1:4]
def load(p):
    S = Strokes(p); f = S.files[0]; col = lambda k: [f.tables[k][j] for j in f.cols[k]]
    return S, col('id'), col('label')
S, ids, labs = load(raw); kept = set(load(ver)[1])
page = [i for i, x in enumerate(ids) if x.rsplit('/', 2)[1] == 't']
R = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 0)
K = R.sample([i for i in page if ids[i] in kept], 36); X = R.sample([i for i in page if ids[i] not in kept], 36)
font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf', 16)
cw, ch, k = 260, 110, 110
im = Image.new('RGB', (cw * 6, ch * 12 + 30), 'white'); d = ImageDraw.Draw(im)
d.text((10, 5), 'kept', fill=(0, 120, 0), font=font); d.text((cw * 3 + 10, 5), 'rejected', fill=(200, 0, 0), font=font)
for half, sel in enumerate([K, X]):
    for n, i in enumerate(sel):
        ox = half * cw * 3 + (n % 3) * cw + cw - 20; oy = 30 + (n // 3) * ch + 60
        for s in S.strokes(i):
            s = np.asarray(s, float); xy = [(ox + x * k, oy + y * k) for x, y in s[:, :2]]
            d.line(xy if len(xy) > 1 else xy * 2, fill=(20, 20, 60), width=2)
        d.text((ox - cw + 40, oy - 55), labs[i], fill=(0, 120, 0) if half == 0 else (200, 0, 0), font=font)
im.save(out); print(out)
