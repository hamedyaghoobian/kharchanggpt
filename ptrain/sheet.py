"""Draw words from a .hand.parquet with their labels: a check that the cutting and the frame are right."""
import sys, random
sys.path.insert(0, '../pengpt')
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from strokes import Strokes
path, out = sys.argv[1], sys.argv[2]
S = Strokes(path); f = S.files[0]
labels = [f.tables['label'][j] for j in f.cols['label']]; writers = [f.tables['writer'][j] for j in f.cols['writer']]
R = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf', 20)
W, H, cols, rows, k = 260, 150, 6, 8, 400
sheet = Image.new('RGB', (W * cols, H * rows), 'white'); d = ImageDraw.Draw(sheet)
ids = [f.tables['id'][j] for j in f.cols['id']] if 'id' in f.cols else None
pool = range(len(S))
if len(sys.argv) > 4:   # only the words whose ids are not in this other file (what a change added)
    T = Strokes(sys.argv[4]); g = T.files[0]; old = {g.tables['id'][j] for j in g.cols['id']}
    pool = [i for i in pool if ids[i] not in old]
    print(len(pool), 'new words')
for n, i in enumerate(R.sample(list(pool), cols * rows)):
    ox, oy = W * (n % cols) + W - 15, H * (n // cols) + 95
    d.line([(ox - W + 25, oy), (ox, oy)], fill=(230, 200, 200))
    for st in S.strokes(i):
        pts = [(ox + x * k, oy + y * k) for x, y in np.asarray(st)]
        if len(pts) <= 2 and abs(pts[0][0] - pts[-1][0]) + abs(pts[0][1] - pts[-1][1]) < 3:
            d.ellipse([pts[0][0] - 2, pts[0][1] - 2, pts[0][0] + 2, pts[0][1] + 2], fill=(0, 0, 0))
        else:
            d.line(pts, fill=(0, 0, 0), width=2)
    d.text((W * (n % cols) + 6, H * (n // cols) + 4), writers[i], fill=(150, 150, 150))
    d.text((W * (n % cols) + 6, H * (n // cols) + 118), labels[i], fill=(200, 0, 0), font=font, direction='rtl', language='fa') if False else d.text((W * (n % cols) + 6, H * (n // cols) + 118), labels[i], fill=(200, 0, 0), font=font)
sheet.save(out); print(out)
