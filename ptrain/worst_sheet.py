"""The words a checkpoint finds hardest (word_loss.parquet), drawn with their labels, 4 to a row."""
import sys
sys.path.insert(0, '../pengpt')
import numpy as np, pandas as pd
from strokes import Strokes
from PIL import Image, ImageDraw, ImageFont
df = pd.read_parquet(sys.argv[2]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 64
sel = df.sort_values('score', ascending=False).head(n) if sys.argv[3] == 'worst' else df.sample(n, random_state=0)
S = Strokes(sys.argv[1]); f = S.files[0]; ids = [f.tables['id'][j] for j in f.cols['id']]; where = {v: i for i, v in enumerate(ids)}
font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf', 16)
cols, cw, rh, k = 4, 400, 110, 110
im = Image.new('RGB', (cols * cw, rh * ((len(sel) + cols - 1) // cols) + 10), 'white'); d = ImageDraw.Draw(im)
for j, r in enumerate(sel.itertuples()):
    x0, y0 = (cols - 1 - j % cols) * cw, (j // cols) * rh
    for s in S.strokes(where[r.id]):
        s = np.asarray(s, float); pts = [(x0 + cw - 20 + x * k, y0 + 70 + y * k) for x, y in s]
        d.line(pts, fill=(0, 0, 0), width=2) if len(pts) > 1 else d.ellipse([pts[0][0]-2, pts[0][1]-2, pts[0][0]+2, pts[0][1]+2], fill=(0, 0, 0))
    d.text((x0 + 8, y0 + 4), f'{r.label}   {r.score:.2f}  {r.writer.split("-")[0]}', fill=(200, 0, 0), font=font)
im.save(sys.argv[5] if len(sys.argv) > 5 else 'worst.png')
