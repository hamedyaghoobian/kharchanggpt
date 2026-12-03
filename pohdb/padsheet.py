import sys, glob, random
sys.path.insert(0, '.')
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import poh, build
gt = poh.truths()
font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf', 18)
R = random.Random(int(sys.argv[2]))
paths = sorted(glob.glob(f'{poh.ROOT}/Writepads/*/*.inkml'))
cells = []
while len(cells) < 4:
    p = poh.pad(R.choice(paths))
    if p['type'] != sys.argv[1] or p['input'] == 'Mouse' or p['truth'] not in gt: continue
    lines = gt[p['truth']]; strokes = [s[:, :2] for s in p['strokes'] if len(s)]
    allp = np.concatenate(strokes); lo, hi = allp.min(0), allp.max(0)
    W, H = 760, 760; s = min((W - 260) / max(1, hi[0] - lo[0]), (H - 20) / max(1, hi[1] - lo[1]))
    im = Image.new('RGB', (W, H), 'white'); d = ImageDraw.Draw(im)
    groups = poh.lines_by_time(strokes, len(lines))
    d.text((4, 4), f"{p['input']} {len(lines)} lines {'SPLIT FAIL' if groups is None else ''}", fill=(200, 0, 0))
    for li, g in enumerate(groups or []):
        ws = lines[li].split(); parts = build.split_words(strokes, g, len(ws)) or [g]
        for wi, ix in enumerate(parts):
            col = [(200, 0, 0), (0, 120, 0), (0, 0, 200)][wi % 3]
            for i in ix:
                pts = [tuple((q - lo) * s + [250, 10]) for q in strokes[i]]
                d.line(pts * (2 if len(pts) == 1 else 1), fill=col, width=2)
        cy = (np.median(np.concatenate([strokes[i] for i in g])[:, 1]) - lo[1]) * s + 10
        d.text((4, cy), ' | '.join(ws) + ('' if build.split_words(strokes, g, len(ws)) else ' X'), fill=(0, 0, 0), font=font)
    cells.append(im)
sh = Image.new('RGB', (1520, 1520), 'white')
for k, c in enumerate(cells): sh.paste(c, (760 * (k % 2), 760 * (k // 2)))
sh.save(f'pads_{sys.argv[1]}.png')
