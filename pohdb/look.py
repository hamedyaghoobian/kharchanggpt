import glob, random
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw
import poh
gt = poh.truths()
pads = [poh.pad(p) for p in sorted(glob.glob(f'{poh.ROOT}/Writepads/*/*.inkml'))]
words = defaultdict(int)
for p in pads:
    if p['input'] in ('Pen', 'TouchPen') and p['truth'] in gt: words[p['writer']] += sum(len(l.split()) for l in gt[p['truth']])
n = np.array(list(words.values()))
print('stylus (Pen+TouchPen): writers', len(n), 'words', n.sum(), '>=150', (n >= 150).sum(), '>=300', (n >= 300).sum(), '>=600', (n >= 600).sum())
def draw(p, W=520, H=300):
    allp = np.concatenate([s[:, :2] for s in p['strokes']]); lo, hi = allp.min(0), allp.max(0)
    s = min((W - 20) / max(1, hi[0] - lo[0]), (H - 20) / max(1, hi[1] - lo[1]))
    im = Image.new('RGB', (W, H), 'white'); d = ImageDraw.Draw(im)
    k = len(gt.get(p['truth'], [])) if p['type'] == 'WordGroup' else 1
    groups = poh.lines_of(p['strokes'], k) if p['type'] == 'WordGroup' else None
    col = {}
    for gi, g in enumerate(groups or [list(range(len(p['strokes'])))]):
        for j in g: col[j] = Image.new('HSV', (1, 1), (int(255 * gi / max(1, len(groups or [1]))), 200, 170)).convert('RGB').getpixel((0, 0))
    for j, st in enumerate(p['strokes']):
        pts = [tuple((q[:2] - lo) * s + 10) for q in st]
        d.line(pts * (2 if len(pts) == 1 else 1), fill=col.get(j, (0, 0, 0)), width=2)
    d.text((4, 4), f"{p['input']} {p['type']}", fill=(200, 0, 0))
    return im
R = random.Random(3); cells = []
for inp in ('Pen', 'TouchPen', 'Touch', 'Mouse'):
    for t in ('WordGroup', 'Text'):
        c = [p for p in pads if p['input'] == inp and p['type'] == t]
        cells += [draw(R.choice(c))]
sh = Image.new('RGB', (1040, 300 * 4), 'white')
for k, c in enumerate(cells): sh.paste(c, (520 * (k % 2), 300 * (k // 2)))
sh.save('inputs.png')
