"""Before and after preference training: the same benchmark held-out words by the same writers, written as the web demo
writes them (most likely, after the hand's three hidden words), with what the frozen reader reads under each.
Generated ink only.

  python before_after.py out/p8/best.pt out/p8pref/round3.pt --out before_after.png"""
import argparse, json, sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, '../pengpt'); sys.path.insert(0, '.')
import pengpt as P  # noqa: E402
import reader as R  # noqa: E402
from legible_fa import pairs  # noqa: E402
from prefs import HAND, hands_from, write  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('before'); ap.add_argument('after')
    ap.add_argument('--data', default='poh12.hand.parquet'); ap.add_argument('--hands', default='demo_hands.json')
    ap.add_argument('--n', type=int, default=24); ap.add_argument('--skip', type=int, default=0)
    ap.add_argument('--out', default='before_after.png')
    a = ap.parse_args()
    dev = P.resolve_device('auto')
    rd = R.Loaded('reader/reader.pt', dev)
    held = set(json.load(open('reader/heldout_words.json')))
    _, _, texts, writers = pairs(a.data, held, 600, 0)
    texts, writers = texts[a.skip:a.skip + a.n], writers[a.skip:a.skip + a.n]
    cols = {}
    for name, path in (('before', a.before), ('after', a.after)):
        model, ds, _, ck = P.load_for_sampling(path, dev); model.eval()
        ix = {w: j for j, w in enumerate(ck['sources'])}
        hands = hands_from(a.hands, ck['sources'])
        ink = []
        for t, w in zip(texts, writers):
            got = write(model, ds, [HAND + ' ' + t], ix[w], hands[w], True, 1, 1.0, 0, dev)[0][0]
            ink.append(ds.stroke_tok.decode_word(got) if got is not None else np.zeros((0, 3)))
        cols[name] = (ink, rd.read(ink))
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf', 22)
    small = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf', 15)
    CW, CH, per_row = 300, 2 * R.HEIGHT + 110, 4
    rows = (len(texts) + per_row - 1) // per_row
    sheet = Image.new('RGB', (CW * per_row * 1, CH * rows + 40), 'white'); d = ImageDraw.Draw(sheet)
    d.text((10, 10), 'top: run 8 (before)    bottom: after preference training    under each: what the frozen reader reads',
           fill=(90, 90, 90), font=small)
    for n, t in enumerate(texts):
        x0, y0 = CW * (per_row - 1 - n % per_row), 40 + CH * (n // per_row)
        d.rectangle([x0 + 4, y0 + 4, x0 + CW - 4, y0 + CH - 4], outline=(225, 225, 225))
        d.text((x0 + CW - 12, y0 + 8), t, fill=(0, 0, 0), font=font, anchor='ra', direction='rtl', language='fa')
        for k, name in enumerate(('before', 'after')):
            ink, read = cols[name]
            pic = R.picture(ink[n])[:, ::-1]
            pic = pic[:, :CW - 20]
            im = Image.fromarray((255 - pic * 255).astype('uint8')).convert('RGB')
            y = y0 + 42 + k * (R.HEIGHT + 34)
            sheet.paste(im, (x0 + CW - 10 - im.width, y))
            ok = R.plain(read[n]) == R.plain(t)
            d.text((x0 + CW - 12, y + R.HEIGHT + 2), read[n] or '—', fill=(0, 130, 60) if ok else (190, 40, 40),
                   font=small, anchor='ra', direction='rtl', language='fa')
            d.text((x0 + 12, y + R.HEIGHT + 2), name, fill=(150, 150, 150), font=small)
    sheet.save(a.out)
    for name in cols:
        print(name, sum(R.plain(r) == R.plain(t) for r, t in zip(cols[name][1], texts)), '/', len(texts))
    print(a.out)


if __name__ == '__main__':
    main()
