"""Cut OUHD-L's Urdu lines into words with page_model's model-guided cutter, and keep the words a Persian model can
learn from: written only in letters Persian shares.

Every word of a line is placed (the cut covers all the ink), so Urdu-only letters are scored as their nearest Persian
shapes (ہ ھ -> ه, ے -> ی, ں -> ن, ٹ -> ت, ڈ -> د, ڑ -> ر, ...), but only words that need no such stand-in are saved.

  python -I cut.py CKPT ROOT OUT.hand.parquet [--lines N] [--lead 2] [--worse 1.135]"""
import argparse, os, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import load  # noqa: E402
import page_model as M  # noqa: E402

PERSIAN = set('آاأبپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیئءؤ')
STAND_IN = str.maketrans({'ہ': 'ه', 'ھ': 'ه', 'ۂ': 'ۀ', 'ۃ': 'ة', 'ے': 'ی', 'ۓ': 'ئ', 'ں': 'ن', 'ٹ': 'ت', 'ڈ': 'د',
                          'ڑ': 'ر', 'ي': 'ی', 'ك': 'ک', 'ٔ': None, 'ً': None, 'َ': None, 'ُ': None, 'ِ': None, 'ّ': None,
                          'ٰ': None})


def tokens(text):
    """Words as the ink has them: punctuation marks and runs of digits are pieces of their own, not part of a word."""
    return re.findall(r'[0-9۰-۹٠-٩]+|[^\s\wً-ٰٕ]|[\wً-ٰٕ]+', text.replace('‌', ''))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('root'); ap.add_argument('out')
    ap.add_argument('--lines', type=int, default=0, help='first N forms (pages) only')
    ap.add_argument('--beam', type=float, default=6.0)
    ap.add_argument('--lead', type=float, default=2.0)
    ap.add_argument('--worse', type=float, default=1.135)
    ap.add_argument('--device', default='mps')
    a = ap.parse_args()
    scorer = M.Scorer(a.ckpt, a.device)
    todo = list(load.pages(a.root))[:a.lines or None]
    out, why, rates = [], Counter(), []
    for k, ln in enumerate(todo):
        strokes = load.page_strokes(ln['lines'])
        ws = tokens(ln['text'])
        if not strokes or not ws: why['empty'] += 1; continue
        shown = [w.translate(STAND_IN) or w for w in ws]
        scale = M.page_scale(strokes, shown)
        if not scale: why['no scale'] += len(ws); continue
        writer = f"ouhdl-{ln['writer']}"
        for t, ix, ld, rate in M.cut_with_model(scorer, strokes, shown, writer, scale, a.beam):
            if not set(ws[t]) <= PERSIAN: why['not Persian letters'] += 1; continue
            rates.append(rate)
            if ld < a.lead: why["unsure"] += 1; continue
            if rate > a.worse: why['fits badly'] += 1; continue
            why['kept'] += 1
            out.append(dict(id=f"ouhdl{ln['split']}{ln['key']}/0/{t}", label=ws[t], writer=writer, split=ln["split"], lead=round(ld, 2), near=int(all(set(ws[u]) <= PERSIAN or not any(c.isalpha() for c in ws[u]) for u in (t - 1, t + 1) if 0 <= u < len(ws))), rate=round(rate, 3),
                            strokes=M.frame([strokes[i] for i in ix], scale)))
        if k % 100 == 0: print(k, len(todo), dict(why), dict(M.WHY), flush=True)
    print(dict(why), dict(M.WHY))
    if rates:
        import numpy as np
        print('nats per move of Persian-letter words, quartiles:', np.quantile(rates, [.25, .5, .75]).round(3))
    sys.path.insert(0, os.path.join(HERE, '..', '..', 'pengpt'))
    from strokes import save_strokes
    save_strokes(out, a.out, unit=2e-3)
    print('saved', a.out, len(out), 'words from', len({r['writer'] for r in out}), 'writers')


if __name__ == '__main__':
    main()
