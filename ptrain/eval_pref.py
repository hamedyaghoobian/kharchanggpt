"""Judge preference-trained checkpoints against the one they started from, with the frozen reader only.

For each checkpoint: legibility on the benchmark's 600 held-out words by known writers (reader/reader.pt), as
legible_fa.py measures it (most likely and sampled at T=1) and as the web demo writes (most likely, after the hand's
three hidden words); the word score on writers it never saw (pengpt.py unseen, on bench.hand.parquet); and how distinct
the hands are (distinct greedy writings of six words across twenty writers, by id alone and after each hand's words).

  python eval_pref.py out/p8/best.pt out/p8pref/round*.pt"""
import argparse, glob, json, os, subprocess, sys

import numpy as np
import torch

sys.path.insert(0, '../pengpt'); sys.path.insert(0, '.')
import pengpt as P  # noqa: E402
import reader as R  # noqa: E402
from legible_fa import pairs, written  # noqa: E402
from prefs import HAND, hands_from, write  # noqa: E402

WORDS = ['کتاب', 'امروز', 'خانه', 'قورباغه', 'میز', 'دریا']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoints', nargs='+'); ap.add_argument('--data', default='poh12.hand.parquet')
    ap.add_argument('--hands', default='demo_hands.json'); ap.add_argument('--out', default='eval_pref.md')
    a = ap.parse_args()
    dev = P.resolve_device('auto')
    rd = R.Loaded('reader/reader.pt', dev)
    held = set(json.load(open('reader/heldout_words.json')))
    bank, rows, texts, writers = pairs(a.data, held, 600, 0)
    lines = ['| Checkpoint | Read exactly, most likely | sampled T=1 | after the demo hand | CER most likely | '
             'Word score alone / 1 / 3 | Distinct writings (of 20), id / hand |', '|---|---|---|---|---|---|---|']
    for path in [q for p in a.checkpoints for q in sorted(glob.glob(p))]:
        model, ds, cfg, ck = P.load_for_sampling(path, dev); model.eval()
        ix = {w: j for j, w in enumerate(ck['sources'])}
        src = [ix.get(w, 0) for w in writers]
        hands = hands_from(a.hands, ck['sources'])
        res = []
        for greedy in (True, False):
            cer, exact, _ = R.score(rd.read(written(model, ds, texts, src, greedy, 0)), texts)
            res.append((cer, exact))
        ink = []
        for t, w in zip(texts, writers):
            got = write(model, ds, [HAND + ' ' + t], ix[w], hands[w], True, 1, 1.0, 0, dev)[0][0]
            ink.append(ds.stroke_tok.decode_word(got) if got is not None else np.zeros((0, 3)))
        _, hand_exact, _ = R.score(rd.read(ink), texts)
        twenty = ck['sources'][1:21]
        distinct = []
        for use_hand in (False, True):
            n = []
            for word in WORDS:
                seen = set()
                for w in twenty:
                    got = write(model, ds, [(HAND + ' ' + word) if use_hand else word], ix[w],
                                hands[w] if use_hand else [], True, 1, 1.0, 0, dev)[0][0]
                    seen.add(got.tobytes() if got is not None else b'')
                n.append(len(seen))
            distinct.append(np.mean(n))
        score = subprocess.run([sys.executable, 'pengpt.py', 'unseen', '--checkpoint', os.path.abspath(path),
                                '--dataset', os.path.abspath('bench.hand.parquet')], cwd='../pengpt',
                               capture_output=True, text=True).stdout.strip().splitlines()[-1]
        ws = score.split('word score ')[1].replace(' alone,', ' /').replace(' after one of their words,', ' /').replace(' after three', '')
        lines.append(f'| {path} | {res[0][1]:.1%} | {res[1][1]:.1%} | {hand_exact:.1%} | {res[0][0]:.3f} | {ws} | '
                     f'{distinct[0]:.1f} / {distinct[1]:.1f} |')
        print(lines[-1], flush=True)
    open(a.out, 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
