"""Can what a Persian handwriting model writes be read? The Persian counterpart of PenGPT's tools/legible.py.

Each checkpoint writes the same held-out words (reader/heldout_words.json: words the reader never saw, and that runs
from 8 on never trained on), each for the known writer who wrote it in POH-Db, as the most likely ink and sampled at
temperature 1. The Persian reader (reader.py) reads them back; the same reader on the real ink of the same words is
the mark to reach. Letters and digits only; exact match and character error.

  python legible_fa.py out/p8/best.pt out/p9/best.pt --data poh12.hand.parquet --n 600 [--out legible.md]

Runs before 8 trained on these very words (and most of these very inks); the table says so in its last column."""
import argparse, glob, json, os, random, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'pengpt'))
import pengpt as P  # noqa: E402
import reader as R  # noqa: E402


def pairs(data, held, n, seed=0):
    """The same n (row, word, writer) of held-out words by known writers, every time."""
    bank, labels, writers, real = R.load_words(data)
    rows = [i for i in real if R.plain(labels[i]) in held and not R.held_writer(writers[i])]
    random.Random(seed).shuffle(rows)
    rows = rows[:n]
    return bank, rows, [labels[i] for i in rows], [writers[i] for i in rows]


@torch.inference_mode()
def written(model, ds, texts, sources, greedy, seed, batch=64):
    st, device, out = ds.stroke_tok, next(model.parameters()).device, []
    for k in range(0, len(texts), batch):
        told = torch.from_numpy(np.stack([ds.encode_text(t) for t in texts[k:k + batch]])).to(device)
        start = torch.full((len(told), 1), st.BOS, device=device)
        tokens = model.generate(start, told, ds.cfg.max_seq_length - 1, do_sample=not greedy, end_token=st.END,
                                pad_token=st.PAD, source=torch.as_tensor(sources[k:k + batch], device=device),
                                generator=torch.Generator(device).manual_seed(seed + k))
        out += [st.decode(t) for t in tokens[:, 1:].cpu().numpy()]
    return out


def trained_on(ck, held, run_dir):
    """How many of the held-out words the checkpoint's own training file contains."""
    path = ck['data_config'].get('dataset', '') if isinstance(ck['data_config'], dict) else getattr(ck['data_config'], 'dataset', '')
    for base in (run_dir, os.path.join(HERE, '..', 'pengpt'), HERE):
        p = os.path.normpath(os.path.join(base, path))
        if os.path.exists(p):
            _, labels, _, real = R.load_words(p)
            n = len({R.plain(labels[i]) for i in real} & held)
            return f'yes, {n} of {len(held)}' if n else 'no'
    return f'unknown ({path})'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoints', nargs='+')
    ap.add_argument('--data', default='poh12.hand.parquet')
    ap.add_argument('--reader', default='reader/reader.pt')
    ap.add_argument('--n', type=int, default=600)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='legible.md')
    ap.add_argument('--sheet', default='', help='also draw the first few words of each run, real ink on top')
    a = ap.parse_args()
    device = P.resolve_device('auto')
    reader = R.Loaded(a.reader, device)
    held = set(json.load(open(os.path.join(os.path.dirname(a.reader), 'heldout_words.json'))))
    bank, rows, texts, writers = pairs(a.data, held, a.n, a.seed)
    lines = [f'{len(rows)} held-out words by known writers, read by {a.reader}; letters and digits only.', '',
             '| Run | Ink | Character error | Read exactly | Trained on these words |', '|---|---|---|---|---|']
    real = [bank[i] for i in rows]
    cer, exact, n = R.score(reader.read(real), texts)
    lines.append(f'| real ink | | {cer:.3f} | {exact:.1%} | |'); print(lines[-1], flush=True)
    shown = {'real': real}
    for path in [q for p in a.checkpoints for q in sorted(glob.glob(p))]:
        model, ds, cfg, ck = P.load_for_sampling(path, device)
        model.eval()
        ix = {w: j for j, w in enumerate(ck['sources'])}
        sources = [ix.get(w, ix.get('', 0)) for w in writers]
        known = sum(w in ix for w in writers)
        run = os.path.basename(os.path.dirname(os.path.abspath(path)))
        seen = trained_on(ck, held, os.path.dirname(os.path.abspath(path)))
        for greedy in (True, False):
            ink = written(model, ds, texts, sources, greedy, a.seed)
            cer, exact, n = R.score(reader.read(ink), texts)
            kind = 'most likely' if greedy else 'sampled, T=1'
            lines.append(f'| {run} | {kind} | {cer:.3f} | {exact:.1%} | {seen} |'); print(lines[-1], f'({known}/{len(writers)} writers known)', flush=True)
            if not greedy:
                shown[run] = ink
    open(a.out, 'w').write('\n'.join(lines) + '\n')
    if a.sheet:
        draw(a.sheet, shown, texts)


def draw(path, shown, texts, n=12):
    from PIL import Image
    pics = {k: [R.picture(p)[:, ::-1] for p in v[:n]] for k, v in shown.items()}   # unmirrored, as written
    W = max(im.shape[1] for v in pics.values() for im in v)
    sheet = np.zeros((len(pics) * (R.HEIGHT + 6), n * (W + 10)))
    for r, (k, v) in enumerate(pics.items()):
        for c, im in enumerate(v):
            sheet[r * (R.HEIGHT + 6):r * (R.HEIGHT + 6) + R.HEIGHT, c * (W + 10):c * (W + 10) + im.shape[1]] = im
    Image.fromarray((255 - sheet * 255).astype('uint8')).save(path)
    print(path, 'rows:', list(pics), 'words:', texts[:n])


if __name__ == '__main__':
    main()
