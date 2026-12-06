"""A Persian handwriting reader, to say whether what a model writes can be read: the Persian counterpart of the TrOCR
reader in PenGPT's tools/legible.py. Ink (real or written by a model) is drawn as a picture by the same function,
mirrored so that Persian runs left to right, and read by a small CRNN (convolutions, a bidirectional LSTM, CTC) trained
on POH-Db's real ink.

The reader never sees two things: the writers held out of the handwriting models (crc32(writer) % 8 == 0), and a set of
held-out *words* (about a tenth of the distinct words that occur at most 20 times). Most words in POH-Db are written by
many writers, so a reader trained on every word could read garbage as the nearest word it knows; the held-out words
are what legibility is measured on, and the handwriting models trained from now on leave them out too.

  python reader.py train ../ptrain/poh12.hand.parquet --out reader/        # trains, writes reader.pt and heldout_words.json
  python reader.py real  reader/reader.pt ../ptrain/poh12.hand.parquet      # the ceiling: real ink of held-out words

Scoring follows legible.py: letters and digits only (ZWNJ, punctuation and signs dropped), exact match and character
error. Arabic forms of ی and ک and Arabic-Indic digits are read as their Persian forms."""
import argparse, json, math, os, random, sys, unicodedata, zlib
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'pengpt'))
from strokes import Strokes, to_strokes  # noqa: E402
import pengpt as P  # noqa: E402

HEIGHT, MAXW = 64, 640
FOLD = str.maketrans({'ي': 'ی', 'ى': 'ی', 'ك': 'ک', 'ة': 'ه', 'ۀ': 'ه',
                      **{chr(0x660 + d): chr(0x6F0 + d) for d in range(10)},
                      **{chr(0x30 + d): chr(0x6F0 + d) for d in range(10)}})


def plain(text):
    """What is scored: letters and digits only, in Persian forms, no diacritics, no ZWNJ."""
    t = unicodedata.normalize('NFC', text).translate(FOLD)
    return ''.join(c for c in t if c.isalnum() and not unicodedata.category(c).startswith('M'))


def held_word(word, counts):
    w = plain(word)   # words of letters only: every number is unique anyway, and digits stay in training
    return bool(w) and not any(c.isdigit() for c in w) and counts[w] <= 20 and zlib.crc32(w.encode()) % 10 == 0


def held_writer(writer):
    return zlib.crc32(writer.encode()) % 8 == 0


def picture(points, width=3, rng=None):
    """Ink as a white-on-black picture HEIGHT high, mirrored (Persian then runs left to right), as a float array."""
    from PIL import Image, ImageDraw
    strokes = to_strokes(points)
    if not strokes:
        return np.zeros((HEIGHT, HEIGHT), np.float32)
    if rng is not None:   # a little shear, slant and stretch, as the handwriting models are trained with
        a, sh, sx = rng.uniform(-0.05, 0.05), rng.uniform(-0.15, 0.15), rng.uniform(0.85, 1.15)
        M = np.array([[sx * math.cos(a), sh - math.sin(a)], [math.sin(a), math.cos(a)]])
        strokes = [s @ M.T for s in strokes]
        width = int(rng.integers(2, 5))
    p = np.concatenate(strokes)
    pad = 6
    k = (HEIGHT - 2 * pad) / max(np.ptp(p[:, 1]), 0.15)
    w = int(min(MAXW - 2 * pad, k * np.ptp(p[:, 0]))) + 2 * pad
    kx = min(k, (MAXW - 2 * pad) / max(np.ptp(p[:, 0]), 1e-6))
    img = Image.new('L', (max(w, 16), HEIGHT), 0)
    d = ImageDraw.Draw(img)
    for s in strokes:
        q = (s - p.min(0)) * [kx, k] + pad
        q[:, 0] = img.width - q[:, 0]          # mirror
        pts = [tuple(x) for x in q]
        d.line(pts if len(pts) > 1 else pts * 2, fill=255, width=width, joint='curve')
    return np.asarray(img, np.float32) / 255.0


class Reader(nn.Module):
    def __init__(self, n_chars):
        super().__init__()
        c = [1, 64, 128, 192, 256, 256]
        layers = []
        for i in range(5):
            layers += [nn.Conv2d(c[i], c[i + 1], 3, padding=1), nn.BatchNorm2d(c[i + 1]), nn.ReLU()]
            layers += [nn.MaxPool2d((2, 2) if i < 2 else (2, 1))]
        self.cnn = nn.Sequential(*layers)                 # 64 high -> 2, width / 4
        self.rnn = nn.LSTM(256 * 2, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.out = nn.Linear(512, n_chars + 1)            # 0 is the CTC blank

    def forward(self, x):                                 # x: B, 1, H, W
        f = self.cnn(x)                                   # B, C, 2, W/4
        f = f.permute(0, 3, 1, 2).flatten(2)              # B, W/4, C*2
        return self.out(self.rnn(f)[0])                   # B, T, n+1


def aspect(points):
    """How wide a word is drawn, in pictures HEIGHT high (without drawing it)."""
    p = np.asarray(points, float).reshape(-1, 3)
    p = p[p[:, 2] == 1] if (p[:, 2] == 1).any() else p
    return min(MAXW, (HEIGHT - 12) * np.ptp(p[:, 0]) / max(np.ptp(p[:, 1]), 0.15) + 12)


class ByWidth(torch.utils.data.Sampler):
    """Batches of words of about the same width, in a fresh random order every epoch: less padding."""
    def __init__(self, widths, batch):
        self.widths, self.batch = np.asarray(widths), batch

    def __iter__(self):
        rng = np.random.default_rng()
        order = rng.permutation(len(self.widths))
        chunks = [order[k:k + self.batch * 50] for k in range(0, len(order), self.batch * 50)]
        batches = []
        for c in chunks:
            c = c[np.argsort(self.widths[c])]
            batches += [c[k:k + self.batch].tolist() for k in range(0, len(c), self.batch)]
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return math.ceil(len(self.widths) / self.batch)


def load_words(path):
    S = Strokes(path); f = S.files[0]
    col = lambda k: [f.tables[k][j] for j in f.cols[k]]
    ids, labels, writers = col('id'), col('label'), col('writer')
    bank = P.Bank(S, False)
    real = [i for i in range(len(S)) if not ids[i].startswith('synth')]
    return bank, [labels[i] for i in range(len(S))], [writers[i] for i in range(len(S))], real


class Words(torch.utils.data.Dataset):
    def __init__(self, bank, rows, labels, chars, augment):
        self.bank, self.rows, self.labels, self.chars, self.augment = bank, rows, labels, chars, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        i = self.rows[k]
        rng = np.random.default_rng() if self.augment else None
        img = picture(self.bank[i], rng=rng)
        target = [self.chars[c] for c in plain(self.labels[i]) if c in self.chars]
        return img, target


def collate(batch):
    w = max(img.shape[1] for img, _ in batch)
    w = min(MAXW, (w + 63) // 64 * 64)   # a few widths only: the Mac GPU compiles a graph for every new shape
    x = torch.zeros(len(batch), 1, HEIGHT, w)
    for j, (img, _) in enumerate(batch):
        x[j, 0, :, :img.shape[1]] = torch.from_numpy(img)
    targets = [t for _, t in batch]
    return x, torch.tensor(sum(targets, [])), torch.tensor([len(t) for t in targets])


def decode(logits, itos):
    best = logits.argmax(-1).cpu().numpy()
    out = []
    for row in best:
        s, last = [], 0
        for t in row:
            if t != last and t != 0:
                s.append(itos[t])
            last = t
        out.append(''.join(s))
    return out


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def score(read, texts):
    """Character error and words read exactly, letters and digits only (as legible.py)."""
    pairs = [(plain(r), plain(t)) for r, t in zip(read, texts) if plain(t)]
    cer = sum(distance(r, t) for r, t in pairs) / sum(len(t) for _, t in pairs)
    return cer, float(np.mean([r == t for r, t in pairs])), len(pairs)


class Loaded:
    def __init__(self, path, device):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        self.chars, self.device = ck['chars'], device
        self.itos = {v: k for k, v in self.chars.items()}
        self.model = Reader(len(self.chars)).to(device).eval()
        self.model.load_state_dict(ck['model'])

    @torch.inference_mode()
    def read(self, inks, batch=64):
        """Words are read in batches of similar width (padding runs through the LSTM, so a word's reading should not
        depend on how wide the other words in its batch are), then put back in order."""
        pics = [picture(p) for p in inks]
        order = sorted(range(len(pics)), key=lambda k: pics[k].shape[1])
        out = [None] * len(pics)
        for k in range(0, len(order), batch):
            idx = order[k:k + batch]
            x, _, _ = collate([(pics[j], []) for j in idx])
            for j, r in zip(idx, decode(self.model(x.to(self.device)), self.itos)):
                out[j] = r
        return out


def train(a):
    device = P.resolve_device('auto')
    bank, labels, writers, real = load_words(a.data)
    counts = Counter(plain(labels[i]) for i in real)
    held = sorted({plain(labels[i]) for i in real if held_word(labels[i], counts)})
    heldset = set(held)
    usable = [i for i in real if plain(labels[i])]
    tr = [i for i in usable if not held_writer(writers[i]) and plain(labels[i]) not in heldset]
    va = [i for i in usable if held_writer(writers[i]) and plain(labels[i]) not in heldset]
    chars = {c: j + 1 for j, c in enumerate(sorted({c for i in tr for c in plain(labels[i])}))}
    print(f'{len(real)} real words; {len(held)} held-out words ({sum(plain(labels[i]) in heldset for i in real)} ink), '
          f'train {len(tr)}, check {len(va)}; {len(chars)} characters', flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(held, open(os.path.join(a.out, 'heldout_words.json'), 'w'), ensure_ascii=False)
    random.Random(0).shuffle(va); va = va[:1500]
    widths = [aspect(bank[i]) for i in tr]
    dl = torch.utils.data.DataLoader(Words(bank, tr, labels, chars, True), batch_sampler=ByWidth(widths, a.batch),
                                     num_workers=a.workers, collate_fn=collate, persistent_workers=a.workers > 0)
    vl = torch.utils.data.DataLoader(Words(bank, va, labels, chars, False), batch_size=128, num_workers=2, collate_fn=collate)
    model = Reader(len(chars)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    itos = {v: k for k, v in chars.items()}
    best, step = None, 0
    for ep in range(a.epochs):
        model.train()
        for x, t, tl in dl:
            logits = model(x.to(device))
            lp = logits.log_softmax(-1).transpose(0, 1).float().cpu()     # T, B, C (CTC on CPU: MPS lacks it)
            il = torch.full((x.shape[0],), lp.shape[0], dtype=torch.long)
            loss = F.ctc_loss(lp, t, il, tl, blank=0, zero_infinity=True)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); step += 1
            if step % 200 == 0:
                print(f'epoch {ep} step {step}/{steps} loss {loss.item():.3f}', flush=True)
        model.eval(); read, texts = [], []
        with torch.inference_mode():
            for x, t, tl in vl:
                read += decode(model(x.to(device)), itos)
        texts = [labels[i] for i in va]
        cer, exact, n = score(read, texts)
        print(f'epoch {ep}: held-out writers, known words: character error {cer:.3f}, read exactly {exact:.1%} ({n})', flush=True)
        if best is None or cer < best:
            best = cer
            torch.save({'model': model.state_dict(), 'chars': chars, 'epoch': ep, 'cer': cer}, os.path.join(a.out, 'reader.pt'))
    print('best', best)


def real(a):
    device = P.resolve_device('auto')
    R = Loaded(a.reader, device)
    held = set(json.load(open(os.path.join(os.path.dirname(a.reader), 'heldout_words.json'))))
    bank, labels, writers, realrows = load_words(a.data)
    rows = [i for i in realrows if plain(labels[i]) in held]
    read = R.read([bank[i] for i in rows])
    for name, keep in [('all', lambda i: True), ('known writers', lambda i: not held_writer(writers[i])),
                       ('held-out writers', lambda i: held_writer(writers[i]))]:
        sel = [k for k, i in enumerate(rows) if keep(i)]
        cer, exact, n = score([read[k] for k in sel], [labels[rows[k]] for k in sel])
        print(f'real ink of held-out words, {name}: character error {cer:.3f}, read exactly {exact:.1%} ({n} words)')
    if a.show:
        for k in range(0, len(rows), max(1, len(rows) // a.show))[:a.show]:
            print(labels[rows[k]], '->', read[k])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    t = sp.add_parser('train'); t.add_argument('data'); t.add_argument('--out', default='reader')
    t.add_argument('--epochs', type=int, default=12); t.add_argument('--batch', type=int, default=64)
    t.add_argument('--lr', type=float, default=1e-3); t.add_argument('--workers', type=int, default=4)
    r = sp.add_parser('real'); r.add_argument('reader'); r.add_argument('data'); r.add_argument('--show', type=int, default=0)
    a = ap.parse_args()
    {'train': train, 'real': real}[a.cmd](a)
