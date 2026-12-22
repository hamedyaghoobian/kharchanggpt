"""Preference training for KharchangGPT, after Inkling's SMPO (pythonomar22.github.io, "Post-Training Inkling 2 Mini to
write math by hand"): the model writes a word several times, a reader says which writings it can read, and the model is
taught to prefer those.

Judge: the reward reader (reward_reader.py, reader_b/), never the frozen reader/reader.pt, which only measures the result.
Words: the reward reader's own held-out words (reader_b/reward_words.json), which the handwriting model trained on and the
reward reader never saw; four in five build pairs, the fifth picks the round. The benchmark's held-out words are not used.

Each round, for every (word, writer) on those words, in two conditions (the word alone, as legible_fa.py writes it, and
after the hand's three hidden words, as the web demo writes it), the model writes the word greedily and K times at a
temperature. The reward reader scores each writing by the CTC log-likelihood of the true word per character. A pair is
the best writing (read exactly) against the worst (not read exactly), if they differ and their scores are far enough
apart. The loss, per pair, is SMPO's: cross-entropy on the chosen writing, plus a smooth penalty that falls to zero once
the chosen writing's mean log-probability per token beats the rejected one's by a margin; plus, every step, ordinary
next-token loss on a batch of real ink, so the model stays near the hands it learned. No writer dropout and no pen jitter
while scoring pairs, so both sides of a pair see the same model.

  python prefs.py out/p8/best.pt --out out/p8pref --rounds 3"""
import argparse, json, os, random, sys, time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '../pengpt'); sys.path.insert(0, '.')
import pengpt as P  # noqa: E402
import reader as R  # noqa: E402

HAND = 'باران دریا سلام'


def rows_for(data, words, sources):
    """(word, writer) pairs of the reward words, by writers the model trained on, one per pair."""
    bank, labels, writers, real = R.load_words(data)
    seen, out = set(), []
    for i in real:
        w, src = R.plain(labels[i]), writers[i]
        if w in words and src in sources and not R.held_writer(src) and (labels[i], src) not in seen:
            seen.add((labels[i], src)); out.append((labels[i], src))
    return out


def hands_from(path, sources):
    """Each writer's three hidden words, as the web demo writes them (demo_hands.mjs): by source index."""
    return {sources[k + 1]: [np.array(t, np.int64) for t in h] for k, h in enumerate(json.load(open(path))) if h}


@torch.no_grad()
def write(model, ds, texts, src, prefix, greedy, k, temp, seed, dev):
    """First word written for each text, k times each, all after the same prefix; token arrays (no END)."""
    st = ds.stroke_tok
    seq = [st.BOS] + [t for w in prefix for t in [*w, st.WORD, st.WORD]]
    told = torch.from_numpy(np.stack([ds.encode_text(t) for t in texts for _ in range(k)])).to(dev)
    start = torch.tensor([seq] * len(told), device=dev)
    g = torch.Generator(dev).manual_seed(seed)
    out = model.generate(start, told, max_new_tokens=ds.cfg.max_seq_length - len(seq) - 1, temperature=temp,
                         do_sample=not greedy, end_token=st.END, pad_token=st.PAD,
                         source=torch.full((len(told),), src, device=dev), generator=g,
                         guidance=2.0 if ds.cfg.label_drop > 0 else 1.0,
                         blank=torch.from_numpy(ds.encode_text(''))[None]).cpu().numpy()[:, len(seq):]
    words = []
    for row in out:
        end = np.flatnonzero(row == st.END); done = bool(end.size)
        row = row[:end[0]] if done else row
        row = row[row != st.PAD]
        parts = [w[w != st.WORD] for w in np.split(row, np.flatnonzero(row == st.WORD))]
        parts = [w for w in parts if len(w)]
        words.append(parts[0].astype(np.int64) if parts and (done or len(parts) > 1) else None)
    return [words[j * k:(j + 1) * k] for j in range(len(texts))]


@torch.no_grad()
def judge(rd, inks, texts):
    """Reward reader: (read exactly, CTC log-likelihood of the true word per character) for each ink."""
    pics = [R.picture(p) for p in inks]
    out = [None] * len(pics)
    order = sorted(range(len(pics)), key=lambda j: pics[j].shape[1])
    for s in range(0, len(order), 64):
        idx = order[s:s + 64]
        x, _, _ = R.collate([(pics[j], []) for j in idx])
        logits = rd.model(x.to(rd.device))
        read = R.decode(logits, rd.itos)
        lp = logits.log_softmax(-1).transpose(0, 1).float().cpu()
        tgt = [[rd.chars[c] for c in R.plain(texts[j]) if c in rd.chars] for j in idx]
        nll = F.ctc_loss(lp, torch.tensor(sum(tgt, [])), torch.full((len(idx),), lp.shape[0], dtype=torch.long),
                         torch.tensor([len(t) for t in tgt]), blank=0, reduction='none', zero_infinity=True)
        for j, r, n, t in zip(idx, read, nll.tolist(), tgt):
            out[j] = (R.plain(r) == R.plain(texts[j]), -n / max(1, len(t)))
    return out


def item(ds, prefix, word, text, src):
    """Training item for `word` written after `prefix`: loss on the word's tokens and END only."""
    st = ds.stroke_tok
    tokens = np.concatenate([t for w in prefix for t in (w, [st.WORD] * 2)] + [word]).astype(np.int64)
    x, c, y, w = ds.make_item(tokens, ds.encode_text(text), src)
    y[:len(tokens) - len(word)] = P.IGNORE_INDEX
    return x, c, y, w


def mean_logp(model, X, C, Y, W):
    logits, _ = model(X, C, source=W)
    lp = -F.cross_entropy(logits.transpose(1, 2), Y, ignore_index=P.IGNORE_INDEX, reduction='none')
    n = (Y != P.IGNORE_INDEX).sum(1).clamp(min=1)
    return lp.sum(1) / n


def sample_round(model, ds, rd, rows, hands, ix, a, rnd, dev):
    """Write every (word, writer) in both conditions; return pairs and the round's greedy reading rate."""
    by = defaultdict(list)
    for text, src in rows:
        by[src].append(text)
    pairs, greedy_ok, greedy_n = [], 0, 0
    model.eval()
    for n, (src, texts) in enumerate(sorted(by.items())):
        for cond in ('alone', 'hand'):
            prefix = hands.get(src) if cond == 'hand' else []
            if prefix is None:
                continue
            full = [(HAND + ' ' + t) if cond == 'hand' else t for t in texts]
            if any(len(f.encode()) > ds.cfg.max_text_length for f in full):
                keep = [j for j, f in enumerate(full) if len(f.encode()) <= ds.cfg.max_text_length]
                texts, full = [texts[j] for j in keep], [full[j] for j in keep]
            if not texts:
                continue
            g = write(model, ds, full, ix[src], prefix, True, 1, 1.0, 0, dev)
            s = write(model, ds, full, ix[src], prefix, False, a.k, a.temperature, 1000 * rnd + n, dev)
            for text, f, gw, sw in zip(texts, full, g, s):
                cands = [w for w in gw + sw if w is not None and len(w)]
                uniq = list({w.tobytes(): w for w in cands}.values())
                if len(uniq) < 2:
                    continue
                scores = judge(rd, [ds.stroke_tok.decode_word(w) for w in uniq], [text] * len(uniq))
                if gw[0] is not None:
                    greedy_n += 1; greedy_ok += scores[[u.tobytes() for u in uniq].index(gw[0].tobytes())][0] if gw[0].tobytes() in [u.tobytes() for u in uniq] else 0
                best = max(range(len(uniq)), key=lambda j: (scores[j][0], scores[j][1]))
                worst = min(range(len(uniq)), key=lambda j: (scores[j][0], scores[j][1]))
                if scores[best][0] and not scores[worst][0] and scores[best][1] - scores[worst][1] >= a.gap:
                    pairs.append((prefix, uniq[best], uniq[worst], f, ix[src]))
        if n % 40 == 0:
            print(f'  round {rnd}: {n}/{len(by)} writers, {len(pairs)} pairs', flush=True)
    return pairs, greedy_ok / max(1, greedy_n)


@torch.no_grad()
def readable(model, ds, rd, rows, hands, ix, dev):
    """Greedy reading rate on the round-picking words, by the reward reader, both conditions."""
    model.eval()
    by = defaultdict(list)
    for text, src in rows:
        by[src].append(text)
    inks, texts = [], []
    for src, ts in sorted(by.items()):
        for cond in ('alone', 'hand'):
            prefix = hands.get(src) if cond == 'hand' else []
            if prefix is None:
                continue
            full = [(HAND + ' ' + t) if cond == 'hand' else t for t in ts]
            for t, w in zip(ts, write(model, ds, full, ix[src], prefix, True, 1, 1.0, 0, dev)):
                inks.append(ds.stroke_tok.decode_word(w[0]) if w[0] is not None else np.zeros((0, 3))); texts.append(t)
    return float(np.mean([ok for ok, _ in judge(rd, inks, texts)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('--out', required=True)
    ap.add_argument('--data', default='poh12.hand.parquet')
    ap.add_argument('--reward', default='reader_b')
    ap.add_argument('--hands', default='demo_hands.json')
    ap.add_argument('--rounds', type=int, default=3); ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--temperature', type=float, default=0.7); ap.add_argument('--gap', type=float, default=0.5)
    ap.add_argument('--margin', type=float, default=0.3); ap.add_argument('--beta', type=float, default=10.0)
    ap.add_argument('--lam', type=float, default=1.0); ap.add_argument('--anchor', type=float, default=1.0)
    ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--batch', type=int, default=32); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = P.resolve_device('auto')
    torch.manual_seed(0); random.seed(0)
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    model, ds, cfg, _ = P.load_for_sampling(a.ckpt, dev)
    model.cfg.source_dropout, model.cfg.pen_pos_jitter = 0.0, 0
    sources = ck['sources']; ix = {s: j for j, s in enumerate(sources)}
    train_ds, _, _ = P.create_datasets(P.restore(ck['data_config']), merges=ck['merges'], sources=sources)
    anchor = P.infinite_batches(train_ds, a.batch, seed=7)
    rd = R.Loaded(os.path.join(a.reward, 'reader.pt'), dev)
    words = json.load(open(os.path.join(a.reward, 'reward_words.json')))
    pick = {w for w in words if hash_(w) % 5 == 0}
    rows = rows_for(a.data, set(words), set(sources))
    train_rows = [r for r in rows if R.plain(r[0]) not in pick]
    pick_rows = [r for r in rows if R.plain(r[0]) in pick]
    if a.limit:
        train_rows, pick_rows = train_rows[:a.limit], pick_rows[:a.limit // 4]
    hands = hands_from(a.hands, sources)
    print(f'{len(train_rows)} pair rows, {len(pick_rows)} round-picking rows; {len(hands)} hands', flush=True)
    log = open(os.path.join(a.out, 'log.jsonl'), 'a')
    base = readable(model, ds, rd, pick_rows, hands, ix, dev)
    print(f'round 0: reward reader reads {base:.1%} of round-picking words', flush=True)
    log.write(json.dumps({'round': 0, 'pick_read': base}) + '\n'); log.flush()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    for rnd in range(1, a.rounds + 1):
        t0 = time.time()
        pairs, greedy_rate = sample_round(model, ds, rd, train_rows, hands, ix, a, rnd, dev)
        print(f'round {rnd}: {len(pairs)} pairs ({time.time() - t0:.0f} s); greedy read {greedy_rate:.1%}', flush=True)
        model.train()
        steps, stats = 0, defaultdict(float)
        for ep in range(a.epochs):
            random.shuffle(pairs)
            for s in range(0, len(pairs), a.batch):
                chunk = pairs[s:s + a.batch]
                good = [item(ds, p, c, f, src) for p, c, _, f, src in chunk]
                bad = [item(ds, p, r, f, src) for p, _, r, f, src in chunk]
                X, C, Y, W = (t.to(dev) for t in P.trim(tuple(torch.stack(t) for t in zip(*(good + bad))), ds.stroke_tok.PAD))
                lp = mean_logp(model, X, C, Y, W)
                lc, lr_ = lp[:len(good)], lp[len(good):]
                ce = -lc.mean()
                pen = F.softplus(a.beta * (a.margin - (lc - lr_))).mean() / a.beta
                Xa, Ca, Ya, Wa = (t.to(dev) for t in next(anchor))
                _, real = model(Xa, Ca, targets=Ya, source=Wa)
                loss = ce + a.lam * pen + a.anchor * real
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); steps += 1
                for k, v in (('ce', ce), ('pen', pen), ('real', real), ('delta', (lc - lr_).mean())):
                    stats[k] += v.item()
                if steps % 50 == 0:
                    print(f'  round {rnd} step {steps}: ' + ' '.join(f'{k} {v / steps:.3f}' for k, v in stats.items()), flush=True)
        rate = readable(model, ds, rd, pick_rows, hands, ix, dev)
        print(f'round {rnd}: reward reader reads {rate:.1%} of round-picking words ({time.time() - t0:.0f} s)', flush=True)
        log.write(json.dumps({'round': rnd, 'pairs': len(pairs), 'steps': steps, 'pick_read': rate,
                              **{k: v / max(1, steps) for k, v in stats.items()}}) + '\n'); log.flush()
        torch.save({**ck, 'model': model.state_dict(), 'pref': {'round': rnd, **vars(a)}},
                   os.path.join(a.out, f'round{rnd}.pt'))


def hash_(w):
    import zlib
    return zlib.crc32(('pick:' + w).encode())


if __name__ == '__main__':
    main()
