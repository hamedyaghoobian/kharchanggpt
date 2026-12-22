"""A second Persian reader, to pick preferences for KharchangGPT's preference training without touching the frozen one.

reader/reader.pt judges legibility on its held-out words; a model trained to please it would inflate that number. This
reader is the same CRNN with another seed, and it is kept from two sets of words: the benchmark's held-out words, as
before, and a second set of its own (reward_words.json), disjoint from them. Preference pairs are built only on that
second set, which the handwriting model trained on but this reader never saw, so it cannot read a scrawl as a word it
memorised.

  python reward_reader.py poh12.hand.parquet --out reader_b/"""
import argparse, json, os, random, sys, zlib
from collections import Counter

import numpy as np
import torch

import reader as R

bench_word = R.held_word


def reward_word(word, counts):
    w = R.plain(word)
    return (bool(w) and w.isalpha() and 2 <= counts[w] <= 60 and not bench_word(word, counts)
            and zlib.crc32(('reward:' + w).encode()) % 5 == 0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('--out', default='reader_b')
    ap.add_argument('--epochs', type=int, default=12); ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=1234)
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    _, labels, _, real = R.load_words(a.data)
    counts = Counter(R.plain(labels[i]) for i in real)
    reward = sorted({R.plain(labels[i]) for i in real if reward_word(labels[i], counts)})
    os.makedirs(a.out, exist_ok=True)
    json.dump(reward, open(os.path.join(a.out, 'reward_words.json'), 'w'), ensure_ascii=False)
    print(f'{len(reward)} reward words ({sum(R.plain(labels[i]) in set(reward) for i in real)} ink)', flush=True)
    R.held_word = lambda word, counts: bench_word(word, counts) or reward_word(word, counts)
    R.train(a)
