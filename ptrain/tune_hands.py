"""For each hand of the web demo, which of its candidate seed words (hand_seeds.mjs) make its writing easiest to read?
Each candidate writes 40 common words after its three, greedily; the reader reads them. Tuning words come from the
training labels and exclude every held-out word, so the legibility benchmark stays untouched. The best index per hand
goes into the demo as HAND_SEED in pen.js, one hex digit per writer.

  python tune_hands.py hand_cands.json hand_tuned.json 40 [checkpoint, default out/p8/best.pt]"""
import collections, json, sys
sys.path.insert(0, '../pengpt'); sys.path.insert(0, '.')
import numpy as np, torch
import pengpt as P, reader as R
HAND = 'باران دریا سلام'
cands = json.load(open(sys.argv[1])); out = sys.argv[2]; N = int(sys.argv[3])
dev = P.resolve_device('auto')
rd = R.Loaded('reader/reader.pt', dev)
held = set(json.load(open('reader/heldout_words.json')))
bank, labels, writers, real = R.load_words('poh12.hand.parquet')
count = collections.Counter(R.plain(labels[i]) for i in real)
words = [w for w, _ in count.most_common() if w not in held and w.isalpha() and 2 <= len(w) <= 7 and w not in HAND.split()][:N]
print('tuning words:', ' '.join(words), flush=True)
model, ds, cfg, ck = P.load_for_sampling(sys.argv[4] if len(sys.argv) > 4 else 'out/p8/best.pt', dev); model.eval()
st = ds.stroke_tok
guide = 2.0 if ds.cfg.label_drop > 0 else 1.0
told = torch.from_numpy(np.stack([ds.encode_text(HAND + ' ' + w) for w in words])).to(dev)
blank = torch.from_numpy(ds.encode_text(''))[None]
def first_word(row):
    end = np.flatnonzero(row == st.END); row = row[:end[0]] if end.size else row
    row = row[row != st.PAD]; ws = [w[w != st.WORD] for w in np.split(row, np.flatnonzero(row == st.WORD))]
    ws = [w for w in ws if len(w)]; return st.decode_word(ws[0]) if ws else np.zeros((0, 3))
result = []
with torch.inference_mode():
    for c in cands:
        scores = []
        for k, toks in enumerate(c['cands']):
            if toks is None: scores.append(None); continue
            seq = [st.BOS] + [t for w in toks for t in [*w, st.WORD, st.WORD]]
            start = torch.tensor([seq] * len(words), device=dev)
            got = model.generate(start, told, max_new_tokens=ds.cfg.max_seq_length - len(seq), do_sample=False,
                                 end_token=st.END, pad_token=st.PAD, source=torch.full((len(words),), c['index'], device=dev),
                                 guidance=guide, blank=blank).cpu().numpy()[:, len(seq):]
            cer, exact, n = R.score(rd.read([first_word(r) for r in got]), words)
            scores.append([round(exact, 4), round(cer, 4)])
        ok = [k for k, s in enumerate(scores) if s]
        best = max(ok, key=lambda k: (scores[k][0], -scores[k][1]))
        result.append({'writer': c['writer'], 'best': best, 'scores': scores})
        if len(result) % 20 == 0: print(len(result), flush=True)
json.dump({'words': words, 'hands': result}, open(out, 'w'))
first = np.mean([next(s for s in r['scores'] if s)[0] for r in result]); top = np.mean([r['scores'][r['best']][0] for r in result])
print(f'tuning words read exactly: first working seed {first:.1%}, best of candidates {top:.1%}')
