"""Each real word's loss under a checkpoint (per pen move, as PenGPT's word score), to find bad cuts and labels.

  python word_loss.py out/p4/best.pt poh2.hand.parquet word_loss.parquet"""
import sys
sys.path.insert(0, '../pengpt')
import numpy as np, torch, torch.nn.functional as F, pandas as pd
import pengpt as P
from strokes import Strokes

ckpt, src, out = sys.argv[1:4]
model, ds, cfg, ck = P.load_for_sampling(ckpt, 'mps'); model.eval()
data = Strokes(src); f = data.files[0]; bank = P.Bank(data, False)
col = lambda k: [f.tables[k][j] for j in f.cols[k]]
ids, labels, writers = col('id'), col('label'), col('writer')
src_ix = {w: i for i, w in enumerate(ds.sources)}
st, rows = ds.stroke_tok, []
items, meta = [], []
for i in range(len(data)):
    if writers[i] not in src_ix or len(labels[i].split()) != 1 or len(labels[i].encode()) > cfg.max_text_length: continue
    pts = bank[i]; tok = st.encode_word(pts)
    items.append(ds.make_item(np.asarray(tok, np.int64), ds.encode_text(labels[i]), src_ix[writers[i]]))
    meta.append((ids[i], labels[i], writers[i], st.moves(pts), len(tok)))
losses = []
with torch.inference_mode():
    for k in range(0, len(items), 128):
        X, C, Y, W = (torch.stack(t) for t in zip(*items[k:k + 128]))
        X, C, Y, W = P.trim((X, C, Y, W), st.PAD)
        logits, _ = model(X.to('mps'), C.to('mps'), source=W.to('mps'))
        l = F.cross_entropy(logits.transpose(1, 2), Y.to('mps'), ignore_index=P.IGNORE_INDEX, reduction='none').sum(1)
        losses += l.cpu().tolist()
df = pd.DataFrame(meta, columns=['id', 'label', 'writer', 'moves', 'tokens'])
df['loss'] = losses; df['score'] = df.loss / df.moves
df.to_parquet(out)
print(df.score.describe()); print(df.sort_values('score', ascending=False).head(15).to_string())
