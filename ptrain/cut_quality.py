"""Share of fragments (much narrower per letter than the writer's usual) and merges (much wider), by kind of pad."""
import sys, glob
sys.path.insert(0, '../pengpt'); sys.path.insert(0, '../pohdb')
import numpy as np, pandas as pd, poh
from strokes import Strokes
S = Strokes(sys.argv[1]); f = S.files[0]
col = lambda k: [f.tables[k][j] for j in f.cols[k]]
df = pd.DataFrame(dict(id=col('id'), label=col('label'), writer=col('writer')))
df['w'] = [np.ptp(np.concatenate([np.asarray(s, float) for s in S.strokes(i)])[:, 0]) for i in range(len(S))]
df = df[~df.id.str.startswith('synth')].copy()
n = df.label.str.replace(r'[‌،.:!؟?()«»"\-]', '', regex=True).str.len().clip(lower=1)
df['rel'] = (df.w / n) / (df.w / n).groupby(df.writer).transform('median')
types = {}
for p in glob.glob(f'{poh.ROOT}/Writepads/*/*.inkml'):
    types[p.split('/')[-1][:-6]] = None
padid = df.id.str.split('/').str[0]
for p in glob.glob(f'{poh.ROOT}/Writepads/*/*.inkml'):
    pid = p.split('/')[-1][:-6]
    if pid in set(padid): types[pid] = poh.pad(p)['type']
df['type'] = padid.map(types)
g = df.groupby('type')
print(pd.DataFrame({'words': g.size(), 'fragments <0.3': g.rel.apply(lambda r: (r < .3).mean()).round(3),
                    'merges >2.2': g.rel.apply(lambda r: (r > 2.2).mean()).round(3)}))
df.to_parquet(sys.argv[2])
