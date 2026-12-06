"""poh18: poh14_nopages + model-cut page words at looser thresholds (lead >= 1 nat, rate <= 1.5 nats/move; run 13 used
2 and 1.135), held-out words removed as the reader matches them."""
import sys, json, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, '.'); import reader as R
h = set(json.load(open('reader/heldout_words.json')))
a = pq.read_table('poh14_nopages.hand.parquet'); t = pq.read_table('pages_m8_all.hand.parquet')
lead, rate, lab = t.column('lead').to_pylist(), t.column('rate').to_pylist(), t.column('label').to_pylist()
keep = [l >= 1 and r <= 1.5 and R.plain(x) not in h for l, r, x in zip(lead, rate, lab)]
strict = sum(l >= 2 and r <= 1.135 and R.plain(x) not in h for l, r, x in zip(lead, rate, lab))
p = t.filter(keep).select(a.schema.names).cast(a.schema)
out = pa.concat_tables([a, p]); pq.write_table(out, 'poh18_m8pages_loose.hand.parquet')
print(f'all cut {t.num_rows}; strict {strict}; loose kept {p.num_rows}; total {out.num_rows}; writers {len(set(out.column("writer").to_pylist()))}')
