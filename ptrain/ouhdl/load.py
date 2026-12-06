"""Read OUHD-L (Urdu online handwriting, lines) as lists of strokes: pen-down samples grouped by stroke_id."""
import csv, os
import numpy as np


def lines(root, splits=('train', 'val', 'test')):
    for s in splits:
        for k, r in enumerate(csv.DictReader(open(os.path.join(root, s + '.csv'), encoding='utf-8'))):
            yield dict(split=s, n=k, writer=r['writer_id'], text=r['line'], path=os.path.join(root, r['csv']))


def strokes_of(path):
    a = np.genfromtxt(path, delimiter=',', skip_header=1, usecols=(0, 1, 22, 23))   # x, y, pen_down, stroke_id
    a = a[a[:, 2] == 1]
    out = []
    for sid in np.unique(a[:, 3]):
        s = a[a[:, 3] == sid][:, :2]
        if len(s): out.append(s)
    return out


def pages(root, splits=('train', 'val', 'test')):
    """A form's lines (csv_BOARD_0..7 of one series, one writer) as one page: text joined in order, each line's ink
    moved below the one before, so words that a writer wrapped onto another line than the transcript can still be
    found. Yields dict(split, key, writer, text, lines=[paths])."""
    import re
    by = {}
    for ln in lines(root, splits):
        m = re.search(r'Data_(\d+)/csv/csv_(\d+)_(\d+)\.csv$', ln['path'])
        key = (ln['split'], m.group(1), m.group(2))
        by.setdefault(key, []).append((int(m.group(3)), ln))
    for (split, series, board), v in sorted(by.items()):
        v.sort(key=lambda x: x[0])
        if len({ln['writer'] for _, ln in v}) > 1: continue
        yield dict(split=split, key=f'{series}x{board}', writer=v[0][1]['writer'], text=' '.join(ln['text'] for _, ln in v),
                   lines=[ln['path'] for _, ln in v])


def page_strokes(paths):
    out, y = [], None
    for p in paths:
        st = strokes_of(p)
        if not st: continue
        pts = np.concatenate(st)
        lo, hi = np.quantile(pts[:, 1], [0.02, 0.98])
        h = hi - lo
        shift = 0.0 if y is None else y + 0.6 * h - lo
        out += [s + [0, shift] for s in st]
        y = hi + shift
    return out
