"""Dataset statistics for the thesis (right-click -> Run). Reads only; changes nothing.

Prints: positives per operation, operations per face, positives per operation in each split,
duplicate before photos (byte-identical files) and whether they cross splits, gender counts.
"""
import hashlib
from pathlib import Path

import pandas as pd
import torch

EXCEL_FILE = Path('/home/system3/yasi/dataset 2256 RGB/face.xlsx')
IMG_DIR = Path('/home/system3/yasi/dataset 2256 RGB/before_RGB_crops')   # before photos (aligned crops)
SPLIT_FILE = Path('/home/system3/yasi/psp project/psp modified/pixel2style2pixel-master/final_try/split_indices.pt')

OPS = ['rejuvenation', 'forehead botox', 'smile line botox', 'jaw reshaping', 'cheek filler',
       'blepharoplasty', 'rhinoplasty', 'face lift', 'chin filler', 'face slimming',
       'lip filler', 'under eye filler']

df = pd.read_excel(EXCEL_FILE).reset_index(drop=True)
missing = [op for op in OPS if op not in df.columns]
if missing:
    raise ValueError(f'Operation columns not found in the Excel file: {missing}')
N = len(df)

# The split file is a PyTorch file holding row indices (0-based) for train / val / test.
split = torch.load(SPLIT_FILE, map_location='cpu', weights_only=False)
df['split'] = ''
for name in ('train', 'val', 'test'):
    df.loc[[int(i) for i in split[name]], 'split'] = name
if (df['split'] == '').any():
    raise ValueError('Some rows are not in any split')

# 1) Positives per operation (count and %)
pos = df[OPS].sum()
print('1) Positives per operation')
print(pd.DataFrame({'count': pos, 'percent': (100 * pos / N).round(1)}).to_string(), '\n')

# 2) Operations per face
k = df[OPS].sum(axis=1)
print('2) Number of operations per face')
print(k.value_counts().sort_index().to_string())
print('% with exactly one operation:', round(100 * (k == 1).mean(), 1), '\n')

# 3) Positives per operation in each split, and split sizes
print('3) Positives per operation in each split')
print(df.groupby('split')[OPS].sum().T[['train', 'val', 'test']].to_string())
print(df['split'].value_counts().reindex(['train', 'val', 'test']).to_string(), '\n')

# 4) Duplicate before photos (byte-identical image files).
#    Files are matched by name stem, because the extension in Excel can differ from the file on disk.
by_stem = {p.stem.casefold(): p for p in IMG_DIR.iterdir() if p.is_file()}
df['file'] = [by_stem.get(Path(str(n).strip()).stem.casefold()) for n in df['before']]
if df['file'].isna().any():
    print('WARNING: no image found for rows', df.index[df['file'].isna()].tolist()[:20])
df['md5'] = [hashlib.md5(p.read_bytes()).hexdigest() if p is not None else None for p in df['file']]
dups = df[df['md5'].notna() & df.duplicated('md5', keep=False)]
groups = dups.groupby('md5')
print('4) Duplicate before photos (identical files)')
print('duplicate groups:', groups.ngroups, '| rows involved:', len(dups))
for _, g in groups:
    print(f'   rows {g.index.tolist()} | files {[p.name for p in g["file"]]} | splits {g["split"].tolist()} '
          f'| same labels: {bool((g[OPS].nunique() == 1).all())}')
cross = [g.index.tolist() for _, g in groups if g['split'].nunique() > 1]
print('groups crossing splits:', len(cross), cross, '\n')

# 5) Gender
print('5) Gender values (including empty cells)')
print(df['gender'].value_counts(dropna=False).to_string() if 'gender' in df.columns else 'no gender column')