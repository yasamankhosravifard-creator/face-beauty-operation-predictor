"""Rebuild final_try/split_indices.pt from final_try/split_manifest.csv (right-click -> Run).

Run this once on a fresh copy of the repository, before any other script. The manifest lists, for each
of the 2,256 dataset rows (0-based, in the order of face.xlsx), whether it is in train (1,580),
val (338) or test (338). This is the fixed split used for every result in the thesis and the article.
"""
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / 'split_manifest.csv'
OUT = HERE / 'split_indices.pt'

df = pd.read_csv(MANIFEST)
idx = {k: torch.tensor(sorted(df.loc[df['split'] == k, 'dataset_index'].tolist()), dtype=torch.long)
       for k in ('train', 'val', 'test')}
assert sum(len(v) for v in idx.values()) == len(df) == df['dataset_index'].nunique(), 'manifest is not a partition'
torch.save(idx | {'source': f'rebuilt from {MANIFEST.name}'}, OUT)
print({k: len(v) for k, v in idx.items()}, '->', OUT)
