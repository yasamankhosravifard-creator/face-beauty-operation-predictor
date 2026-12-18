"""Two numbers the article still needs, read from files that already exist (no model is run, no GPU).

1. How many evaluated faces used the fallback mask (dlib found no face on the reconstruction, so a
   central box was used). The fallback box covers exactly 58.255% of the image, so those faces are
   recognised by that region size in per_face_region_metrics.csv.
2. The "purely statistical layer selection" (v4 selected layers: split-half cosine >= 0.25 and a
   positive validation gain) against the layer rule used in the article (v4 anatomy layers),
   with and without the mask, on validation and test, with a paired bootstrap difference.

Put this file in final_try and run it. It writes article_extra_numbers.txt next to itself.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ===================================== SETTINGS =====================================
STEP2 = Path('/home/system3/yasi/psp project/psp modified/pixel2style2pixel-master/final_try/mapper_v4/step2')
SPLITS = ['validation', 'test']
N_BOOT = 2000
SEED = 0
# =====================================================================================

BOX_PERCENT = 100 * (int(.91 * 256) - int(.12 * 256)) * (int(.87 * 256) - int(.13 * 256)) / 256 ** 2
METRICS = ['percent_change_inside', 'moved_toward_real_after_inside', 'identity_cosine_to_recon',
           'change_inside', 'change_outside']
PAIRS = [('v4 selected + mask', 'v4 anatomy + mask'), ('v4 selected layers', 'v4 anatomy layers')]

lines = []
say = lambda t='': (print(t), lines.append(t))

for split in SPLITS:
    f = STEP2 / split / 'per_face_region_metrics.csv'
    if not f.is_file():
        say(f'[{split}] file not found: {f}')
        continue
    df = pd.read_csv(f)
    faces = df.drop_duplicates('dataset_row')
    say(f'===== {split}: {len(faces)} faces =====')

    # ---- 1. fallback mask
    fb = faces[(faces['region_percent_of_image'] - BOX_PERCENT).abs() < 0.01]
    say(f'1. Fallback box used (no dlib face): {len(fb)} of {len(faces)} faces'
        + (f'  rows: {sorted(fb["dataset_row"].tolist())}' if len(fb) else ''))

    # ---- 2. statistical vs anatomy layer selection
    say('2. Means over faces (statistical selection vs article rule):')
    wide = {v: df[df['variant'] == v].set_index('dataset_row') for v in df['variant'].unique()}
    for v in ['v4 selected layers', 'v4 anatomy layers', 'v4 selected + mask', 'v4 anatomy + mask']:
        if v not in wide:
            say(f'   {v}: not in file')
            continue
        m = wide[v][METRICS].mean()
        say(f'   {v:22s} % inside {m.percent_change_inside:6.2f} | toward real after {m.moved_toward_real_after_inside:+.3f}'
            f' | identity {m.identity_cosine_to_recon:.3f} | inside {m.change_inside:.2f} | outside {m.change_outside:.3f}')
    rng = np.random.default_rng(SEED)
    for a, b in PAIRS:
        if a not in wide or b not in wide:
            continue
        rows = wide[a].index.intersection(wide[b].index)
        for metric in ['moved_toward_real_after_inside', 'identity_cosine_to_recon']:
            d = (wide[a].loc[rows, metric] - wide[b].loc[rows, metric]).dropna().to_numpy()
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            say(f'   {a} − {b}, {metric}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] ({len(d)} faces)')
    say()

out = Path(__file__).with_name('article_extra_numbers.txt')
out.write_text('\n'.join(lines), encoding='utf-8')
print(f'\nSaved {out}')