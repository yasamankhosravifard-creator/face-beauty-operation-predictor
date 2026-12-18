"""Bootstrap 95% confidence intervals for the generation (Part 2) and end-to-end results.
Right-click -> Run. Reads ONLY saved per-face CSV files; no GPU, no models, nothing retrained.

Same procedure as the classifier bootstrap: resample faces with replacement, 2,000 resamples, seed 0,
percentile 95% intervals. Every metric in one table is computed on the SAME resamples, so paired
differences and ratios are computed within each resample (paired bootstrap).

Inputs (written earlier by the evaluation scripts):
  final_try/mapper_v4/step2/test/per_face_region_metrics.csv          (326 test faces, true labels)
  final_try/mapper_v4/step2/test/per_face_landmark_changes.csv
  final_try/mapper_v4/step2/validation/per_face_region_metrics.csv    (328 validation faces)
  final_try/mapper_v4/step2/validation/per_face_landmark_changes.csv
  final_try/thesis_outputs/final_extra/part_A_per_face_metrics.csv    (end-to-end, 326 test faces)
Outputs: final_try/thesis_outputs/final_extra/bootstrap/  (existing files are never overwritten)

Aggregation is exactly as in the original tables: per face, then the mean over faces, ignoring faces
where a value is undefined (e.g. "change inside" when no operation was applied).
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ===================================== SETTINGS =====================================
N_BOOT = 2000
SEED = 0
# ====================================================================================

REPO = Path('/home/system3/yasi/psp project/psp modified/pixel2style2pixel-master')
STEP2 = REPO / 'final_try/mapper_v4/step2'
FINAL_EXTRA = REPO / 'final_try/thesis_outputs/final_extra'
OUT = FINAL_EXTRA / 'bootstrap'

METRICS = {'toward real after': 'moved_toward_real_after_inside', '% inside': 'percent_change_inside',
           'change inside': 'change_inside', 'change outside': 'change_outside',
           'identity': 'identity_cosine_to_recon'}
VARIANTS = ['real after (decoded)', 'Stage 2', 'Stage 2 + mask', 'v4 anatomy layers', 'v4 anatomy + mask']
SAVED = []


def unique(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return path
    n = 2
    while (path.parent / f'{path.stem}_{n}{path.suffix}').exists():
        n += 1
    return path.parent / f'{path.stem}_{n}{path.suffix}'


def save(df, name):
    p = unique(OUT / name)
    df.to_csv(p, index=False)
    SAVED.append(p)


def boot_means(values, idx):
    """values (n,) -> (point estimate, (N_BOOT,) resampled means), NaN-aware like pandas .mean()."""
    values = np.asarray(values, dtype=float)
    return float(np.nanmean(values)), np.nanmean(values[idx], axis=1)


def ci(samples):
    return float(np.nanpercentile(samples, 2.5)), float(np.nanpercentile(samples, 97.5))


def row(table, **kw):
    lo, hi = ci(kw.pop('samples'))
    table.append({**kw, 'ci_low': lo, 'ci_high': hi})


def section(title):
    print('\n' + '=' * 92 + f'\n{title}\n' + '=' * 92)


def show(df):
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(df.round(4).to_string(index=False))


def load_region(split):
    df = pd.read_csv(STEP2 / split / 'per_face_region_metrics.csv')
    missing = [v for v in VARIANTS if v not in set(df.variant)]
    if missing:
        raise ValueError(f'{split}: variants missing from per_face_region_metrics.csv: {missing}')
    wide = {m: df.pivot(index='dataset_row', columns='variant', values=col) for m, col in METRICS.items()}
    return wide


def localization(split, rng):
    """Item 1 (and item 5 for validation): CIs per method and metric, plus item 2's paired differences."""
    wide = load_region(split)
    rows_idx = wide['identity'].index
    n = len(rows_idx)
    idx = rng.integers(0, n, (N_BOOT, n))
    table, boots = [], {}
    for v in VARIANTS:
        for m in METRICS:
            if v == 'real after (decoded)' and m == 'toward real after':
                continue
            point, samples = boot_means(wide[m].loc[rows_idx, v].to_numpy(), idx)
            boots[(v, m)] = (point, samples)
            row(table, split=split, faces=n, method=v, metric=m, estimate=point, samples=samples)
    diffs = []
    pairs = [('Stage 2 + mask', 'v4 anatomy + mask', 'toward real after'),
             ('Stage 2 + mask', 'v4 anatomy + mask', 'identity'),
             ('Stage 2 + mask', 'Stage 2', 'toward real after'),
             ('v4 anatomy + mask', 'v4 anatomy layers', 'toward real after')]
    for a, b, m in pairs:
        pa, sa = boots[(a, m)]
        pb, sb = boots[(b, m)]
        lo, hi = ci(sa - sb)
        diffs.append({'split': split, 'faces': n, 'difference': f'{a} minus {b}', 'metric': m,
                      'estimate': pa - pb, 'ci_low': lo, 'ci_high': hi,
                      'interval_includes_zero': bool(lo <= 0 <= hi)})
    return pd.DataFrame(table), pd.DataFrame(diffs)


def end_to_end(rng):
    """Item 3: end-to-end metrics with predicted labels and the two retention ratios, paired."""
    df = pd.read_csv(FINAL_EXTRA / 'part_A_per_face_metrics.csv')
    cols = {'toward real after': 'toward_real_after_inside_true_region', '% inside': 'percent_change_inside',
            'change inside': 'change_inside', 'change outside': 'change_outside',
            'identity': 'identity_cosine_to_recon'}
    wide = {m: df.pivot(index='row', columns='method', values=c) for m, c in cols.items()}
    v4_true = load_region('test')['toward real after']['v4 anatomy + mask']
    rows_idx = wide['identity'].index.intersection(v4_true.index)
    n = len(rows_idx)
    if n != len(wide['identity'].index):
        print(f'NOTE: {len(wide["identity"].index) - n} end-to-end faces have no v4 true-label value and are left out.')
    idx = rng.integers(0, n, (N_BOOT, n))
    table, boots = [], {}
    for meth in wide['identity'].columns:
        for m in cols:
            point, samples = boot_means(wide[m].loc[rows_idx, meth].to_numpy(), idx)
            boots[(meth, m)] = (point, samples)
            row(table, faces=n, method=meth, metric=m, estimate=point, samples=samples)
    v4t_point, v4t_samples = boot_means(v4_true.loc[rows_idx].to_numpy(), idx)
    row(table, faces=n, method='v4 anatomy + mask, true labels (from mapper test run)',
        metric='toward real after', estimate=v4t_point, samples=v4t_samples)
    a = boots[('(a) Stage 2 + mask, predicted labels', 'toward real after')]
    d = boots[('(d) Stage 2 + mask, true labels', 'toward real after')]
    b = boots[('(b) v4 anatomy + mask, predicted labels', 'toward real after')]
    row(table, faces=n, method='ratio: Stage 2 + mask, predicted / true', metric='toward real after',
        estimate=a[0] / d[0], samples=a[1] / d[1])
    row(table, faces=n, method='ratio: v4 + mask, predicted / true', metric='toward real after',
        estimate=b[0] / v4t_point, samples=b[1] / v4t_samples)
    return pd.DataFrame(table)


def landmarks(split, rng):
    """Item 4: intervals for the eight landmark measures (faces with that operation resampled)."""
    df = pd.read_csv(STEP2 / split / 'per_face_landmark_changes.csv')
    table = []
    for (op, measure), g in df.groupby(['operation', 'measure'], sort=True):
        wide = g.pivot(index='dataset_row', columns='variant', values='change')
        real = g.groupby('dataset_row')['real_after_change'].first().loc[wide.index]
        n = len(wide)
        idx = rng.integers(0, n, (N_BOOT, n))
        series = {'real after': real.to_numpy()}
        for v in ('Stage 2', 'Stage 2 + mask', 'v4 anatomy + mask'):
            if v in wide.columns:
                series[v] = wide[v].to_numpy()
        for name, vals in series.items():
            point, samples = boot_means(vals, idx)
            row(table, split=split, operation=op, measure=measure, faces=n, method=name,
                estimate=point, samples=samples)
    return pd.DataFrame(table)


def main():
    rng = np.random.default_rng(SEED)
    print(f'Bootstrap: {N_BOOT} resamples of faces, seed {SEED}, percentile 95% intervals.')

    section('1-2. Test set, true labels: localization, identity, and paired differences')
    loc_test, diff_test = localization('test', rng)
    save(loc_test, 'ci_localization_test.csv')
    save(diff_test, 'ci_paired_differences_test.csv')
    show(loc_test)
    print()
    show(diff_test)

    section('3. End to end (predicted labels), test set')
    e2e = end_to_end(rng)
    save(e2e, 'ci_end_to_end_test.csv')
    show(e2e)

    section('4. Landmark measures, test and validation')
    lm_test = landmarks('test', rng)
    lm_val = landmarks('validation', rng)
    save(lm_test, 'ci_landmarks_test.csv')
    save(lm_val, 'ci_landmarks_validation.csv')
    show(lm_test)
    print()
    show(lm_val)

    section('5. Validation set, true labels: localization, identity, and paired differences')
    loc_val, diff_val = localization('validation', rng)
    save(loc_val, 'ci_localization_validation.csv')
    save(diff_val, 'ci_paired_differences_validation.csv')
    show(loc_val)
    print()
    show(diff_val)

    section('Saved files')
    for p in SAVED:
        print('  ', p)


if __name__ == '__main__':
    main()