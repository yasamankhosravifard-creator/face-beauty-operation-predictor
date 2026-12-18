"""Final thesis figures and numbers (right-click -> Run). Uses ONLY the final trained models and saved
features/predictions; nothing is retrained or re-tuned. Outputs: final_try/thesis_outputs/final_extra/
(existing files are never overwritten: a new name with _2, _3, ... is used instead).
Images contain NO text: raw 256x256 panels, one PNG per panel.

PART A  End-to-end demo on the clean test faces: the classifier's PREDICTED operations drive the generator.
        (a) Stage 2 + mask, (b) v4 anatomy + mask (strength 1), (c) v4 anatomy + mask strength 3
        (illustration, generated for the example faces only), (d) Stage 2 + mask from the TRUE labels.
        Metrics table + 4 automatically chosen example faces (panels + JSON).
PART B  Classifier uncertainty: test mAP / macro-F1 / per-operation AP on all 338 and on the 333 clean
        test faces; bootstrap 95% intervals (2,000 face resamples, fixed seed), incl. out-of-fold mAP.
PART C  Edit strength 0/1/2/3 for 4 operations (v4 anatomy + mask), one clean test face each.

"Clean test" = test faces whose before photo has no identical copy in train/val (identical pSp W+ code,
the same check used in the mapper evaluation).

This file must be able to import the two final scripts (paths below):
  final_try/operation_predictor_v3/operation_predictor_v3.py
  final_try/mapper_v4/step2/mapper_v4_step2_generate_evaluate.py
"""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score

# ===================================== SETTINGS =====================================
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0
ILLUSTRATION_STRENGTH = 3.0
PART_C_OPERATIONS = ['lip filler', 'rhinoplasty', 'face slimming', 'forehead botox']
PART_C_STRENGTHS = [0, 1, 2, 3]
# After looking at part_C_candidates.json you can force specific faces (dataset rows, 0-based), e.g.
# PART_C_ROWS = {'lip filler': 1234}. Faces not listed are chosen automatically.
PART_C_ROWS = {}
# Force the 4 Part A example faces instead of automatic choice, e.g. [101, 202, 303, 404]; None = automatic.
EXAMPLE_ROWS = None
# ====================================================================================

REPO = Path('/home/system3/yasi/psp project/psp modified/pixel2style2pixel-master')
FINAL = REPO / 'final_try'
PRED_RUN = FINAL / 'operation_predictor_v3'
PRED_SCRIPT = PRED_RUN / 'operation_predictor_v3.py'
MAPPER_SCRIPT = FINAL / 'mapper_v4' / 'step2' / 'mapper_v4_step2_generate_evaluate.py'
OUT = FINAL / 'thesis_outputs' / 'final_extra'
SAVED = []


# ----------------------------------------------------------------------------- helpers
def import_file(path, name):
    if not path.exists():
        found = sorted(path.parent.parent.rglob(path.name))
        if not found:
            raise FileNotFoundError(path)
        path = found[0]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def unique(path):
    """Never overwrite: return path, or path with _2, _3, ... if it already exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return path
    n = 2
    while (path.parent / f'{path.stem}_{n}{path.suffix}').exists():
        n += 1
    return path.parent / f'{path.stem}_{n}{path.suffix}'


def save_png(arr, rel):
    p = unique(OUT / rel)
    Image.fromarray(np.ascontiguousarray(arr)).save(p)
    SAVED.append(p)


def save_mask(mask, rel):
    save_png((np.clip(mask, 0, 1) * 255).round().astype(np.uint8), rel)


def save_csv(df, rel, **kw):
    p = unique(OUT / rel)
    df.to_csv(p, **kw)
    SAVED.append(p)


def save_json(obj, rel):
    p = unique(OUT / rel)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    SAVED.append(p)


def section(title):
    print('\n' + '=' * 92 + f'\n{title}\n' + '=' * 92)


def mean_ap(Y, P):
    return float(np.mean([average_precision_score(Y[:, k], P[:, k]) for k in range(Y.shape[1])]))


def macro_f1(Y, P, thr):
    pred = P >= thr[None, :]
    tp = (pred & (Y == 1)).sum(0)
    fp = (pred & (Y == 0)).sum(0)
    fn = (~pred & (Y == 1)).sum(0)
    denom = 2 * tp + fp + fn
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def bootstrap(Y, P, thr, n, seed):
    """Percentile 95% intervals over face resamples. Returns dict of arrays of resampled statistics."""
    rng = np.random.default_rng(seed)
    N, K = Y.shape
    maps, f1s, per_op = [], [], np.full((n, K), np.nan)
    skipped = 0
    for b in range(n):
        idx = rng.integers(0, N, N)
        y, p = Y[idx], P[idx]
        aps = []
        for k in range(K):
            if 0 < y[:, k].sum() < len(y):
                per_op[b, k] = average_precision_score(y[:, k], p[:, k])
                aps.append(per_op[b, k])
            else:
                skipped += 1
        maps.append(np.mean(aps))
        if thr is not None:
            f1s.append(macro_f1(y, p, thr))
    return {'mAP': np.array(maps), 'F1': np.array(f1s), 'per_op': per_op, 'skipped_op_resamples': skipped}


def ci(x):
    x = np.asarray(x)[~np.isnan(np.asarray(x))]
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def region_metrics(out, recon, after, mask_applied, mask_true, emb_cos):
    """Same definitions as the mapper evaluation (channel-mean |difference|, 0-255, mask > 0.5)."""
    o, r, a = (x.astype(np.float32) for x in (out, recon, after))
    diff = np.abs(o - r).mean(-1)
    res = {'identity_cosine_to_recon': emb_cos}
    if mask_applied is None:
        res.update(change_inside=np.nan, change_outside=float(diff.mean()), percent_change_inside=np.nan)
    else:
        hard = mask_applied > 0.5
        total = diff.sum()
        res.update(change_inside=float(diff[hard].mean()) if hard.any() else np.nan,
                   change_outside=float(diff[~hard].mean()),
                   percent_change_inside=float(100 * diff[hard].sum() / total) if total > 0 else np.nan)
    hard_t = mask_true > 0.5
    res['toward_real_after_inside_true_region'] = float(
        (np.abs(r - a).mean(-1) - np.abs(o - a).mean(-1))[hard_t].mean()) if hard_t.any() else np.nan
    return res


# ----------------------------------------------------------------------------- main
def main():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print('Loading the final pipeline code (no training)...')
    v3 = import_file(PRED_SCRIPT, 'final_predictor')
    m = import_file(MAPPER_SCRIPT, 'final_mapper')
    ops = list(v3.OP_NAMES)
    if ops != list(m.OP_NAMES):
        raise ValueError('Operation order differs between the predictor and the mapper')
    K = len(ops)

    # ---------------- data, split, clean test
    frame, Y_all, paths = v3.load_dataset()
    thresholds = json.loads((PRED_RUN / 'thresholds.json').read_text())
    thr = np.array([thresholds[op] for op in ops])
    final_name = json.loads((PRED_RUN / 'summary.json').read_text())['final_model']
    tb, _, _, tids = m.load_split('train')
    vb, _, _, vids = m.load_split('val')
    sb, sa, sy, sids = m.load_split('test')
    if not np.array_equal(sy.numpy().astype(int), Y_all[sids]):
        raise ValueError('Test labels in the mapper cache differ from the Excel labels')
    seen = set(m.keys_of(tb)) | set(m.keys_of(vb))
    keep = np.array([k not in seen for k in m.keys_of(sb)])
    dup_rows = sorted(int(r) for r in sids[~keep])
    section('Clean test set')
    print(f'Test faces: {len(sids)} | clean: {int(keep.sum())} | excluded (identical photo in train/val): '
          f'{len(dup_rows)}')
    for r in dup_rows:
        print(f'   row {r}: {paths[r].name}')

    # ---------------- classifier probabilities on all 338 test faces
    pred_file = PRED_RUN / 'test_predictions.csv'
    if pred_file.exists():
        tp = pd.read_csv(pred_file).set_index('dataset_index')
        P_test = np.stack([tp.loc[sids, f'{op}_prob'].to_numpy() for op in ops], axis=1)
        print(f'Classifier probabilities: saved output of the one-time test evaluation ({pred_file.name}; '
              f'final model = {final_name}).')
    else:
        print('test_predictions.csv not found: computing probabilities with the saved final models...')
        cfg = json.loads((PRED_RUN / 'config.json').read_text())
        import argparse
        fargs = argparse.Namespace(flip=cfg['flip'], dino_tokens=cfg['dino_tokens'],
                                   stretch=cfg.get('stretch', False), new_split=False)
        bank = v3.FeatureBank(paths, Y_all, np.sort(sids), 'test', fargs)
        P_test = np.zeros((len(sids), K))
        for k, op in enumerate(ops):
            files = sorted((PRED_RUN / 'models' / op.replace(' ', '_')).glob('*.pth'))
            p = np.zeros(len(sids))
            for f in files:
                net = v3.TripleFusionPredictor(dino_dim=bank.dim).to(v3.DEVICE)
                net.load_state_dict(torch.load(f, map_location=v3.DEVICE, weights_only=True))
                p += v3.predict(net, bank, sids, v3.OP_REGION[op]) / len(files)
            if final_name == 'blend':
                import pickle
                lr_files = sorted((PRED_RUN / 'logreg_models' / op.replace(' ', '_')).glob('*.pkl'))
                lr = np.zeros(len(sids))
                for f in lr_files:
                    with open(f, 'rb') as fh:
                        lr += v3.logistic_predict(pickle.load(fh), k, sids, bank) / len(lr_files)
                p = (p + lr) / 2
            P_test[:, k] = p
    Y_test = Y_all[sids]
    PRED = P_test >= thr[None, :]

    # ================================================================== PART B (fast, done first)
    section('PART B. Classifier uncertainty')
    rows_b = []
    sets = {'all test (338)': np.ones(len(sids), bool), 'clean test (333)': keep}
    summary_b = {}
    for name, sel in sets.items():
        Y, P = Y_test[sel], P_test[sel]
        bs = bootstrap(Y, P, thr, N_BOOTSTRAP, BOOTSTRAP_SEED)
        summary_b[name] = {'n_faces': int(sel.sum()), 'mAP': mean_ap(Y, P), 'mAP_95CI': ci(bs['mAP']),
                           'macro_F1': macro_f1(Y, P, thr), 'macro_F1_95CI': ci(bs['F1'])}
        for k, op in enumerate(ops):
            lo, hi = ci(bs['per_op'][:, k])
            rows_b.append({'set': name, 'operation': op, 'AP': average_precision_score(Y[:, k], P[:, k]),
                           'AP_95CI_low': lo, 'AP_95CI_high': hi, 'positives': int(Y[:, k].sum()),
                           'chance_AP': float(Y[:, k].mean()),
                           'F1': f1_score(Y[:, k], P[:, k] >= thr[k], zero_division=0)})
    oof = pd.read_csv(PRED_RUN / 'oof_predictions.csv')
    Y_oof = np.stack([oof[f'{op}_label'].to_numpy() for op in ops], axis=1).astype(int)
    P_oof = np.stack([oof[f'{op}_prob_final'].to_numpy() for op in ops], axis=1)
    bs_oof = bootstrap(Y_oof, P_oof, None, N_BOOTSTRAP, BOOTSTRAP_SEED)
    summary_b['out-of-fold (1,918)'] = {'n_faces': len(Y_oof), 'mAP': mean_ap(Y_oof, P_oof),
                                        'mAP_95CI': ci(bs_oof['mAP'])}
    per_op_b = pd.DataFrame(rows_b)
    save_csv(per_op_b, 'part_B_per_operation_AP.csv', index=False)
    tab = pd.DataFrame([{'set': k, **{kk: (f'{vv[0]:.4f} - {vv[1]:.4f}' if isinstance(vv, tuple) else vv)
                                      for kk, vv in v.items()}} for k, v in summary_b.items()])
    save_csv(tab, 'part_B_summary.csv', index=False)
    print(tab.to_string(index=False))
    print(f'\nPer-operation AP with 95% intervals on the clean test set:')
    print(per_op_b[per_op_b['set'] == 'clean test (333)'][['operation', 'AP', 'AP_95CI_low', 'AP_95CI_high',
                                                           'positives', 'chance_AP', 'F1']].round(3).to_string(
        index=False))
    print(f'Bootstrap: {N_BOOTSTRAP} resamples of faces, seed {BOOTSTRAP_SEED}, percentile intervals. '
          f'Resamples where an operation had no positives are skipped for that operation '
          f'(test: rare; out-of-fold: {bs_oof["skipped_op_resamples"]}).')

    # ================================================================== PART A
    section('PART A. End-to-end: predicted operations drive the generator')
    clean_idx = np.where(keep)[0]  # positions in the test cache
    no_pred_all = int((PRED[clean_idx].sum(1) == 0).sum())
    exact = (PRED[clean_idx] == (Y_test[clean_idx] == 1)).all(1)
    print(f'Clean test faces: {len(clean_idx)} | no operation predicted: {no_pred_all} | '
          f'predicted set exactly equal to the true set: {int(exact.sum())} ({100 * exact.mean():.1f}%) | '
          f'mean operations predicted per face: {PRED[clean_idx].sum(1).mean():.2f} '
          f'(true: {Y_test[clean_idx].sum(1).mean():.2f})')
    eval_idx = clean_idx[Y_test[clean_idx].sum(1) > 0]  # >= 1 true operation
    no_pred_eval = int((PRED[eval_idx].sum(1) == 0).sum())
    print(f'Metrics use the {len(eval_idx)} clean faces with >= 1 true operation; '
          f'{no_pred_eval} of them have no predicted operation (output = reconstruction).')

    # ---- choose the 4 example faces (from predictions and labels only, before generating)
    if EXAMPLE_ROWS:
        pos = {int(r): i for i, r in enumerate(sids)}
        examples = [(pos[int(r)], 'chosen by EXAMPLE_ROWS') for r in EXAMPLE_ROWS if int(r) in pos]
    else:
        examples, used = [], set()
        correct = [i for i in eval_idx if (PRED[i] == (Y_test[i] == 1)).all()]
        correct.sort(key=lambda i: -P_test[i][PRED[i]].mean())
        for i in correct:
            main_op = ops[int(np.argmax(np.where(Y_test[i] == 1, P_test[i], -1)))]
            if main_op not in used:
                used.add(main_op)
                examples.append((i, f'fully correct, main operation {main_op}'))
            if len(examples) == 3:
                break
        mixed = [i for i in eval_idx if (PRED[i] & (Y_test[i] == 0)).any() and (~PRED[i] & (Y_test[i] == 1)).any()]
        if mixed:
            i = max(mixed, key=lambda i: P_test[i][PRED[i] & (Y_test[i] == 0)].max())
            examples.append((i, 'at least one false alarm and one missed operation'))
    example_pos = {i for i, _ in examples}

    # ---- generator
    dirs = torch.load(m.DIRECTIONS, map_location='cpu', weights_only=False)
    coarse = dirs['split_half_cosine'].numpy()[:, 0:4].mean(1)
    for k, op in enumerate(ops):
        m.ANATOMY_LAYERS[op] = list(range(0, 8)) if coarse[k] >= m.COARSE_RELIABILITY else list(range(4, 8))
    d_anat = m.layer_masked_directions(dirs)['anatomy']
    decoder, avg = m.load_decoder()
    id_net = m.load_identity_model()
    y_pred_t = torch.as_tensor(PRED, dtype=torch.float32)
    y_true_t = sy.float()
    s2_pred = m.stage2_after(sb[eval_idx], y_pred_t[eval_idx])
    s2_true = m.stage2_after(sb[eval_idx], y_true_t[eval_idx])
    if s2_pred is None:
        raise FileNotFoundError('Stage 2 checkpoint is needed for Part A')
    v4_pred = m.edit_latents(sb[eval_idx], y_pred_t[eval_idx], d_anat, 1.0)

    per_face, stored = [], {}
    t0 = time.time()
    B = m.DECODE_BATCH
    for s in range(0, len(eval_idx), B):
        idx = eval_idx[s:s + B]
        imgs = {name: m.decode(decoder, avg, w) for name, w in
                {'recon': sb[idx], 'after': sa[idx], 'a_raw': s2_pred[s:s + B],
                 'd_raw': s2_true[s:s + B], 'b_raw': v4_pred[s:s + B]}.items()}
        for j, i in enumerate(idx):
            recon, after = imgs['recon'][j], imgs['after'][j]
            lm, _ = m.landmarks(recon)
            masks = m.op_masks(lm)
            p_ops = [ops[k] for k in range(K) if PRED[i, k]]
            t_ops = [ops[k] for k in range(K) if Y_test[i, k] == 1]
            M_pred = np.max([masks[o] for o in p_ops], axis=0) if p_ops else None
            M_true = np.max([masks[o] for o in t_ops], axis=0)
            if p_ops:
                out_a = m.blend(imgs['a_raw'][j], recon, M_pred)
                out_b = m.blend(imgs['b_raw'][j], recon, M_pred)
            else:
                out_a = out_b = recon
            out_d = m.blend(imgs['d_raw'][j], recon, M_true)
            if id_net is not None:
                e = m.embed(id_net, np.stack([recon, out_a, out_b, out_d]))
                cos = [float((e[0] * e[q]).sum()) for q in (1, 2, 3)]
            else:
                cos = [np.nan] * 3
            row = int(sids[i])
            face = {'row': row, 'true_ops': t_ops, 'predicted_ops': p_ops,
                    'landmarks_found': lm is not None}
            for key, out, M, c in (('(a) Stage 2 + mask, predicted labels', out_a, M_pred, cos[0]),
                                   ('(b) v4 anatomy + mask, predicted labels', out_b, M_pred, cos[1]),
                                   ('(d) Stage 2 + mask, true labels', out_d, M_true, cos[2])):
                face[key] = region_metrics(out, recon, after, M, M_true, c)
            per_face.append(face)
            if i in example_pos:
                stored[i] = {'recon': recon, 'a': out_a, 'b': out_b, 'd': out_d, 'after': after,
                             'mask_pred': M_pred if M_pred is not None else np.zeros((256, 256), np.float32),
                             'masks': masks}
        done = min(s + B, len(eval_idx))
        if done % 40 < B or done == len(eval_idx):
            print(f'  {done}/{len(eval_idx)} faces ({time.time() - t0:.0f}s)')

    # ---- metrics table
    rows_a = []
    for face in per_face:
        for key in ('(a) Stage 2 + mask, predicted labels', '(b) v4 anatomy + mask, predicted labels',
                    '(d) Stage 2 + mask, true labels'):
            rows_a.append({'row': face['row'], 'method': key, **face[key]})
    df_a = pd.DataFrame(rows_a)
    save_csv(df_a, 'part_A_per_face_metrics.csv', index=False)
    order = ['(a) Stage 2 + mask, predicted labels', '(b) v4 anatomy + mask, predicted labels',
             '(d) Stage 2 + mask, true labels']
    table_a = df_a.groupby('method').agg(
        faces=('row', 'count'), change_inside=('change_inside', 'mean'), change_outside=('change_outside', 'mean'),
        percent_change_inside=('percent_change_inside', 'mean'),
        toward_real_after_true_region=('toward_real_after_inside_true_region', 'mean'),
        identity=('identity_cosine_to_recon', 'mean')).reindex(order)
    save_csv(table_a, 'part_A_metrics_summary.csv')
    print('\nPart A metrics (clean test faces with >= 1 true operation; per face, then averaged).')
    print('change_inside / percent_change_inside: over faces where at least one operation was applied;')
    print('toward_real_after_true_region: inside the TRUE operations\' region, decoded real after face.')
    print(table_a.round(3).to_string())

    # ---- example faces: panels (no text) + JSON
    if examples:
        ill = {i: m.decode(decoder, avg, m.edit_latents(sb[i:i + 1], y_pred_t[i:i + 1], d_anat,
                                                        ILLUSTRATION_STRENGTH))[0] for i, _ in examples}
        for n_ex, (i, why) in enumerate(examples, 1):
            if i not in stored:
                print(f'Example row {int(sids[i])} skipped: it is not a clean test face with >= 1 true operation')
                continue
            st = stored[i]
            recon = st['recon']
            out_c = m.blend(ill[i], recon, st['mask_pred']) if PRED[i].any() else recon
            tag = f'part_A_example{n_ex}_row{int(sids[i])}'
            for name, arr in (('1_reconstruction', recon), ('2_a_stage2_mask_predicted', st['a']),
                              ('3_b_v4_mask_predicted_strength1', st['b']),
                              (f'4_c_v4_mask_predicted_strength{ILLUSTRATION_STRENGTH:g}_ILLUSTRATION', out_c),
                              ('5_d_stage2_mask_true', st['d']), ('6_real_after_decoded', st['after'])):
                save_png(arr, f'{tag}/{name}.png')
            save_mask(st['mask_pred'], f'{tag}/7_mask_predicted_operations.png')
            face = next(f for f in per_face if f['row'] == int(sids[i]))
            save_json({'row': int(sids[i]), 'file': paths[int(sids[i])].name, 'why_chosen': why,
                       'true_operations': face['true_ops'], 'predicted_operations': face['predicted_ops'],
                       'probabilities': {op: round(float(P_test[i, k]), 4) for k, op in enumerate(ops)},
                       'thresholds': {op: float(thr[k]) for k, op in enumerate(ops)},
                       'metrics': {key: {kk: (None if (isinstance(vv, float) and np.isnan(vv)) else round(vv, 4))
                                         for kk, vv in face[key].items()} for key in order}},
                      f'{tag}/info.json')
            print(f'Example {n_ex}: row {int(sids[i])} ({why}) | true {face["true_ops"]} | '
                  f'predicted {face["predicted_ops"]}')

    # ================================================================== PART C
    section('PART C. Edit strength 0 / 1 / 2 / 3 (v4 anatomy + mask, one operation alone)')
    candidates = {}
    for op in PART_C_OPERATIONS:
        k = ops.index(op)
        cand = [i for i in clean_idx if Y_test[i, k] == 1]
        cand.sort(key=lambda i: (Y_test[i].sum() != 1, -P_test[i, k]))  # single-operation faces first
        candidates[op] = [{'row': int(sids[i]), 'file': paths[int(sids[i])].name,
                           'n_true_ops': int(Y_test[i].sum()), 'prob': round(float(P_test[i, k]), 3)}
                          for i in cand[:6]]
        if not cand:
            print(f'{op}: no clean test face with this operation')
            continue
        if op in PART_C_ROWS:
            i = int(np.where(sids == PART_C_ROWS[op])[0][0])
        else:
            i = cand[0]
        onehot = torch.zeros(1, K)
        onehot[0, k] = 1
        lat = torch.cat([m.edit_latents(sb[i:i + 1], onehot, d_anat, float(s)) for s in PART_C_STRENGTHS])
        imgs = m.decode(decoder, avg, lat)
        mask = m.op_masks(m.landmarks(imgs[0])[0])[op]
        tag = f'part_C_{op.replace(" ", "_")}_row{int(sids[i])}'
        for s, img in zip(PART_C_STRENGTHS, imgs):
            save_png(m.blend(img, imgs[0], mask) if s else imgs[0], f'{tag}/strength_{s}.png')
        save_mask(mask, f'{tag}/mask.png')
        print(f'{op}: row {int(sids[i])} ({paths[int(sids[i])].name}), true operations '
              f'{[ops[q] for q in range(K) if Y_test[i, q] == 1]}')
    save_json(candidates, 'part_C_candidates.json')
    print('Other candidate faces per operation are listed in part_C_candidates.json; to use one (e.g. to avoid '
          'a watermark), put its row in PART_C_ROWS and run again (new files get a _2 suffix).')

    # ================================================================== summary
    section('SUMMARY')
    print(f'Clean test: {int(keep.sum())} of {len(sids)} faces; excluded duplicate rows: {dup_rows}')
    for name, v in summary_b.items():
        line = f'{name}: mAP {v["mAP"]:.3f} (95% CI {v["mAP_95CI"][0]:.3f}-{v["mAP_95CI"][1]:.3f})'
        if 'macro_F1' in v:
            line += f', macro-F1 {v["macro_F1"]:.3f} (95% CI {v["macro_F1_95CI"][0]:.3f}-{v["macro_F1_95CI"][1]:.3f})'
        print(line)
    print(f'End-to-end: exact operation set on {int(exact.sum())}/{len(clean_idx)} clean faces; '
          f'{no_pred_all} faces with no predicted operation.')
    for meth, r in table_a.iterrows():
        print(f'{meth}: inside {r.change_inside:.2f}, outside {r.change_outside:.3f}, '
              f'{r.percent_change_inside:.1f}% inside, toward real after {r.toward_real_after_true_region:+.3f}, '
              f'identity {r.identity:.3f}')
    print(f'\nSaved {len(SAVED)} files in {OUT}:')
    for p in SAVED:
        print('  ', p.relative_to(OUT))
    print(f'Total time {time.time() - t_start:.0f}s')


if __name__ == '__main__':
    main()