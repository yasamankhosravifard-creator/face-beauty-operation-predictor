"""Mapper v4, step 1: operation edit directions in W+ (right-click -> Run).

Idea
----
For every training pair, the latent change D = W_after - W_before (raw pSp W+) is modelled as
    D = b + sum_k y_k * d_k + noise
b   = change shared by ALL after photos (lighting, makeup, photographer style). Discarded later.
d_k = extra change associated with operation k, averaged over all its training pairs.
This is a closed-form ridge regression (seconds, no GPU training).

What this script does (TRAIN and VAL caches only; the TEST cache is never opened)
  1. Fits b and d_k on the training pairs.
  2. Reliability: refits on many random halves of the training set and measures, per operation
     and per W+ layer, how similar the two halves' directions are (cosine). High = a real,
     repeatable effect; near 0 = noise.
  3. Validation gain: per operation and layer, how much d_k reduces the error on validation
     pairs that had only that operation.
  4. Selects, per operation, the layers that are reliable, help on validation, and are allowed
     (default: layers 0-7, which control shape; fine layers mostly control colour/lighting).
  5. Latent-MSE table on validation (identity, shared shift, full linear model, operations only,
     selected layers, shuffled labels) so results connect to Stages 1-2.
  6. Preview images per operation: original BEFORE photo, reconstruction, the edit on coarse /
     middle / fine / all / selected layers, all layers at 2x strength, the decoded real after
     face, and the original AFTER photo.

Validation pairs whose before photo is identical to a training before photo are excluded from
validation metrics (duplicate photos found in the predictor work).

Outputs: final_try/mapper_v4/step1/
  directions.pt                (b, d_k, reliability, gains, selected layers; used by step 2)
  layer_reliability.csv, validation_latent_mse.csv, summary.json, previews/<operation>.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

# ================================= SETTINGS =================================
RIDGE = 1.0                       # regularization of the 12 operation directions (not of b)
N_SPLITS = 20                     # random half-splits for the reliability check
COS_THRESHOLD = 0.25              # minimum split-half cosine for a layer to count as reliable
ALLOWED_LAYERS = list(range(0, 8))  # layers an edit may use (0-7 = shape); add 8..17 to allow fine layers
PREVIEW_FACES = 3                 # validation faces per operation in the preview images
DECODE_BATCH = 4                  # lower if the GPU runs out of memory
HEAT_MAX = 30                     # pixel difference (0-255 scale) shown as the brightest colour
SEED = 0
# ============================================================================

REPO = Path('/home/system3/yasi/psp project/psp modified/pixel2style2pixel-master')
CACHE_DIR = REPO / 'training/training_mapper/12 different ops/fresh_paired_wplus_2256_v1'
PSP_CKPT = REPO / 'pretrained_models/psp_ffhq_encode.pt'
DATA_DIR = Path('/home/system3/yasi/dataset 2256 RGB')
EXCEL_FILE = DATA_DIR / 'face.xlsx'
BEFORE_DIR = DATA_DIR / 'before_RGB_crops'
AFTER_DIR = DATA_DIR / 'after_RGB_crops'
OUT = REPO / 'final_try/mapper_v4/step1'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OP_NAMES = ['rejuvenation', 'forehead botox', 'smile line botox', 'jaw reshaping',
            'cheek filler', 'blepharoplasty', 'rhinoplasty', 'face lift',
            'chin filler', 'face slimming', 'lip filler', 'under eye filler']
NUM_OPS, NUM_LAYERS = 12, 18
LAYER_GROUPS = {'coarse 0-3': range(0, 4), 'middle 4-7': range(4, 8), 'fine 8-17': range(8, 18),
                'all 0-17': range(0, 18)}
# Approximate operation regions on the aligned 256x256 face (left, top, right, bottom), normalized.
REGION_BOXES = {'forehead': (0.16, 0.10, 0.84, 0.49), 'eyes': (0.13, 0.27, 0.87, 0.61),
                'nose': (0.25, 0.36, 0.75, 0.77), 'midface': (0.13, 0.37, 0.87, 0.82),
                'mouth': (0.18, 0.57, 0.82, 0.89), 'lower_face': (0.10, 0.48, 0.90, 0.97)}
OP_REGION = {'rejuvenation': None, 'forehead botox': 'forehead', 'smile line botox': 'midface',
             'jaw reshaping': 'lower_face', 'cheek filler': 'midface', 'blepharoplasty': 'eyes',
             'rhinoplasty': 'nose', 'face lift': 'lower_face', 'chin filler': 'lower_face',
             'face slimming': 'lower_face', 'lip filler': 'mouth', 'under eye filler': 'eyes'}
STAGE_MSE_REFERENCE = {'identity (reported earlier)': 0.578901, 'Stage 1': 0.503645, 'Stage 2': 0.559720}


# ----------------------------------------------------------------------------- data
def trusted_load(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return torch.load(path, map_location='cpu', weights_only=False)


def load_split(name):
    data = trusted_load(CACHE_DIR / f'paired_wplus_{name}.pt')
    wb, wa, y = [data[k].detach().double().cpu() for k in ('w_before', 'w_after', 'labels')]
    if wb.shape[1:] != (NUM_LAYERS, 512) or wa.shape != wb.shape or y.shape != (len(wb), NUM_OPS):
        raise ValueError(f'Unexpected {name} shapes: {wb.shape}, {wa.shape}, {y.shape}')
    if not all(torch.isfinite(t).all() for t in (wb, wa, y)):
        raise ValueError(f'Non-finite values in {name}')
    ids = np.asarray(data['dataset_indices'], dtype=np.int64)
    return wb, wa, y, ids


def photo_paths(column, folder):
    """Dataset row -> aligned photo path, matched by filename stem (case-insensitive)."""
    frame = pd.read_excel(EXCEL_FILE).reset_index(drop=True)
    by_stem = {p.stem.casefold(): p for p in folder.iterdir() if p.is_file()}
    return [by_stem.get(Path(str(n).strip()).stem.casefold()) for n in frame[column]]


def load_photo(path):
    if path is None:
        return np.full((256, 256, 3), 200, dtype=np.uint8)  # grey placeholder if a file is missing
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((256, 256), Image.LANCZOS))


# ----------------------------------------------------------------------------- model
def fit(D, Y, ridge=RIDGE):
    """Ridge regression D ~ b + Y d. D: (N, 9216), Y: (N, 12). Returns b (9216,), d (12, 9216)."""
    X = torch.cat([torch.ones(len(Y), 1, dtype=D.dtype), Y], dim=1)
    A = X.T @ X + torch.diag(torch.tensor([0.0] + [ridge] * NUM_OPS, dtype=D.dtype))
    B = torch.linalg.solve(A, X.T @ D)
    return B[0], B[1:]


def per_layer(x):
    return x.reshape(*x.shape[:-1], NUM_LAYERS, 512)


def layer_mask_tensor(mask):
    """(12, 18) bool -> (12, 9216) float multiplier."""
    return torch.as_tensor(mask, dtype=torch.float64).repeat_interleave(512, dim=1)


# ----------------------------------------------------------------------------- decoding
def load_decoder():
    """Same loading as the Stage 3 script."""
    sys.path.insert(0, str(REPO))
    from models.stylegan2.model import Generator
    ckpt = trusted_load(PSP_CKPT)
    decoder = Generator(1024, 512, 8).to(DEVICE)
    source = ckpt.get('state_dict', ckpt)
    state = {k[len('decoder.'):]: v for k, v in source.items() if k.startswith('decoder.')}
    decoder.load_state_dict(state, strict=True)
    decoder.eval().requires_grad_(False)
    avg = ckpt['latent_avg'].detach().float()
    avg = avg.reshape(1, 1, 512) if avg.ndim == 1 else avg.reshape(1, -1, 512)
    return decoder, avg.expand(1, NUM_LAYERS, 512).contiguous().to(DEVICE)


@torch.no_grad()
def decode(decoder, avg, w_raw):
    """Raw W+ (B, 18, 512) -> uint8 images (B, 256, 256, 3). latent_avg added exactly once."""
    out = []
    for s in range(0, len(w_raw), DECODE_BATCH):
        w = w_raw[s:s + DECODE_BATCH].float().to(DEVICE)
        img, _ = decoder([w + avg], input_is_latent=True, randomize_noise=False)
        img = F.interpolate(img.clamp(-1, 1), size=(256, 256), mode='area')
        out.append(((img + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def heatmap(diff):
    """(256, 256) absolute pixel difference -> RGB heat image (black = no change, yellow = large)."""
    from matplotlib import cm
    return (cm.inferno(np.clip(diff / HEAT_MAX, 0, 1))[..., :3] * 255).astype(np.uint8)


def box_mask(region):
    m = np.zeros((256, 256), dtype=bool)
    if region is not None:
        l, t, r, b = REGION_BOXES[region]
        m[int(t * 256):int(b * 256), int(l * 256):int(r * 256)] = True
    return m


def save_grid(images, row_labels, col_labels, title, path):
    rows, cols = images.shape[:2]
    pad_top, pad_left, size = 46, 110, 256
    canvas = Image.new('RGB', (pad_left + cols * size, pad_top + rows * size), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 4), title, fill='black')
    for c, label in enumerate(col_labels):
        draw.text((pad_left + c * size + 6, 24), label, fill='black')
    for r in range(rows):
        draw.text((6, pad_top + r * size + size // 2), row_labels[r], fill='black')
        for c in range(cols):
            canvas.paste(Image.fromarray(images[r, c]), (pad_left + c * size, pad_top + r * size))
    canvas.save(path)


# ----------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    print('Loading TRAIN and VAL caches only (TEST is never opened).')
    tb, ta, ty, tids = load_split('train')
    vb, va, vy, vids = load_split('val')
    D_tr = (ta - tb).reshape(len(tb), -1)
    D_va = (va - vb).reshape(len(vb), -1)

    # Exclude validation pairs whose before photo also appears in training (duplicate photos).
    train_keys = {hash(r.numpy().tobytes()) for r in tb.reshape(len(tb), -1)}
    keep = np.array([hash(r.numpy().tobytes()) not in train_keys for r in vb.reshape(len(vb), -1)])
    print(f'Train pairs {len(tb)} | validation pairs {len(vb)}, '
          f'{int((~keep).sum())} excluded as duplicate photos of training faces')

    # ---- 1. fit on all training pairs
    b, d = fit(D_tr, ty)

    # ---- 2. split-half reliability (cosine per operation and layer)
    cos = np.zeros((NUM_OPS, NUM_LAYERS))
    cos_all = np.zeros(NUM_OPS)
    for _ in range(N_SPLITS):
        perm = rng.permutation(len(tb))
        h1, h2 = perm[: len(perm) // 2], perm[len(perm) // 2:]
        _, d1 = fit(D_tr[h1], ty[h1])
        _, d2 = fit(D_tr[h2], ty[h2])
        cos += F.cosine_similarity(per_layer(d1), per_layer(d2), dim=-1).numpy()
        cos_all += F.cosine_similarity(d1, d2, dim=-1).numpy()
    cos /= N_SPLITS
    cos_all /= N_SPLITS

    # ---- 3. validation gain per operation and layer (validation faces with only that operation)
    yv, Dv = vy[keep], D_va[keep]
    resid_shared = per_layer(Dv - b).pow(2).mean(-1)                  # (N, 18)
    resid_full = per_layer(Dv - b - yv @ d).pow(2).mean(-1)           # (N, 18)
    gain = np.full((NUM_OPS, NUM_LAYERS), np.nan)
    n_single = np.zeros(NUM_OPS, dtype=int)
    for k in range(NUM_OPS):
        rows = (yv[:, k] == 1) & (yv.sum(1) == 1)
        n_single[k] = int(rows.sum())
        if rows.any():
            gain[k] = (100 * (resid_shared[rows] - resid_full[rows]).mean(0)
                       / resid_shared[rows].mean(0)).numpy()

    # ---- 4. layer selection
    allowed = np.zeros(NUM_LAYERS, dtype=bool)
    allowed[ALLOWED_LAYERS] = True
    selected = (cos >= COS_THRESHOLD) & (np.nan_to_num(gain) > 0) & allowed[None, :]
    rms = per_layer(d).pow(2).mean(-1).sqrt().numpy()

    rows = []
    for k, op in enumerate(OP_NAMES):
        for l in range(NUM_LAYERS):
            rows.append({'operation': op, 'layer': l, 'split_half_cosine': cos[k, l],
                         'val_gain_percent': gain[k, l], 'direction_rms': rms[k, l],
                         'allowed': bool(allowed[l]), 'selected': bool(selected[k, l])})
    pd.DataFrame(rows).to_csv(OUT / 'layer_reliability.csv', index=False)

    print('\nSplit-half reliability (mean cosine; ~0 = noise, higher = repeatable effect)')
    table = pd.DataFrame({g: cos[:, list(r)].mean(1) for g, r in LAYER_GROUPS.items()}, index=OP_NAMES)
    table['whole direction'] = cos_all
    table['selected layers'] = [', '.join(map(str, np.where(selected[k])[0])) or 'none' for k in range(NUM_OPS)]
    table['val faces (single op)'] = n_single
    print(table.round(3).to_string())

    # ---- 5. validation latent MSE (same definition as Stages 1-3: mean over all elements)
    sel = layer_mask_tensor(selected)
    full_val = (va - vb).reshape(len(vb), -1)
    def mse(pred_delta, D):
        return float((D - pred_delta).pow(2).mean())
    shuffled = []
    for _ in range(20):
        p = torch.as_tensor(rng.permutation(len(yv)))
        shuffled.append(mse(b + yv[p] @ d, Dv))
    mse_table = {
        'identity, all validation pairs (should match 0.578901)': mse(torch.zeros(1), full_val),
        'identity (output = before)': mse(torch.zeros(1), Dv),
        'shared shift only (b)': mse(b, Dv),
        'full linear model (b + operations)': mse(b + yv @ d, Dv),
        'full linear model, shuffled labels': float(np.mean(shuffled)),
        'operations only (no b)': mse(yv @ d, Dv),
        'operations only, selected layers': mse(yv @ (d * sel), Dv),
    }
    pd.Series(mse_table).to_csv(OUT / 'validation_latent_mse.csv', header=['val_latent_mse'])
    print('\nValidation latent MSE (excluding duplicate photos):')
    for k, v in mse_table.items():
        print(f'  {k:58s} {v:.6f}')
    print('  For reference: ' + ', '.join(f'{k} {v}' for k, v in STAGE_MSE_REFERENCE.items()))
    print('  Note: the generation model uses "operations only, selected layers". It is NOT meant to '
          'reach low latent MSE, because it deliberately does not reproduce lighting/makeup changes.')

    torch.save({'b': b.float().reshape(NUM_LAYERS, 512), 'd': d.float().reshape(NUM_OPS, NUM_LAYERS, 512),
                'split_half_cosine': torch.tensor(cos), 'val_gain_percent': torch.tensor(gain),
                'selected_layers': torch.tensor(selected), 'allowed_layers': ALLOWED_LAYERS,
                'operation_names': OP_NAMES, 'train_dataset_indices': tids,
                'settings': {'ridge': RIDGE, 'n_splits': N_SPLITS, 'cos_threshold': COS_THRESHOLD},
                'latent_convention': 'raw pSp W+; add latent_avg once only for decoding'},
               OUT / 'directions.pt')
    (OUT / 'summary.json').write_text(json.dumps({
        'validation_latent_mse': mse_table,
        'whole_direction_split_half_cosine': dict(zip(OP_NAMES, cos_all.round(4).tolist())),
        'selected_layers': {op: np.where(selected[k])[0].tolist() for k, op in enumerate(OP_NAMES)},
        'excluded_duplicate_val_pairs': int((~keep).sum()),
        'test_cache_opened': False}, indent=2))

    # ---- 6. preview images
    if DEVICE.type != 'cuda':
        print('\nNo GPU: skipping preview images.')
        return
    print('\nDecoding preview images...')
    decoder, avg = load_decoder()
    (OUT / 'previews').mkdir(exist_ok=True)
    d3 = d.reshape(NUM_OPS, NUM_LAYERS, 512)
    cols = ['BEFORE photo', 'reconstruction', *LAYER_GROUPS.keys(), 'all 0-17 x2', 'selected layers',
            'real after (decoded)', 'AFTER photo']
    loc_rows = []
    before_paths = photo_paths('before', BEFORE_DIR)
    after_paths = photo_paths('after', AFTER_DIR)
    vb_k, va_k, vy_k, vids_k = vb[keep], va[keep], yv, vids[keep]
    for k, op in enumerate(OP_NAMES):
        cand = np.where(((vy_k[:, k] == 1) & (vy_k.sum(1) == 1)).numpy())[0]
        if len(cand) == 0:
            continue
        faces = np.sort(rng.choice(cand, size=min(PREVIEW_FACES, len(cand)), replace=False))
        latents = []
        for i in faces:
            w = vb_k[i]
            def edit(layers, strength=1.0):
                m = torch.zeros(NUM_LAYERS, 1, dtype=w.dtype)
                m[list(layers)] = 1
                return w + strength * d3[k] * m
            latents += [w, *[edit(r) for r in LAYER_GROUPS.values()], edit(range(18), 2.0),
                        edit(np.where(selected[k])[0]), va_k[i]]
        decoded = decode(decoder, avg, torch.stack(latents)).reshape(len(faces), len(cols) - 2, 256, 256, 3)
        imgs = np.stack([np.concatenate([load_photo(before_paths[vids_k[i]])[None], decoded[j],
                                         load_photo(after_paths[vids_k[i]])[None]])
                         for j, i in enumerate(faces)])
        save_grid(imgs, [f'row {vids_k[i]}' for i in faces], cols,
                  f'{op}: edit direction (strength 1 = average observed change); '
                  f'selected layers: {np.where(selected[k])[0].tolist()}',
                  OUT / 'previews' / f'{op.replace(" ", "_")}.png')

        # Where does each edit change pixels? decoded order per face:
        # 0 recon, 1 coarse, 2 middle, 3 fine, 4 all, 5 all x2, 6 selected, 7 real after (decoded)
        heat_cols = {'coarse 0-3': 1, 'middle 4-7': 2, 'fine 8-17': 3, 'all 0-17': 4,
                     'selected layers': 6, 'real after vs recon': 7}
        region = OP_REGION[op]
        mask = box_mask(region)
        heat_rows = []
        for j, i in enumerate(faces):
            recon = decoded[j, 0].astype(np.float32)
            row_imgs = [load_photo(before_paths[vids_k[i]]), decoded[j, 0]]
            for name, c in heat_cols.items():
                diff = np.abs(decoded[j, c].astype(np.float32) - recon).mean(-1)
                h = heatmap(diff)
                if region is not None:   # outline the operation's region in white
                    t, l = int(REGION_BOXES[region][1] * 256), int(REGION_BOXES[region][0] * 256)
                    b_, r_ = int(REGION_BOXES[region][3] * 256) - 1, int(REGION_BOXES[region][2] * 256) - 1
                    h[[t, b_], l:r_ + 1] = 255
                    h[t:b_ + 1, [l, r_]] = 255
                row_imgs.append(h)
                total = diff.sum()
                loc_rows.append({'operation': op, 'face_row': int(vids_k[i]), 'edit': name,
                                 'mean_abs_change': float(diff.mean()),
                                 'percent_change_inside_region': (100 * diff[mask].sum() / total)
                                 if (region is not None and total > 0) else np.nan,
                                 'region_area_percent': 100 * mask.mean() if region else np.nan})
            heat_rows.append(np.stack(row_imgs))
        save_grid(np.stack(heat_rows), [f'row {vids_k[i]}' for i in faces],
                  ['BEFORE photo', 'reconstruction', *[f'change: {n}' for n in heat_cols]],
                  f'{op}: WHERE pixels change vs reconstruction (black = none, yellow >= {HEAT_MAX}/255); '
                  f'white box = {region or "whole face"} region',
                  OUT / 'previews' / f'{op.replace(" ", "_")}_WHERE_CHANGED.png')
        print('  saved previews:', op)

    loc = pd.DataFrame(loc_rows)
    loc.to_csv(OUT / 'where_changed.csv', index=False)
    summary_loc = loc.groupby(['operation', 'edit'], sort=False).agg(
        change=('mean_abs_change', 'mean'), inside_region_pct=('percent_change_inside_region', 'mean'),
        region_area_pct=('region_area_percent', 'first')).reset_index()
    print('\nWhere the pixels change (averaged over preview faces).')
    print('If inside_region_pct is close to region_area_pct, the change is spread evenly over the image '
          '(NOT localized). Clearly higher = concentrated in the right region.')
    for edit in ('selected layers', 'all 0-17', 'real after vs recon'):
        part = summary_loc[summary_loc.edit == edit].set_index('operation')[
            ['change', 'inside_region_pct', 'region_area_pct']]
        print(f'\n  Edit: {edit}')
        print(part.round(2).to_string())
    print('\nDone. Outputs:', OUT)


if __name__ == '__main__':
    main()