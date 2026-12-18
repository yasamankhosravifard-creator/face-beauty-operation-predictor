"""Mapper v4, step 2: generate after faces from the operation directions and evaluate them.
Right-click -> Run. Settings are in the SETTINGS block below.

Method (no training; uses final_try/mapper_v4/step1/directions.pt, fitted on TRAIN pairs only)
  W_edit = W_before + STRENGTH * sum_k y_k * d_k     (only on each operation's chosen layers)
  The shared "after photo" shift b (lighting, makeup) is NOT applied.
  Two layer rules are compared:
    selected : the layers chosen statistically in step 1
    anatomy  : middle layers 4-7 for every operation, plus coarse layers 0-3 only where the
               step-1 split-half reliability of the coarse layers is >= COARSE_RELIABILITY
               (training data only; in practice face slimming and lip filler). Fine layers
               8-17 are never used: step 1 showed they carry colour/lighting, not anatomy.
  Each can also be blended into the reconstruction only inside the operation's facial region
  ("+ mask"), using a soft mask built from dlib's 68 facial landmarks.

Compared against: no change (reconstruction) and the Stage 2 operation-gated mapper, plus the
ablation "Stage 2 + mask" (Stage 2 output blended in only inside the same region masks).
Evaluated on VALIDATION pairs (duplicates of training photos excluded) with true labels:
  * change inside vs outside the operation region (localization)
  * inside the region, does the result move toward the decoded real after face?
  * identity: ArcFace (IR-SE50) cosine similarity to the reconstruction
  * anatomy: landmark measurements (lip height, nose width, lower-face width, chin height,
    eye opening, brow height) - does the edit change them in the same direction as the real
    after faces do on average?
  * label control: apply each operation alone to the same faces and measure where the change lands
Figures: per-operation examples, and one face with each operation applied separately.

The TEST cache is opened only when EVALUATE_TEST = True (do that once, at the very end, after
choosing FINAL_VARIANT on validation). Outputs: final_try/mapper_v4/step2/
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter
from torch import nn

# ===================================== SETTINGS =====================================
STRENGTH = 1.0                 # 1 = the average change observed in the training pairs
ILLUSTRATION_STRENGTH = 3.0    # only for the illustration columns in the figures (clearly labelled)
FINAL_VARIANT = 'v4 anatomy + mask'   # used for figures and for the test run; pick on validation
EVALUATE_TEST = True          # True only once, at the very end
FIGURES_ONLY = True           # True = skip the (5-minute) evaluation and only redraw the validation figures
MAX_FACES = None               # e.g. 40 for a quick trial run; None = all validation faces
N_CONTROL_FACES = 40           # faces for the label-control experiment (validation only)
FIGURE_FACES_PER_OP = 2
DECODE_BATCH = 4               # lower if the GPU runs out of memory
MASK_GROW = 5                  # pixels (at 256x256) added around each landmark region
MASK_FEATHER = 5               # softness of the mask edge, pixels
COARSE_RELIABILITY = 0.25      # coarse layers 0-3 are added for an operation above this split-half cosine
SEED = 0
# =====================================================================================

REPO = Path('/home/system3/yasi/psp project/psp modified/pixel2style2pixel-master')
V4 = REPO / 'final_try/mapper_v4'
DIRECTIONS = V4 / 'step1/directions.pt'
OUT = V4 / 'step2'
CACHE_DIR = REPO / 'training/training_mapper/12 different ops/fresh_paired_wplus_2256_v1'
STAGE2_CKPT = REPO / 'training/training_mapper/12 different ops/mapper_stage2_operation_gated/best_mapper.pt'
PSP_CKPT = REPO / 'pretrained_models/psp_ffhq_encode.pt'
IRSE_CKPT = REPO / 'pretrained_models/model_ir_se50.pth'
DATA_DIR = Path('/home/system3/yasi/dataset 2256 RGB')
EXCEL_FILE = DATA_DIR / 'face.xlsx'
BEFORE_DIR = DATA_DIR / 'before_RGB_crops'
AFTER_DIR = DATA_DIR / 'after_RGB_crops'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

OP_NAMES = ['rejuvenation', 'forehead botox', 'smile line botox', 'jaw reshaping',
            'cheek filler', 'blepharoplasty', 'rhinoplasty', 'face lift',
            'chin filler', 'face slimming', 'lip filler', 'under eye filler']
NUM_OPS, NUM_LAYERS = 12, 18
ANATOMY_LAYERS = {}   # filled in main() from the step-1 reliability (see the anatomy rule above)
OP_REGIONS = {'rejuvenation': ['whole_face'], 'forehead botox': ['forehead'],
              'smile line botox': ['smile_lines'], 'jaw reshaping': ['jaw'], 'cheek filler': ['cheeks'],
              'blepharoplasty': ['upper_eyes'], 'rhinoplasty': ['nose'], 'face lift': ['face_outline'],
              'chin filler': ['chin'], 'face slimming': ['face_outline'], 'lip filler': ['lips'],
              'under eye filler': ['under_eyes']}
VARIANTS = {  # name -> (layer rule, masked)
    'v4 selected layers': ('selected', False), 'v4 selected + mask': ('selected', True),
    'v4 anatomy layers': ('anatomy', False), 'v4 anatomy + mask': ('anatomy', True)}
GEOMETRY_NAME = {'lip filler': 'lip height', 'rhinoplasty': 'nose width',
                 'face slimming': 'lower-face width', 'jaw reshaping': 'lower-face width',
                 'face lift': 'lower-face width', 'chin filler': 'chin height',
                 'blepharoplasty': 'eye opening', 'forehead botox': 'brow height'}


# ----------------------------------------------------------------------------- loading
def trusted_load(path):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    return torch.load(path, map_location='cpu', weights_only=False)


def load_split(name):
    data = trusted_load(CACHE_DIR / f'paired_wplus_{name}.pt')
    wb, wa, y = [data[k].detach().float().cpu() for k in ('w_before', 'w_after', 'labels')]
    return wb, wa, y, np.asarray(data['dataset_indices'], dtype=np.int64)


def keys_of(w):
    return [hash(r.numpy().tobytes()) for r in w.reshape(len(w), -1)]


class OperationGatedMapper(nn.Module):
    """Exact Stage 2 architecture (from the Stage 3 script)."""
    def __init__(self, hidden=256, style_embed=32, context_dim=128, head_hidden=128):
        super().__init__()
        self.style_positions = nn.Embedding(18, style_embed)
        self.context_net = nn.Sequential(nn.Linear(512, context_dim), nn.GELU())
        self.shared = nn.Sequential(nn.Linear(512 + style_embed + context_dim, hidden),
                                    nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(hidden, head_hidden), nn.GELU(),
                                                  nn.Linear(head_hidden, 512)) for _ in range(NUM_OPS)])

    def forward(self, w_norm, operations):
        b = w_norm.shape[0]
        pos = self.style_positions(torch.arange(18, device=w_norm.device)).unsqueeze(0).expand(b, -1, -1)
        context = self.context_net(w_norm.mean(dim=1)).unsqueeze(1).expand(-1, 18, -1)
        features = self.shared(torch.cat([w_norm, pos, context], dim=-1))
        delta = torch.zeros_like(w_norm)
        for k, head in enumerate(self.heads):
            delta = delta + operations[:, k, None, None] * head(features)
        return delta


@torch.no_grad()
def stage2_after(wb, y):
    if not STAGE2_CKPT.is_file():
        print('Stage 2 checkpoint not found; Stage 2 is left out of the comparison:', STAGE2_CKPT)
        return None
    saved = trusted_load(STAGE2_CKPT)
    model = OperationGatedMapper(**saved['model_config']).to(DEVICE)
    model.load_state_dict(saved['model'], strict=True)
    model.eval()
    mean, scale = saved['mean'].float().to(DEVICE), saved['scale'].float().to(DEVICE)
    out = []
    for s in range(0, len(wb), 64):
        b, yy = wb[s:s + 64].to(DEVICE), y[s:s + 64].to(DEVICE)
        out.append((b + model((b - mean) / scale, yy) * scale).cpu())
    return torch.cat(out)


def load_decoder():
    """Same decoder loading as the Stage 3 script; latent_avg is added once in decode()."""
    sys.path.insert(0, str(REPO))
    from models.stylegan2.model import Generator
    ckpt = trusted_load(PSP_CKPT)
    decoder = Generator(1024, 512, 8).to(DEVICE)
    source = ckpt.get('state_dict', ckpt)
    decoder.load_state_dict({k[len('decoder.'):]: v for k, v in source.items() if k.startswith('decoder.')},
                            strict=True)
    decoder.eval().requires_grad_(False)
    avg = ckpt['latent_avg'].detach().float()
    avg = avg.reshape(1, 1, 512) if avg.ndim == 1 else avg.reshape(1, -1, 512)
    return decoder, avg.expand(1, NUM_LAYERS, 512).contiguous().to(DEVICE)


@torch.no_grad()
def decode(decoder, avg, w_raw):
    out = []
    for s in range(0, len(w_raw), DECODE_BATCH):
        img, _ = decoder([w_raw[s:s + DECODE_BATCH].float().to(DEVICE) + avg],
                         input_is_latent=True, randomize_noise=False)
        img = F.interpolate(img.clamp(-1, 1), size=(256, 256), mode='area')
        out.append(((img + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def load_identity_model():
    if not IRSE_CKPT.is_file():
        print('model_ir_se50.pth not found; identity similarity is skipped.')
        return None
    try:
        from models.encoders.model_irse import Backbone
        net = Backbone(input_size=112, num_layers=50, drop_ratio=0.6, mode='ir_se')
        net.load_state_dict(trusted_load(IRSE_CKPT))
        return net.to(DEVICE).eval().requires_grad_(False)
    except Exception as exc:  # identity is optional; never stop the evaluation for it
        print('Could not load the identity model, skipping identity similarity:', exc)
        return None


@torch.no_grad()
def embed(net, imgs):
    """uint8 (B, 256, 256, 3) -> L2-normalized ArcFace embeddings (same crop as pSp's IDLoss)."""
    x = torch.as_tensor(imgs).permute(0, 3, 1, 2).float().to(DEVICE) / 127.5 - 1
    x = F.adaptive_avg_pool2d(x[:, :, 35:223, 32:220], (112, 112))
    return net(x).cpu()


# ----------------------------------------------------------------------------- landmarks & masks
_DLIB = None


def dlib_models():
    global _DLIB
    if _DLIB is None:
        import dlib
        path = None
        try:
            sys.path.insert(0, str(REPO))
            from configs.paths_config import model_paths
            path = Path(model_paths['shape_predictor'])
            if not path.is_absolute():
                path = REPO / path
        except Exception:
            pass
        if path is None or not path.is_file():
            found = list((REPO / 'pretrained_models').glob('shape_predictor_68_face_landmarks*.dat'))
            found = found or list(REPO.rglob('shape_predictor_68_face_landmarks*.dat'))
            if not found:
                raise FileNotFoundError('shape_predictor_68_face_landmarks.dat not found in the repository')
            path = found[0]
        _DLIB = (dlib.get_frontal_face_detector(), dlib.shape_predictor(str(path)))
    return _DLIB


def landmarks(img, rect=None):
    detector, predictor = dlib_models()
    img = np.ascontiguousarray(img)
    if rect is None:
        dets = detector(img, 1)
        if len(dets) == 0:
            return None, None
        rect = max(dets, key=lambda r: r.width() * r.height())
    shape = predictor(img, rect)
    return np.array([[p.x, p.y] for p in shape.parts()], dtype=np.float64), rect


def convex_hull(points):
    pts = sorted(set(map(tuple, np.asarray(points, dtype=np.float64).round(2))))
    if len(pts) < 3:
        return pts
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def region_polygons(lm):
    n = np.linalg.norm
    c, h = lm[30], n(lm[8] - lm[27])
    iod, up = n(lm[45] - lm[36]), np.array([0.0, -1.0])
    toward = lambda p, q, t: p + t * (q - p)
    scale = lambda pts, s: c + s * (pts - c)
    def band(pts, outer, inner):
        return [np.vstack([scale(pts[i:i + 3], outer), scale(pts[i:i + 3], inner)])
                for i in range(0, len(pts) - 2, 2)]
    ew_l, ew_r = n(lm[39] - lm[36]), n(lm[45] - lm[42])
    low_l, low_r = lm[[36, 41, 40, 39]], lm[[42, 47, 46, 45]]
    return {
        'lips': [lm[48:60]],
        'nose': [np.vstack([lm[27:36], lm[31] + [-0.08 * iod, 0], lm[35] + [0.08 * iod, 0]])],
        'upper_eyes': [np.vstack([lm[17:22], lm[36:42]]), np.vstack([lm[22:27], lm[42:48]])],
        'under_eyes': [np.vstack([low_l, low_l + [0, 0.7 * ew_l]]), np.vstack([low_r, low_r + [0, 0.7 * ew_r]])],
        'forehead': [np.vstack([lm[17:27], lm[17:27] + up * 0.45 * h])],
        'smile_lines': [np.vstack([lm[31], lm[48], toward(lm[31], lm[2], .5), toward(lm[48], lm[4], .5)]),
                        np.vstack([lm[35], lm[54], toward(lm[35], lm[14], .5), toward(lm[54], lm[12], .5)])],
        'cheeks': [np.vstack([lm[[1, 2, 3, 4]], lm[31], lm[[41, 36]]]),
                   np.vstack([lm[[15, 14, 13, 12]], lm[35], lm[[46, 45]]])],
        'chin': [np.vstack([lm[5:12], lm[57], scale(lm[6:11], 1.08)])],
        'jaw': band(lm[2:15], 1.10, 0.80),
        'face_outline': band(lm[0:17], 1.12, 0.82),
        'whole_face': [np.vstack([lm, lm[17:27] + up * 0.45 * h])],
    }


def polygon_mask(polys):
    img = Image.new('L', (256, 256), 0)
    draw = ImageDraw.Draw(img)
    for p in polys:
        hull = convex_hull(p)
        if len(hull) >= 3:
            draw.polygon(hull, fill=255)
    if MASK_GROW > 0:
        img = img.filter(ImageFilter.MaxFilter(2 * int(MASK_GROW) + 1))
    if MASK_FEATHER > 0:
        img = img.filter(ImageFilter.GaussianBlur(MASK_FEATHER))
    return np.asarray(img, dtype=np.float32) / 255


def op_masks(lm):
    """Soft (256, 256) mask per operation. Falls back to a central face box without landmarks."""
    if lm is None:
        box = np.zeros((256, 256), np.float32)
        box[int(.12 * 256):int(.91 * 256), int(.13 * 256):int(.87 * 256)] = 1
        return {op: box for op in OP_NAMES}
    polys = region_polygons(lm)
    cache = {}
    masks = {}
    for op in OP_NAMES:
        key = tuple(OP_REGIONS[op])
        if key not in cache:
            cache[key] = polygon_mask([p for r in key for p in polys[r]])
        masks[op] = cache[key]
    return masks


def geometry(op, lm):
    if lm is None or op not in GEOMETRY_NAME:
        return np.nan
    d = lambda a, b: float(np.linalg.norm(lm[a] - lm[b]))
    iod = d(36, 45)
    if op == 'lip filler':
        v = d(51, 57)
    elif op == 'rhinoplasty':
        v = d(31, 35)
    elif op in ('face slimming', 'jaw reshaping', 'face lift'):
        v = d(4, 12)
    elif op == 'chin filler':
        v = d(57, 8)
    elif op == 'blepharoplasty':
        v = np.mean([d(37, 41), d(38, 40), d(43, 47), d(44, 46)])
    else:  # forehead botox
        v = np.mean([d(19, 37), d(24, 44)])
    return v / iod


# ----------------------------------------------------------------------------- images
def photo_paths(column, folder):
    frame = pd.read_excel(EXCEL_FILE).reset_index(drop=True)
    by_stem = {p.stem.casefold(): p for p in folder.iterdir() if p.is_file()}
    return [by_stem.get(Path(str(n).strip()).stem.casefold()) for n in frame[column]]


def load_photo(path):
    if path is None:
        return np.full((256, 256, 3), 200, dtype=np.uint8)
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((256, 256), Image.LANCZOS))


def blend(edit, recon, mask):
    m = mask[..., None]
    return np.clip(m * edit.astype(np.float32) + (1 - m) * recon.astype(np.float32), 0, 255).round().astype(np.uint8)


def save_grid(images, row_labels, col_labels, title, path):
    rows, cols = len(images), len(images[0])
    pad_top, pad_left, size = 46, 110, 256
    canvas = Image.new('RGB', (pad_left + cols * size, pad_top + rows * size), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 4), title, fill='black')
    for c, label in enumerate(col_labels):
        draw.text((pad_left + c * size + 6, 24), label, fill='black')
    for r in range(rows):
        draw.text((6, pad_top + r * size + size // 2), row_labels[r], fill='black')
        for c in range(cols):
            canvas.paste(Image.fromarray(images[r][c]), (pad_left + c * size, pad_top + r * size))
    canvas.save(path)


# ----------------------------------------------------------------------------- edits
def layer_masked_directions(dirs):
    d = dirs['d'].float()                                  # (12, 18, 512)
    sel = dirs['selected_layers'].bool()                   # (12, 18)
    anat = torch.zeros(NUM_OPS, NUM_LAYERS, dtype=torch.bool)
    for k, op in enumerate(OP_NAMES):
        anat[k, list(ANATOMY_LAYERS[op])] = True
    return {'selected': d * sel[..., None], 'anatomy': d * anat[..., None]}


def edit_latents(wb, y, d_rule, strength):
    return wb + strength * torch.einsum('bk,kld->bld', y, d_rule)


# ----------------------------------------------------------------------------- evaluation
def evaluate(split, wb, wa, y, ids, keep, out_dir, decoder, avg, dirs_by_rule, id_net, paths):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_idx = np.where(keep & (y.sum(1) > 0).numpy())[0]
    if MAX_FACES:
        rows_idx = rows_idx[:MAX_FACES]
    print(f'\n[{split}] evaluating {len(rows_idx)} faces with at least one operation '
          f'({int((~keep).sum())} duplicate photos of earlier splits excluded)')
    s2 = stage2_after(wb[rows_idx], y[rows_idx])
    region_rows, geo_rows, failed = [], [], 0
    t0 = time.time()
    for s in range(0, len(rows_idx), DECODE_BATCH):
        idx = rows_idx[s:s + DECODE_BATCH]
        b, a, yy = wb[idx], wa[idx], y[idx]
        lat = {'no change': b, 'real after (decoded)': a,
               'v4 selected layers': edit_latents(b, yy, dirs_by_rule['selected'], STRENGTH),
               'v4 anatomy layers': edit_latents(b, yy, dirs_by_rule['anatomy'], STRENGTH)}
        if s2 is not None:
            lat['Stage 2'] = s2[s:s + DECODE_BATCH]
        imgs = {name: decode(decoder, avg, w) for name, w in lat.items()}
        for j, i in enumerate(idx):
            recon, after = imgs['no change'][j], imgs['real after (decoded)'][j]
            lm, rect = landmarks(recon)
            failed += lm is None
            masks = op_masks(lm)
            active = [OP_NAMES[k] for k in range(NUM_OPS) if yy[j, k] == 1]
            M = np.max([masks[op] for op in active], axis=0)
            hard = M > 0.5
            out = {name: imgs[name][j] for name in imgs if name != 'no change'}
            out['v4 selected + mask'] = blend(out['v4 selected layers'], recon, M)
            out['v4 anatomy + mask'] = blend(out['v4 anatomy layers'], recon, M)
            if 'Stage 2' in out:   # ablation: is the mask alone enough to fix Stage 2?
                out['Stage 2 + mask'] = blend(out['Stage 2'], recon, M)
            dist_after = np.abs(recon.astype(np.float32) - after.astype(np.float32)).mean(-1)
            names = list(out)
            emb = None
            if id_net is not None:
                emb = embed(id_net, np.stack([recon] + [out[n] for n in names]))
            for v, name in enumerate(names):
                diff = np.abs(out[name].astype(np.float32) - recon.astype(np.float32)).mean(-1)
                to_after = np.abs(out[name].astype(np.float32) - after.astype(np.float32)).mean(-1)
                total = diff.sum()
                region_rows.append({
                    'dataset_row': int(ids[i]), 'variant': name, 'operations': '; '.join(active),
                    'n_ops': len(active), 'change_inside': float(diff[hard].mean()) if hard.any() else np.nan,
                    'change_outside': float(diff[~hard].mean()),
                    'percent_change_inside': float(100 * diff[hard].sum() / total) if total > 0 else np.nan,
                    'region_percent_of_image': float(100 * hard.mean()),
                    'moved_toward_real_after_inside': float((dist_after - to_after)[hard].mean()) if hard.any() else np.nan,
                    'identity_cosine_to_recon': float((emb[0] * emb[v + 1]).sum()) if emb is not None else np.nan})
            geo_ops = [op for op in active if op in GEOMETRY_NAME]
            if geo_ops and lm is not None:
                lm_after, _ = landmarks(after, rect)
                lm_out = {name: landmarks(out[name], rect)[0] for name in names if name != 'real after (decoded)'}
                for op in geo_ops:
                    g0, ga = geometry(op, lm), geometry(op, lm_after)
                    for name, l in lm_out.items():
                        geo_rows.append({'dataset_row': int(ids[i]), 'operation': op,
                                         'measure': GEOMETRY_NAME[op], 'variant': name,
                                         'change': geometry(op, l) - g0, 'real_after_change': ga - g0})
        done = min(s + DECODE_BATCH, len(rows_idx))
        if done % 40 < DECODE_BATCH or done == len(rows_idx):
            print(f'  {done}/{len(rows_idx)} faces ({time.time() - t0:.0f}s)')
    if failed:
        print(f'  Landmarks not found on {failed} faces; a central face box was used as their mask.')

    reg = pd.DataFrame(region_rows)
    reg.to_csv(out_dir / 'per_face_region_metrics.csv', index=False)
    order = ['real after (decoded)', 'Stage 2', 'Stage 2 + mask', 'v4 selected layers', 'v4 selected + mask',
             'v4 anatomy layers', 'v4 anatomy + mask']
    summary = reg.groupby('variant').agg(
        change_inside=('change_inside', 'mean'), change_outside=('change_outside', 'mean'),
        percent_change_inside=('percent_change_inside', 'mean'),
        region_percent_of_image=('region_percent_of_image', 'mean'),
        moved_toward_real_after_inside=('moved_toward_real_after_inside', 'mean'),
        identity_cosine_to_recon=('identity_cosine_to_recon', 'mean'))
    summary = summary.reindex([o for o in order if o in summary.index])
    summary.to_csv(out_dir / 'summary_region_identity.csv')
    print('\nRegion and identity metrics (pixel values 0-255; averaged over faces):')
    print('  change_inside / change_outside: how much the image changes inside / outside the operation region')
    print('  percent_change_inside vs region_percent_of_image: higher than the region size = localized')
    print('  moved_toward_real_after_inside: > 0 means closer to the real after face than the reconstruction is')
    print('  identity_cosine_to_recon: 1 = same identity as the reconstruction')
    print(summary.round(3).to_string())

    if geo_rows:
        geo = pd.DataFrame(geo_rows)
        geo.to_csv(out_dir / 'per_face_landmark_changes.csv', index=False)
        real = geo.groupby(['operation', 'measure', 'dataset_row'])['real_after_change'].first() \
                  .groupby(['operation', 'measure']).agg(['mean', 'count'])
        table = geo.pivot_table(index=['operation', 'measure'], columns='variant', values='change', aggfunc='mean')
        table.insert(0, 'real after (mean)', real['mean'])
        table.insert(1, 'faces', real['count'])
        table.to_csv(out_dir / 'summary_landmark_changes.csv')
        print('\nLandmark measurements: mean change relative to the reconstruction (units: fraction of the '
              'distance between the outer eye corners). Same sign as "real after" = right direction.')
        print(table.round(4).to_string())
    return summary


def label_control(wb, ids, keep, out_dir, decoder, avg, dirs_by_rule, rule):
    """Apply each operation ALONE (no mask) and measure where the image changes."""
    rng = np.random.default_rng(SEED)
    faces = rng.choice(np.where(keep)[0], size=min(N_CONTROL_FACES, int(keep.sum())), replace=False)
    region_names = [OP_REGIONS[op][0] for op in OP_NAMES]
    conc = np.zeros((NUM_OPS, NUM_OPS))
    n = 0
    print(f'\nLabel control: each operation applied alone ({rule} layers, no mask) on {len(faces)} faces...')
    for i in faces:
        single = torch.eye(NUM_OPS)
        lat = torch.cat([wb[i:i + 1], edit_latents(wb[i:i + 1].expand(NUM_OPS, -1, -1), single,
                                                   dirs_by_rule[rule], STRENGTH)])
        imgs = decode(decoder, avg, lat)
        lm, _ = landmarks(imgs[0])
        if lm is None:
            continue
        masks = op_masks(lm)
        for k in range(NUM_OPS):
            diff = np.abs(imgs[k + 1].astype(np.float32) - imgs[0].astype(np.float32)).mean(-1)
            mean_all = diff.mean() + 1e-8
            for r, op_r in enumerate(OP_NAMES):
                hard = masks[op_r] > 0.5
                conc[k, r] += diff[hard].mean() / mean_all if hard.any() else 0
        n += 1
    conc /= max(n, 1)
    df = pd.DataFrame(conc, index=OP_NAMES, columns=[f'{OP_NAMES[r]} region' for r in range(NUM_OPS)])
    df.to_csv(out_dir / 'label_control_concentration.csv')
    own = np.diag(conc)
    print('Concentration = mean change inside a region / mean change over the whole image '
          '(1 = no concentration). Own region should be the highest in each row.')
    print(pd.DataFrame({'own region': region_names, 'concentration in own region': own.round(2),
                        'rank of own region (1 = highest)': [int((conc[k] > conc[k, k]).sum() + 1)
                                                             for k in range(NUM_OPS)]},
                       index=OP_NAMES).to_string())
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 7.5))
        im = ax.imshow(conc, cmap='viridis')
        ax.set_xticks(range(NUM_OPS), [f'{r}' for r in region_names], rotation=60, ha='right', fontsize=8)
        ax.set_yticks(range(NUM_OPS), OP_NAMES, fontsize=8)
        ax.set_xlabel('measured region (region of the operation in that column order)')
        ax.set_ylabel('operation applied alone')
        for k in range(NUM_OPS):
            for r in range(NUM_OPS):
                ax.text(r, k, f'{conc[k, r]:.1f}', ha='center', va='center', fontsize=6, color='white')
        fig.colorbar(im, ax=ax, label='change concentration')
        ax.set_title(f'Where each operation changes the face ({rule} layers, strength {STRENGTH}, no mask)')
        fig.tight_layout()
        fig.savefig(out_dir / 'label_control_concentration.png', dpi=130)
        plt.close(fig)
    except Exception as exc:
        print('Could not draw the label-control figure:', exc)


def figures(split, wb, wa, y, ids, keep, out_dir, decoder, avg, dirs_by_rule, paths):
    rule, masked = VARIANTS[FINAL_VARIANT]
    rng = np.random.default_rng(SEED)
    fig_dir = out_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    before_paths, after_paths = paths
    s2_all = None
    cols = ['BEFORE photo', 'reconstruction', 'Stage 2', 'Stage 2 + mask', f'{FINAL_VARIANT} (strength {STRENGTH:g})',
            f'ILLUSTRATION x{ILLUSTRATION_STRENGTH:g}', 'real after (decoded)', 'AFTER photo']
    for k, op in enumerate(OP_NAMES):
        cand = np.where(keep & ((y[:, k] == 1) & (y.sum(1) == 1)).numpy())[0]
        if len(cand) == 0:
            continue
        faces = np.sort(rng.choice(cand, size=min(FIGURE_FACES_PER_OP, len(cand)), replace=False))
        s2 = stage2_after(wb[faces], y[faces]) if STAGE2_CKPT.is_file() else wb[faces]
        lat = torch.cat([wb[faces], s2, edit_latents(wb[faces], y[faces], dirs_by_rule[rule], STRENGTH),
                         edit_latents(wb[faces], y[faces], dirs_by_rule[rule], ILLUSTRATION_STRENGTH), wa[faces]])
        imgs = decode(decoder, avg, lat).reshape(5, len(faces), 256, 256, 3)
        grid = []
        for j, i in enumerate(faces):
            recon = imgs[0, j]
            e1, e3 = imgs[2, j], imgs[3, j]
            M = op_masks(landmarks(recon)[0])[op]
            if masked:
                e1, e3 = blend(e1, recon, M), blend(e3, recon, M)
            grid.append([load_photo(before_paths[ids[i]]), recon, imgs[1, j], blend(imgs[1, j], recon, M),
                         e1, e3, imgs[4, j], load_photo(after_paths[ids[i]])])
        save_grid(grid, [f'row {ids[i]}' for i in faces], cols,
                  f'{split}: {op} | strength {STRENGTH:g} = average observed change; '
                  f'x{ILLUSTRATION_STRENGTH:g} column is an exaggerated ILLUSTRATION of the same direction',
                  fig_dir / f'{op.replace(" ", "_")}.png')
    # One face, every operation applied separately (illustration strength, final variant)
    faces = rng.choice(np.where(keep.copy())[0], size=min(3, int(keep.sum())), replace=False)
    grid = []
    for i in faces:
        lat = torch.cat([wb[i:i + 1], edit_latents(wb[i:i + 1].expand(NUM_OPS, -1, -1), torch.eye(NUM_OPS),
                                                   dirs_by_rule[rule], ILLUSTRATION_STRENGTH)])
        imgs = decode(decoder, avg, lat)
        masks = op_masks(landmarks(imgs[0])[0])
        row = [load_photo(before_paths[ids[i]]), imgs[0]]
        row += [blend(imgs[k + 1], imgs[0], masks[op]) if masked else imgs[k + 1] for k, op in enumerate(OP_NAMES)]
        grid.append(row)
    save_grid(grid, [f'row {ids[i]}' for i in faces], ['BEFORE photo', 'reconstruction', *OP_NAMES],
              f'{split}: each operation applied alone, {FINAL_VARIANT}, ILLUSTRATION strength x{ILLUSTRATION_STRENGTH:g}',
              fig_dir / 'each_operation_separately.png')
    print('Figures saved in', fig_dir)


# ----------------------------------------------------------------------------- main
def main():
    if DEVICE.type != 'cuda':
        raise RuntimeError('A CUDA GPU is needed to decode StyleGAN2 images.')
    if FINAL_VARIANT not in VARIANTS:
        raise ValueError(f'FINAL_VARIANT must be one of {list(VARIANTS)}')
    OUT.mkdir(parents=True, exist_ok=True)
    dirs = trusted_load(DIRECTIONS)
    if list(dirs['operation_names']) != OP_NAMES:
        raise ValueError('Operation order in directions.pt differs')
    coarse_cos = dirs['split_half_cosine'].numpy()[:, 0:4].mean(1)
    for k, op in enumerate(OP_NAMES):
        ANATOMY_LAYERS[op] = list(range(0, 8)) if coarse_cos[k] >= COARSE_RELIABILITY else list(range(4, 8))
    dirs_by_rule = layer_masked_directions(dirs)
    print('Layers per operation:')
    for k, op in enumerate(OP_NAMES):
        print(f'  {op:17s} selected {np.where(dirs["selected_layers"][k].numpy())[0].tolist()} | '
              f'anatomy {list(ANATOMY_LAYERS[op])}')
    decoder, avg = load_decoder()
    id_net = load_identity_model()
    paths = (photo_paths('before', BEFORE_DIR), photo_paths('after', AFTER_DIR))

    tb, _, _, tids = load_split('train')
    if not np.array_equal(np.sort(tids), np.sort(np.asarray(dirs['train_dataset_indices']))):
        raise ValueError('directions.pt was fitted on a different training set')
    train_keys = set(keys_of(tb))

    if not EVALUATE_TEST:
        print('VALIDATION run (the TEST cache is not opened).')
        vb, va, vy, vids = load_split('val')
        keep = np.array([k not in train_keys for k in keys_of(vb)])
        out_dir = OUT / 'validation'
        if not FIGURES_ONLY:
            evaluate('validation', vb, va, vy, vids, keep, out_dir, decoder, avg, dirs_by_rule, id_net, paths)
            label_control(vb, vids, keep, out_dir, decoder, avg, dirs_by_rule, VARIANTS[FINAL_VARIANT][0])
        figures('validation', vb, va, vy, vids, keep, out_dir, decoder, avg, dirs_by_rule, paths)
        print('\nDone. Choose FINAL_VARIANT from these validation results; the test set is still untouched.')
        return

    marker = OUT / 'test' / 'TEST_ALREADY_EVALUATED.json'
    if marker.exists():
        raise SystemExit(f'The test set was already evaluated ({marker}). Delete that file only if you really '
                         'mean to evaluate again, and say so in the thesis.')
    print(f'TEST run with FINAL_VARIANT = {FINAL_VARIANT}')
    vb = load_split('val')[0]
    seen = train_keys | set(keys_of(vb))
    sb, sa, sy, sids = load_split('test')
    keep = np.array([k not in seen for k in keys_of(sb)])
    out_dir = OUT / 'test'
    summary = evaluate('test', sb, sa, sy, sids, keep, out_dir, decoder, avg, dirs_by_rule, id_net, paths)
    figures('test', sb, sa, sy, sids, keep, out_dir, decoder, avg, dirs_by_rule, paths)
    marker.write_text(json.dumps({'time': time.ctime(), 'final_variant': FINAL_VARIANT,
                                  'strength': STRENGTH,
                                  'summary': summary.round(4).reset_index().to_dict('records')}, indent=2))


if __name__ == '__main__':
    main()