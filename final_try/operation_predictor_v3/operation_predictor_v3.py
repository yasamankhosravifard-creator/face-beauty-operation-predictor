"""Operation predictor v3 (builds on v2; v2 file and outputs are left untouched).

What v2 showed (5-fold CV on train+val, faces never seen by the model):
  * out-of-fold mAP 0.504; on the original 338 validation rows 0.540 (old run: 0.602).
  * The old 0.602 was measured on the SAME faces used for early stopping. In v2 the AP on the
    early-stopping faces averaged 0.571 against 0.504 on unseen faces, so most of the gap is
    measurement optimism in the old number, not a worse model. v3 settles this directly.
  * About 20 pairs of rows share an identical before photo (same labels), which can leak
    between training and evaluation faces.
  * Logistic regression on the same features (0.487) nearly matches one network (0.468).

Changes in v3:
  1. --legacy: the OLD setup (stretched 224x224 crops, DINOv2 CLS only, no flip, no EMA) inside
     the SAME cross-validation protocol, so old vs new is a fair, like-for-like comparison.
  2. Rows with identical before photos are kept in the same fold (no leakage across folds),
     detected automatically from identical pSp/DINOv2 features. The Excel file is not changed.
  3. Network + logistic regression blend (probability average) is reported; the better of
     network / blend on out-of-fold mAP becomes the final model used for the test set.
  4. --epochs-from RUN: instead of early stopping on a small inner split, train on ALL of each
     fold's training faces (+17% data) for a fixed number of epochs per operation, taken as the
     median best epoch from an earlier run's runs.csv.

Typical sequence (features are cached, so only training time is spent):
    python train_operation_predictor_v3.py --legacy --out v3_legacy
    python train_operation_predictor_v3.py --out v3_main
    python train_operation_predictor_v3.py --epochs-from v3_main --out v3_fixed_epochs
Compare the "oof_mAP_*" lines of the three summary.json files.

The test set is NOT touched by these runs. When everything is final, run once on the chosen run:
    python train_operation_predictor_v3.py --out <chosen run> --evaluate-test
That mode refuses to run a second time unless --force is given.

Save this file in final_try/ and run it from there. Everything it creates is written inside
final_try/. Split, pSp and DINOv2 feature caches from v2 are reused.
"""
import argparse
import copy
import hashlib
import json
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

# --- PATHS (same as existing experiments) ---
REPO = Path('/home/system3/yasi/psp project/psp modified/pixel2style2pixel-master')
BEFORE_DIR = Path('/home/system3/yasi/dataset 2256 RGB/before_RGB_crops')
EXCEL_FILE = Path('/home/system3/yasi/dataset 2256 RGB/face.xlsx')
BASELINE_DIR = REPO / 'test_ideas/psp_style_attention_12_binary_verified'
# Old split files, read only (first one found is used). Checked against EXPECTED_VAL_POSITIVES.
OLD_SPLIT_FILES = [BASELINE_DIR / 'split_indices.pt',
                   REPO / 'test_ideas/dinov2_cls_expanded_verified/split_indices.pt']
# Mapper caches (read only): used to recover the split if no split file exists, and to
# cross-check the freshly extracted pSp W+ codes against an independent extraction.
MAPPER_CACHE_DIR = REPO / 'training/training_mapper/12 different ops/fresh_paired_wplus_2256_v1'
# Validation positives per operation in the 0.602 triple-fusion run (same split).
EXPECTED_VAL_POSITIVES = {'rejuvenation': 32, 'forehead botox': 34, 'smile line botox': 31,
                          'jaw reshaping': 30, 'cheek filler': 33, 'blepharoplasty': 30,
                          'rhinoplasty': 38, 'face lift': 28, 'chin filler': 31,
                          'face slimming': 30, 'lip filler': 41, 'under eye filler': 38}
PSP_CHECKPOINT = REPO / 'pretrained_models/psp_ffhq_encode.pt'
# Everything new (outputs, caches, models) lives under FINAL_TRY; old experiments are only read.
FINAL_TRY = REPO / 'final_try'
OUT = FINAL_TRY / 'operation_predictor_v3'
FEATURE_DIR = FINAL_TRY / 'feature_cache'

# Folders searched for coach.py (pSp encoder helpers used by the baseline script).
CODE_DIRS = [REPO, REPO / 'training/training_operation_predictor', REPO / 'training']

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EXTRACT_BATCH = 16          # lower to 4-8 if GPU memory is insufficient
TRAIN_BATCH = 32
LR = 3e-4
WEIGHT_DECAY = 1e-3
EMA_DECAY = 0.99            # ~2 epochs of averaging at ~45 steps/epoch
GAMMA_NEG, GAMMA_POS, CLIP = 3, 1, 0.02
INNER_STOP_FRAC = 0.15      # part of each fold's training data used only for early stopping
THRESHOLDS = np.round(np.arange(0.05, 0.91, 0.05), 2)
DINO_LONG_SIDE = 224
PATCH = 14

OP_NAMES = ['rejuvenation', 'forehead botox', 'smile line botox', 'jaw reshaping',
            'cheek filler', 'blepharoplasty', 'rhinoplasty', 'face lift',
            'chin filler', 'face slimming', 'lip filler', 'under eye filler']
# (left, top, right, bottom), normalized; all boxes are symmetric about x = 0.5,
# so cropping a mirrored image gives the mirrored crop.
REGION_BOXES = {
    'full_face': (0.13, 0.12, 0.87, 0.91),
    'forehead': (0.16, 0.10, 0.84, 0.49),
    'eyes': (0.13, 0.27, 0.87, 0.61),
    'nose': (0.25, 0.36, 0.75, 0.77),
    'midface': (0.13, 0.37, 0.87, 0.82),
    'mouth': (0.18, 0.57, 0.82, 0.89),
    'lower_face': (0.10, 0.48, 0.90, 0.97),
}
OP_REGION = {
    'rejuvenation': 'full_face', 'forehead botox': 'forehead', 'smile line botox': 'midface',
    'jaw reshaping': 'lower_face', 'cheek filler': 'midface', 'blepharoplasty': 'eyes',
    'rhinoplasty': 'nose', 'face lift': 'lower_face', 'chin filler': 'lower_face',
    'face slimming': 'lower_face', 'lip filler': 'mouth', 'under eye filler': 'eyes',
}


# ----------------------------------------------------------------------------- utilities
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_load(path):
    return torch.load(path, map_location='cpu', weights_only=False)  # self-generated files only


def file_signature(paths, indices, config):
    h = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for i in indices:
        s = paths[int(i)].stat()
        h.update(f'{int(i)}|{paths[int(i)].name}|{s.st_size}|{s.st_mtime_ns}\n'.encode())
    return h.hexdigest()


def region_size(box):
    """Input size (H, W) for DINOv2 that keeps the box aspect ratio; sides are multiples of 14."""
    l, t, r, b = box
    w, h = r - l, b - t
    short = lambda ratio: max(4 * PATCH, int(round(DINO_LONG_SIDE * ratio / PATCH)) * PATCH)
    return (DINO_LONG_SIDE, short(w / h)) if h >= w else (short(h / w), DINO_LONG_SIDE)


# ----------------------------------------------------------------------------- data loading
def get_image_paths(frame):
    valid = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
    by_stem = {}
    for p in BEFORE_DIR.iterdir():
        if p.is_file() and p.suffix.lower() in valid:
            by_stem.setdefault(p.stem.casefold(), []).append(p)
    paths = []
    for i, name in enumerate(frame['before']):
        matches = by_stem.get(Path(str(name).strip()).stem.casefold(), [])
        if len(matches) != 1:
            raise ValueError(f'Row {i}: {name!r} resolved to {len(matches)} files')
        paths.append(matches[0])
    return paths


def load_dataset():
    for p in (BEFORE_DIR, EXCEL_FILE):
        if not p.exists():
            raise FileNotFoundError(p)
    frame = pd.read_excel(EXCEL_FILE).reset_index(drop=True)
    labels = frame[OP_NAMES].apply(pd.to_numeric, errors='raise').to_numpy().astype(np.int64)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError('Labels must be binary')
    return frame, labels, get_image_paths(frame)


INDEX_KEYS = ('dataset_indices', 'dataset_index', 'original_indices', 'indices', 'idx',
              'row_indices', 'index')


def read_mapper_cache(split_name, Y):
    """Return (dataset row indices, cache dict) for one mapper cache file, or None.
    Labels stored in the cache must match the Excel labels at those rows."""
    path = MAPPER_CACHE_DIR / f'paired_wplus_{split_name}.pt'
    if not path.exists():
        return None
    d = safe_load(path)
    if not isinstance(d, dict) or 'w_before' not in d:
        return None
    m = len(d['w_before'])
    keys = [k for k in INDEX_KEYS if k in d] + [k for k, v in d.items() if k not in INDEX_KEYS]
    for key in keys:
        try:
            ind = np.asarray(d[key]).astype(np.int64).reshape(-1)
        except (TypeError, ValueError):
            continue
        if len(ind) != m:
            continue
        for candidate in (ind, ind - 1):  # also accept 1-based Excel numbering
            if candidate.min() < 0 or candidate.max() >= len(Y) or len(set(candidate)) != m:
                continue
            if 'labels' not in d or np.array_equal(np.asarray(d['labels']).astype(int), Y[candidate]):
                return candidate, d
    return None


def check_partition(idx, n):
    all_ids = np.concatenate([idx['train'], idx['val'], idx['test']])
    if len(all_ids) != n or not np.array_equal(np.sort(all_ids), np.arange(n)):
        raise ValueError('Split indices do not partition the dataset')


def get_split(Y, args):
    """Load the split; on first use copy it into final_try/split_indices.pt."""
    n = len(Y)
    saved = FINAL_TRY / 'split_indices.pt'
    if saved.exists():
        split, source = safe_load(saved), f'{saved} (final_try copy)'
        idx = {k: np.sort(np.asarray(split[k], dtype=np.int64)) for k in ('train', 'val', 'test')}
    else:
        idx, source = None, None
        for f in OLD_SPLIT_FILES:
            if f.exists():
                split = safe_load(f)
                idx = {k: np.sort(np.asarray(split[k], dtype=np.int64)) for k in ('train', 'val', 'test')}
                source = str(f)
                break
        if idx is None:
            found = {k: read_mapper_cache(k, Y) for k in ('train', 'val', 'test')}
            if all(v is not None for v in found.values()):
                idx = {k: np.sort(v[0]) for k, v in found.items()}
                source = f'dataset indices stored in {MAPPER_CACHE_DIR}'
        if idx is None:
            if not args.new_split:
                raise SystemExit('No old split file found and the split could not be recovered from the '
                                 'mapper caches. Results would not be comparable with the 0.602 run.\n'
                                 'Run again with --new-split to create a new stratified 70/15/15 split.')
            strat = primary_label(Y)
            rest, test = train_test_split(np.arange(n), test_size=0.15, stratify=strat, random_state=0)
            train, val = train_test_split(rest, test_size=338 / len(rest), stratify=strat[rest], random_state=0)
            idx = {'train': np.sort(train), 'val': np.sort(val), 'test': np.sort(test)}
            source = 'NEW stratified split (not comparable with earlier runs)'
        check_partition(idx, n)
        saved.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: torch.tensor(v) for k, v in idx.items()} | {'source': source}, saved)
        split_name = np.empty(n, dtype=object)
        for k, v in idx.items():
            split_name[v] = k
        pd.DataFrame({'dataset_index': np.arange(n), 'split': split_name}).to_csv(
            FINAL_TRY / 'split_manifest.csv', index=False)
    check_partition(idx, n)
    print(f'Split from {source}: ' + str({k: len(v) for k, v in idx.items()}))
    val_pos = {op: int(Y[idx['val'], k].sum()) for k, op in enumerate(OP_NAMES)}
    if val_pos == EXPECTED_VAL_POSITIVES:
        print('Split check: validation positives match the 0.602 run exactly.')
    else:
        print('WARNING: validation positives differ from the 0.602 run, so this is a different split.\n'
              f'  now:      {val_pos}\n  expected: {EXPECTED_VAL_POSITIVES}')
    return idx


class CropDataset(Dataset):
    def __init__(self, paths, indices, region, flip, stretch=False):
        self.paths, self.indices, self.flip = paths, [int(i) for i in indices], flip
        self.box = REGION_BOXES[region]
        size = (224, 224) if stretch else region_size(self.box)  # stretch = old v1 behaviour
        self.transform = transforms.Compose([
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        with Image.open(self.paths[self.indices[pos]]) as raw:
            im = ImageOps.exif_transpose(raw).convert('RGB')
        if self.flip:
            im = ImageOps.mirror(im)
        w, h = im.size
        l, t, r, b = self.box
        return self.transform(im.crop((int(l * w), int(t * h), int(r * w), int(b * h))))


class PspDataset(Dataset):
    """Same preprocessing as the baseline pSp extraction."""
    def __init__(self, paths, indices, flip):
        self.paths, self.indices, self.flip = paths, [int(i) for i in indices], flip
        self.transform = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor(),
                                             transforms.Normalize([0.5] * 3, [0.5] * 3)])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        with Image.open(self.paths[self.indices[pos]]) as raw:
            im = ImageOps.exif_transpose(raw).convert('RGB')
        return self.transform(ImageOps.mirror(im) if self.flip else im)


# ----------------------------------------------------------------------------- feature extraction
_DINO = None


def dino_model():
    global _DINO
    if _DINO is None:
        print('Loading frozen DINOv2 ViT-B/14...')
        _DINO = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', trust_repo=True)
        _DINO = _DINO.to(DEVICE).eval().requires_grad_(False)
    return _DINO


@torch.inference_mode()
def extract_dino(paths, indices, flip, tokens, stretch=False):
    model = dino_model()
    out = {}
    for region in REGION_BOXES:
        loader = DataLoader(CropDataset(paths, indices, region, flip, stretch), batch_size=EXTRACT_BATCH,
                            shuffle=False, num_workers=0)
        chunks = []
        for x in tqdm(loader, desc=f'DINOv2 {region} {"flipped" if flip else "original"}'):
            f = model.forward_features(x.to(DEVICE))
            z = f['x_norm_clstoken']
            if tokens == 'cls_mean':
                z = torch.cat([z, f['x_norm_patchtokens'].mean(dim=1)], dim=1)
            chunks.append(z.float().cpu())
        out[region] = torch.cat(chunks)
    return out


_PSP = None


def find_coach_module():
    """Import the module that defines set_encoder (and provides load_psp_encoder_weights).

    The repository contains several coach.py files, and the right one imports other project
    modules (models, configs, ...), so the repository root must be on sys.path as well.
    Candidates are .py files that DEFINE set_encoder; each is imported in turn, the first that
    provides both functions is used, and every import error is reported if none works.
    sys.argv is hidden during import because pSp option parsers read the command line."""
    import importlib
    for p in (REPO, REPO / 'training'):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    preferred = [Path(d) / 'coach.py' for d in [REPO / 'final_try', *CODE_DIRS]]
    candidates = []
    for f in preferred + sorted(REPO.rglob('*.py')):
        f = Path(f)
        if not f.is_file() or FINAL_TRY.resolve() in f.resolve().parents or f.resolve() in candidates:
            continue
        try:
            text = f.read_text(errors='ignore')
        except OSError:
            continue
        if 'def set_encoder' in text:
            candidates.append(f.resolve())
    errors, saved_argv = [], sys.argv
    for f in candidates:
        folder, name = str(f.parent), f.stem
        sys.path.insert(0, folder)
        sys.modules.pop(name, None)
        sys.argv = [saved_argv[0]]
        try:
            mod = importlib.import_module(name)
        except Exception as exc:
            errors.append(f'  {f}: {type(exc).__name__}: {exc}')
            mod = None
        finally:
            sys.argv = saved_argv
        if mod is not None and hasattr(mod, 'set_encoder') and hasattr(mod, 'load_psp_encoder_weights'):
            print('Using pSp encoder helpers from', f)
            return mod
        if mod is not None:
            errors.append(f'  {f}: imported, but load_psp_encoder_weights is missing')
        sys.path.remove(folder)
        sys.modules.pop(name, None)
    raise ImportError('Could not load set_encoder / load_psp_encoder_weights.\n'
                      f'Files defining set_encoder: {[str(c) for c in candidates] or "none found"}\n'
                      + '\n'.join(errors))


def psp_encoder():
    global _PSP
    if _PSP is None:
        if not PSP_CHECKPOINT.exists():
            raise FileNotFoundError(PSP_CHECKPOINT)
        coach = find_coach_module()
        saved_argv = sys.argv
        sys.argv = [saved_argv[0]]  # set_encoder() parses pSp options from the command line
        try:
            _PSP = coach.set_encoder().to(DEVICE)
            coach.load_psp_encoder_weights(_PSP, str(PSP_CHECKPOINT), device=DEVICE)
        finally:
            sys.argv = saved_argv
        _PSP.eval().requires_grad_(False)
    return _PSP


@torch.no_grad()
def encode_psp(paths, indices, flip):
    """Frozen pSp encoder, same preprocessing as the baseline (raw encoder output, no latent_avg)."""
    encoder = psp_encoder()
    loader = DataLoader(PspDataset(paths, indices, flip), batch_size=8, shuffle=False, num_workers=0)
    chunks = []
    for x in tqdm(loader, desc=f'pSp W+ {"flipped" if flip else "original"}'):
        z = encoder(x.to(DEVICE))
        if isinstance(z, (tuple, list)):
            z = z[0]
        if z.numel() != len(x) * 18 * 512:
            raise ValueError(f'Unexpected pSp output shape {tuple(z.shape)}; expected [B, 18, 512]')
        chunks.append(z.reshape(-1, 18, 512).float().cpu())
    return torch.cat(chunks)


def extract_psp(paths, indices, flip):
    W = encode_psp(paths, indices, flip)
    again = encode_psp(paths, indices[:8], flip)  # determinism check on 8 images
    diff = float((W[:8] - again).abs().max())
    if diff > 1e-3:
        raise ValueError(f'pSp encoder is not deterministic (max difference {diff:.2e}); '
                         'check that it is in eval mode.')
    print(f'pSp determinism check passed (max difference {diff:.1e})')
    return W


def verify_features(name, feats, rows):
    """Sanity checks for a [N, ...] feature tensor whose rows are dataset rows `rows`."""
    flat = feats.reshape(len(feats), -1)
    if not torch.isfinite(flat).all():
        raise ValueError(f'{name}: contains NaN or Inf')
    if (flat.std(dim=1) == 0).any():
        raise ValueError(f'{name}: some rows are constant')
    _, inverse, counts = torch.unique(flat, dim=0, return_inverse=True, return_counts=True)
    dup_groups = [np.asarray(rows)[(inverse == g).numpy()].tolist()
                  for g in torch.nonzero(counts > 1).flatten().tolist()]
    if dup_groups:
        print(f'NOTE {name}: {len(dup_groups)} group(s) of rows share identical features '
              '(same before photo); they are kept in the same fold.')
        FEATURE_DIR.mkdir(parents=True, exist_ok=True)
        safe = ''.join(c if c.isalnum() else '_' for c in name)
        (FEATURE_DIR / f'identical_rows_{safe}.json').write_text(json.dumps(dup_groups))


def crosscheck_psp_with_mapper(W, rows, Y):
    """Compare fresh W+ codes with the w_before codes stored in the mapper caches."""
    latent_avg = safe_load(PSP_CHECKPOINT).get('latent_avg')
    sims = {'same': [], 'fresh + latent_avg': [], 'fresh - latent_avg': []}
    row_set = set(int(r) for r in rows)
    checked = 0
    for split_name in ('train', 'val', 'test'):
        found = read_mapper_cache(split_name, Y)
        if found is None:
            continue
        ind, d = found
        keep = np.array([i for i, r in enumerate(ind) if int(r) in row_set], dtype=np.int64)
        if len(keep) == 0:
            continue
        old = torch.as_tensor(np.asarray(d['w_before']))[keep].float().reshape(len(keep), -1)
        new = W[torch.as_tensor(ind[keep])].float()
        variants = {'same': new}
        if latent_avg is not None:
            la = latent_avg.float().cpu()
            variants['fresh + latent_avg'] = new + la
            variants['fresh - latent_avg'] = new - la
        for k, v in variants.items():
            sims[k].append(torch.nn.functional.cosine_similarity(v.reshape(len(keep), -1), old, dim=1))
        checked += len(keep)
    if checked == 0:
        print('Cross-check skipped: no mapper caches with usable dataset indices were found.')
        return
    result = {k: float(torch.cat(v).mean()) for k, v in sims.items() if v}
    best = max(result, key=result.get)
    print(f'Cross-check with mapper caches on {checked} faces, mean cosine similarity: '
          + ', '.join(f'{k} {v:.4f}' for k, v in result.items()))
    if result[best] < 0.90:
        raise ValueError('Fresh pSp codes do not agree with the mapper caches (cosine < 0.90): '
                         'image order, preprocessing or checkpoint differs. Stop and investigate.')
    if best != 'same':
        print(f'NOTE: best agreement is "{best}", so the mapper caches store codes with a different '
              'latent_avg convention. The predictor is unaffected; keep this in mind for the mapper.')
    elif result[best] < 0.99:
        print('NOTE: agreement is good but not exact (preprocessing may differ slightly).')
    else:
        print('Cross-check passed: fresh codes match the independent extraction.')


def cached(name, paths, indices, config, compute):
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FEATURE_DIR / f'{name}.pt'
    sig = file_signature(paths, indices, config)
    if path.exists():
        saved = safe_load(path)
        if saved.get('signature') == sig and np.array_equal(saved['indices'], indices):
            print('Using cached features:', path.name)
            return saved['data']
        print('Cache out of date, re-extracting:', path.name)
    data = compute()
    torch.save({'signature': sig, 'indices': np.asarray(indices), 'data': data}, path)
    return data


class FeatureBank:
    """All features on the GPU, indexed by dataset row. Shapes: psp (V,N,18,512), region (V,N,D)."""

    def __init__(self, paths, Y, indices, group, args):
        n = len(paths)
        rows = torch.as_tensor(np.asarray(indices), dtype=torch.long)
        views = [False, True] if args.flip else [False]
        self.n_views = len(views)
        self.psp = torch.zeros(self.n_views, n, 18, 512)
        self.regions = {}
        for v, flip in enumerate(views):
            tag = f'{group}_{"flip" if flip else "orig"}'
            cfg = {'kind': 'psp', 'flip': flip, 'ckpt': str(PSP_CHECKPOINT),
                   'ckpt_size': PSP_CHECKPOINT.stat().st_size, 'preprocess': 'resize256_norm0.5'}
            W = cached(f'psp_{tag}', paths, indices, cfg, lambda: extract_psp(paths, indices, flip))
            verify_features(f'pSp W+ {tag}', W, indices)
            self.psp[v, rows] = W
            if not flip:
                crosscheck_psp_with_mapper(self.psp[v], indices, Y)
            cfg = {'kind': 'dino', 'flip': flip, 'tokens': args.dino_tokens,
                   'boxes': REGION_BOXES, 'long_side': DINO_LONG_SIDE,
                   'aspect': 'stretched' if args.stretch else 'kept'}
            name = f'dino_{args.dino_tokens}_{tag}' + ('_stretched' if args.stretch else '')
            feats = cached(name, paths, indices, cfg,
                           lambda: extract_dino(paths, indices, flip, args.dino_tokens, args.stretch))
            for r, f in feats.items():
                verify_features(f'DINOv2 {r} {tag}', f, indices)
                if r not in self.regions:
                    self.regions[r] = torch.zeros(self.n_views, n, f.shape[1])
                self.regions[r][v, rows] = f
        self.dim = next(iter(self.regions.values())).shape[2]
        print(f'All features verified for {len(indices)} faces x {self.n_views} view(s).')
        self.psp = self.psp.to(DEVICE)
        self.regions = {r: f.to(DEVICE) for r, f in self.regions.items()}

    def get(self, rows, views, region):
        rows, views = rows.to(DEVICE), views.to(DEVICE)
        return (self.psp[views, rows], self.regions['full_face'][views, rows],
                self.regions[region][views, rows])


# ----------------------------------------------------------------------------- model + training
class TripleFusionPredictor(nn.Module):
    """Unchanged architecture from the 0.602 run; only the DINO input width is a parameter."""

    def __init__(self, dino_dim=768, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(512, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.style_position = nn.Parameter(torch.zeros(1, 18, hidden_dim))
        nn.init.normal_(self.style_position, std=0.02)
        self.attention = nn.MultiheadAttention(hidden_dim, 4, dropout=0.1, batch_first=True)
        self.post_attention_norm = nn.LayerNorm(hidden_dim)
        self.pool_scores = nn.Linear(hidden_dim, 1)
        self.full_projection = nn.Sequential(nn.LayerNorm(dino_dim), nn.Linear(dino_dim, 64),
                                             nn.GELU(), nn.Dropout(dropout))
        self.local_projection = nn.Sequential(nn.LayerNorm(dino_dim), nn.Linear(dino_dim, 64),
                                              nn.GELU(), nn.Dropout(dropout))
        self.classifier = nn.Sequential(nn.Linear(hidden_dim + 128, 128), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, global_x, full_x, local_x):
        x = self.projection(global_x) + self.style_position
        attended, _ = self.attention(x, x, x, need_weights=False)
        x = self.post_attention_norm(x + attended)
        weights = torch.softmax(self.pool_scores(x), dim=1)
        psp_repr = (weights * x).sum(dim=1)
        return self.classifier(torch.cat([psp_repr, self.full_projection(full_x),
                                          self.local_projection(local_x)], dim=1))


def binary_asl(logits, targets):
    p = torch.sigmoid(logits)
    p_neg = (1 - p + CLIP).clamp(max=1)
    ll = targets * torch.log(p.clamp(min=1e-8)) + (1 - targets) * torch.log(p_neg.clamp(min=1e-8))
    pt = p * targets + p_neg * (1 - targets)
    gamma = GAMMA_POS * targets + GAMMA_NEG * (1 - targets)
    return -(ll * (1 - pt).pow(gamma)).mean()


@torch.no_grad()
def predict(model, bank, rows, region):
    """Probability per row, averaged over the original and mirrored views (if available)."""
    model.eval()
    rows = torch.as_tensor(np.asarray(rows), dtype=torch.long)
    total = torch.zeros(len(rows))
    for v in range(bank.n_views):
        parts = []
        for s in range(0, len(rows), 512):
            r = rows[s:s + 512]
            parts.append(torch.sigmoid(model(*bank.get(r, torch.full_like(r, v), region))).view(-1).cpu())
        total += torch.cat(parts)
    return (total / bank.n_views).numpy()


def train_one(op_i, train_rows, stop_rows, seed, bank, Y, args, fixed_epochs=None):
    """Early stopping on stop_rows, or (fixed_epochs set) a fixed number of epochs, no stop set."""
    region = OP_REGION[OP_NAMES[op_i]]
    seed_all(seed)
    gen = torch.Generator().manual_seed(seed)
    model = TripleFusionPredictor(dino_dim=bank.dim).to(DEVICE)
    ema = copy.deepcopy(model).requires_grad_(False) if args.ema else None
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    y_dev = torch.as_tensor(Y[:, op_i], dtype=torch.float32, device=DEVICE)
    train_rows = torch.as_tensor(train_rows, dtype=torch.long)
    best_ap, best_epoch, best_state, wait = -1.0, 0, None, 0
    for epoch in range(1, (fixed_epochs or args.epochs) + 1):
        model.train()
        order = train_rows[torch.randperm(len(train_rows), generator=gen)]
        for s in range(0, len(order), TRAIN_BATCH):
            rows = order[s:s + TRAIN_BATCH]
            if len(rows) < 2:
                continue
            views = torch.randint(bank.n_views, (len(rows),), generator=gen)
            loss = binary_asl(model(*bank.get(rows, views, region)), y_dev[rows.to(DEVICE)].unsqueeze(1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), model.parameters()):
                        pe.mul_(EMA_DECAY).add_(p.detach(), alpha=1 - EMA_DECAY)
        if fixed_epochs:
            continue
        judged = ema if ema is not None else model
        ap = average_precision_score(Y[stop_rows, op_i], predict(judged, bank, stop_rows, region))
        if ap > best_ap + 1e-6:
            best_ap, best_epoch, wait = ap, epoch, 0
            best_state = {k: v.detach().clone() for k, v in judged.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                break
    if fixed_epochs:
        judged = ema if ema is not None else model
        best_state = {k: v.detach().clone() for k, v in judged.state_dict().items()}
        best_epoch, best_ap = fixed_epochs, float('nan')
    final = TripleFusionPredictor(dino_dim=bank.dim).to(DEVICE)
    final.load_state_dict(best_state)
    return final, best_epoch, best_ap


def logreg_features(bank, rows, region):
    r = torch.as_tensor(np.asarray(rows), dtype=torch.long)
    g, f, l = bank.get(r, torch.zeros_like(r), region)
    return torch.cat([g.mean(dim=1), f, l], dim=1).cpu().numpy()


def logistic_baseline(op_i, train_rows, bank, Y):
    """Logistic regression on [mean pSp W+, full-face DINO, region DINO] (original view only)."""
    region = OP_REGION[OP_NAMES[op_i]]
    X = logreg_features(bank, train_rows, region)
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.05, class_weight='balanced', max_iter=5000)
    clf.fit(scaler.transform(X), Y[train_rows, op_i])
    return scaler, clf


def logistic_predict(lr, op_i, rows, bank):
    scaler, clf = lr
    X = logreg_features(bank, rows, OP_REGION[OP_NAMES[op_i]])
    return clf.predict_proba(scaler.transform(X))[:, 1]


def duplicate_groups(bank, rows, n):
    """Group id per dataset row; rows with identical pSp or full-face DINO features share an id."""
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rows = np.asarray(rows)
    r = torch.as_tensor(rows, dtype=torch.long, device=DEVICE)
    for feats in (bank.psp[0, r].reshape(len(rows), -1), bank.regions['full_face'][0, r]):
        _, inverse = torch.unique(feats.cpu(), dim=0, return_inverse=True)
        first = {}
        for row, g in zip(rows.tolist(), inverse.tolist()):
            if g in first:
                parent[find(row)] = find(first[g])
            else:
                first[g] = row
    return np.array([find(i) for i in range(n)])


# ----------------------------------------------------------------------------- metrics
def best_threshold(y, p):
    scores = [(t, f1_score(y, p >= t, zero_division=0)) for t in THRESHOLDS]
    return max(scores, key=lambda s: (s[1], -abs(s[0] - 0.5)))


def op_metrics(y, p, threshold):
    pred = p >= threshold
    return {'AP': average_precision_score(y, p), 'ROC_AUC': roc_auc_score(y, p),
            'F1': f1_score(y, pred, zero_division=0),
            'precision': precision_score(y, pred, zero_division=0),
            'recall': recall_score(y, pred, zero_division=0),
            'chance_AP': float(y.mean()), 'positives': int(y.sum()), 'threshold': float(threshold)}


def mean_ap(Y, P, rows):
    return float(np.mean([average_precision_score(Y[rows, k], P[rows, k]) for k in range(len(OP_NAMES))]))


# ----------------------------------------------------------------------------- main modes
def primary_label(Y):
    """Stratification key: first positive operation, or 12 for rows without labels."""
    return np.where(Y.sum(1) > 0, Y.argmax(1), len(OP_NAMES))


def run_cross_validation(args):
    frame, Y, paths = load_dataset()
    idx = get_split(Y, args)
    trval = np.sort(np.concatenate([idx['train'], idx['val']]))
    print(f'Device {DEVICE} | train+val faces {len(trval)} | test faces {len(idx["test"])} (not used)')
    bank = FeatureBank(paths, Y, trval, 'trval', args)
    if args.prepare_only:
        print('--prepare-only: features extracted and verified; no training run.')
        return
    strat = primary_label(Y)
    n = len(frame)
    groups = duplicate_groups(bank, trval, n)
    n_shared = int(sum(np.bincount(groups[trval])[np.unique(groups[trval])] > 1))
    train_set = set(idx['train'].tolist())
    crossing = sum(1 for g in np.unique(groups[trval])
                   if len({r in train_set for r in trval[groups[trval] == g].tolist()}) > 1)
    print(f'{n_shared} groups of rows share an identical before photo; kept in the same fold. '
          f'{crossing} of them were split across the ORIGINAL train/val split (old runs).')
    folds = list(StratifiedGroupKFold(args.folds, shuffle=True, random_state=0)
                 .split(trval, strat[trval], groups[trval]))

    fixed = None
    if args.epochs_from:
        prev = pd.read_csv(FINAL_TRY / args.epochs_from / 'runs.csv')
        fixed = {op: max(1, int(round(prev.loc[prev.operation == op, 'best_epoch'].median())))
                 for op in OP_NAMES}
        print('Fixed epochs per operation (median best epoch of', args.epochs_from, '):', fixed)

    oof = np.full((n, len(OP_NAMES)), np.nan)                       # seed-averaged network
    oof_seed = {s: np.full((n, len(OP_NAMES)), np.nan) for s in args.seeds}
    oof_lr = np.full((n, len(OP_NAMES)), np.nan)
    runs = []
    model_dir = OUT / 'models'
    lr_dir = OUT / 'logreg_models'
    for op_i, op in enumerate(OP_NAMES):
        for f, (tr_pos, ev_pos) in enumerate(folds):
            outer_train, outer_eval = trval[tr_pos], trval[ev_pos]
            lr = logistic_baseline(op_i, outer_train, bank, Y)
            oof_lr[outer_eval, op_i] = logistic_predict(lr, op_i, outer_eval, bank)
            (lr_dir / op.replace(' ', '_')).mkdir(parents=True, exist_ok=True)
            with open(lr_dir / op.replace(' ', '_') / f'fold{f}.pkl', 'wb') as fh:
                pickle.dump(lr, fh)
            probs = []
            for seed in args.seeds:
                if fixed:
                    fit_rows, stop_rows = outer_train, None
                else:
                    inner = StratifiedGroupKFold(int(round(1 / INNER_STOP_FRAC)), shuffle=True,
                                                 random_state=seed)
                    fit_pos, stop_pos = next(inner.split(outer_train, strat[outer_train],
                                                         groups[outer_train]))
                    fit_rows, stop_rows = outer_train[fit_pos], outer_train[stop_pos]
                t0 = time.time()
                model, epoch, stop_ap = train_one(op_i, fit_rows, stop_rows, seed, bank, Y, args,
                                                  fixed_epochs=fixed[op] if fixed else None)
                p = predict(model, bank, outer_eval, OP_REGION[op])
                probs.append(p)
                oof_seed[seed][outer_eval, op_i] = p
                fold_ap = average_precision_score(Y[outer_eval, op_i], p)
                runs.append({'operation': op, 'fold': f, 'seed': seed, 'best_epoch': epoch,
                             'stop_AP': stop_ap, 'fold_AP': fold_ap, 'seconds': time.time() - t0})
                (model_dir / op.replace(' ', '_')).mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), model_dir / op.replace(' ', '_') / f'fold{f}_seed{seed}.pth')
                print(f'{op:17s} fold {f} seed {seed:4d} | epoch {epoch:3d} | stop AP {stop_ap:.3f} '
                      f'| held-out fold AP {fold_ap:.3f}')
            oof[outer_eval, op_i] = np.mean(probs, axis=0)
        pd.DataFrame(runs).to_csv(OUT / 'runs.csv', index=False)

    # ---- summaries (all computed on out-of-fold predictions only)
    oof_blend = (oof + oof_lr) / 2
    final_name = 'blend' if mean_ap(Y, oof_blend, trval) > mean_ap(Y, oof, trval) else 'network'
    final = oof_blend if final_name == 'blend' else oof
    per_op, thresholds = [], {}
    for k, op in enumerate(OP_NAMES):
        t, _ = best_threshold(Y[trval, k], final[trval, k])
        thresholds[op] = float(t)
        m = op_metrics(Y[trval, k], final[trval, k], t)
        m['network_AP'] = average_precision_score(Y[trval, k], oof[trval, k])
        m['blend_AP'] = average_precision_score(Y[trval, k], oof_blend[trval, k])
        m['logreg_AP'] = average_precision_score(Y[trval, k], oof_lr[trval, k])
        m['single_seed_AP_mean'] = float(np.mean([average_precision_score(Y[trval, k], oof_seed[s][trval, k])
                                                  for s in args.seeds]))
        per_op.append({'operation': op, **m})
    per_op = pd.DataFrame(per_op)
    per_op.to_csv(OUT / 'per_operation_oof_results.csv', index=False)
    fold_maps = [mean_ap(Y, final, trval[ev]) for _, ev in folds]
    summary = {
        'final_model': final_name,
        'oof_mAP_final': mean_ap(Y, final, trval),
        'oof_mAP_network_ensemble': mean_ap(Y, oof, trval),
        'oof_mAP_network_plus_logreg_blend': mean_ap(Y, oof_blend, trval),
        'oof_mAP_single_seed_mean': float(np.mean([mean_ap(Y, oof_seed[s], trval) for s in args.seeds])),
        'oof_mAP_logistic_regression': mean_ap(Y, oof_lr, trval),
        'fold_mAP_mean': float(np.mean(fold_maps)), 'fold_mAP_std': float(np.std(fold_maps, ddof=1)),
        'mAP_on_original_val_rows_final': mean_ap(Y, final, idx['val']),
        'oof_macro_F1_at_oof_thresholds (optimistic)': float(per_op['F1'].mean()),
        'chance_mAP': float(per_op['chance_AP'].mean()),
    }
    pd.DataFrame({'dataset_index': trval,
                  **{f'{op}_label': Y[trval, k] for k, op in enumerate(OP_NAMES)},
                  **{f'{op}_prob_network': oof[trval, k] for k, op in enumerate(OP_NAMES)},
                  **{f'{op}_prob_logreg': oof_lr[trval, k] for k, op in enumerate(OP_NAMES)},
                  **{f'{op}_prob_final': final[trval, k] for k, op in enumerate(OP_NAMES)}}).to_csv(
        OUT / 'oof_predictions.csv', index=False)
    (OUT / 'thresholds.json').write_text(json.dumps(thresholds, indent=2))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('\nPer operation (out-of-fold, train+val):')
    print(f'Final model: {final_name} (AP column below)')
    cols = ['operation', 'AP', 'network_AP', 'single_seed_AP_mean', 'logreg_AP', 'blend_AP',
            'chance_AP', 'ROC_AUC', 'F1', 'threshold']
    print(per_op[cols].round(3).to_string(index=False))
    print('\n' + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()}, indent=2))
    print('Test set was not loaded or evaluated. Outputs:', OUT)


def evaluate_test(args):
    marker = OUT / 'TEST_ALREADY_EVALUATED.json'
    if marker.exists() and not args.force:
        raise SystemExit(f'The test set was already evaluated ({marker}). Use --force only if you '
                         'really mean to evaluate it again, and report that in the thesis.')
    saved = json.loads((OUT / 'config.json').read_text())
    for key in ('flip', 'dino_tokens', 'stretch', 'ema'):
        if saved[key] != getattr(args, key):
            raise SystemExit(f'--{key} differs from the cross-validation run ({saved[key]})')
    thresholds = json.loads((OUT / 'thresholds.json').read_text())
    final_name = json.loads((OUT / 'summary.json').read_text())['final_model']
    print('Final model chosen on out-of-fold mAP:', final_name)
    frame, Y, paths = load_dataset()
    idx = get_split(Y, args)
    test = idx['test']
    bank = FeatureBank(paths, Y, test, 'test', args)
    probs = np.zeros((len(test), len(OP_NAMES)))
    rows = []
    for k, op in enumerate(OP_NAMES):
        files = sorted((OUT / 'models' / op.replace(' ', '_')).glob('*.pth'))
        if not files:
            raise FileNotFoundError(f'No trained models for {op}')
        for path in files:
            model = TripleFusionPredictor(dino_dim=bank.dim).to(DEVICE)
            model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
            probs[:, k] += predict(model, bank, test, OP_REGION[op]) / len(files)
        if final_name == 'blend':
            lr_files = sorted((OUT / 'logreg_models' / op.replace(' ', '_')).glob('*.pkl'))
            lr_prob = np.zeros(len(test))
            for path in lr_files:
                with open(path, 'rb') as fh:
                    lr_prob += logistic_predict(pickle.load(fh), k, test, bank) / len(lr_files)
            probs[:, k] = (probs[:, k] + lr_prob) / 2
        rows.append({'operation': op, 'n_models': len(files),
                     **op_metrics(Y[test, k], probs[:, k], thresholds[op])})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'test_results.csv', index=False)
    pd.DataFrame({'dataset_index': test, **{f'{op}_prob': probs[:, k] for k, op in enumerate(OP_NAMES)}}
                 ).to_csv(OUT / 'test_predictions.csv', index=False)
    print(res[['operation', 'AP', 'chance_AP', 'ROC_AUC', 'F1', 'precision', 'recall', 'threshold']]
          .round(3).to_string(index=False))
    print(f'\nTEST mAP {res.AP.mean():.4f} | macro-F1 {res.F1.mean():.4f} | chance mAP {res.chance_AP.mean():.4f}')
    marker.write_text(json.dumps({'time': time.ctime(), 'test_mAP': float(res.AP.mean())}, indent=2))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 2024])
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--no-flip', dest='flip', action='store_false')
    ap.add_argument('--no-ema', dest='ema', action='store_false')
    ap.add_argument('--dino-tokens', choices=['cls', 'cls_mean'], default='cls_mean')
    ap.add_argument('--out', type=str, default=None, help='output folder name inside final_try/')
    ap.add_argument('--legacy', action='store_true',
                    help='old v1 setup: stretched crops, CLS only, no flip, no EMA')
    ap.add_argument('--epochs-from', type=str, default=None,
                    help='folder in final_try/ whose runs.csv gives fixed epochs per operation')
    ap.add_argument('--prepare-only', action='store_true',
                    help='extract and verify all train+val features, then stop')
    ap.add_argument('--new-split', action='store_true',
                    help='only if the old split cannot be found: create a new stratified split')
    ap.add_argument('--evaluate-test', action='store_true', help='final, one-time test evaluation')
    ap.add_argument('--force', action='store_true')
    return ap.parse_args()


def main():
    global OUT, FEATURE_DIR
    args = parse_args()
    args.stretch = False
    if args.legacy:
        args.flip, args.ema, args.dino_tokens, args.stretch = False, False, 'cls', True
    if args.out:
        OUT = FINAL_TRY / args.out
    FEATURE_DIR = FINAL_TRY / 'feature_cache'  # shared by all runs and ablations
    OUT.mkdir(parents=True, exist_ok=True)
    if args.evaluate_test:
        evaluate_test(args)
        return
    (OUT / 'config.json').write_text(json.dumps(
        {**vars(args), 'lr': LR, 'weight_decay': WEIGHT_DECAY, 'ema_decay': EMA_DECAY,
         'inner_stop_frac': INNER_STOP_FRAC, 'region_boxes': REGION_BOXES,
         'region_sizes': {r: region_size(b) for r, b in REGION_BOXES.items()}}, indent=2))
    run_cross_validation(args)


if __name__ == '__main__':
    main()