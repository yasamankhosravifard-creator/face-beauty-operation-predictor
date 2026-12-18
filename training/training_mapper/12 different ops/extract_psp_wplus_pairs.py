#!/usr/bin/env python3
"""Fresh paired W+ extraction for the 2256-row cosmetic-operation dataset.

Run directly from PyCharm (no CLI arguments). Uses the SAME split file as the
triple-fusion predictor, but NEVER reads its cached pSp features or old mapper cache.
Requires the original pixel2style2pixel repository, its checkpoint, pandas,
openpyxl, PIL, torch, torchvision and tqdm.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm.auto import tqdm

# ------------------------ CONFIGURATION ------------------------
REPO = Path('/home/system3/yasi/psp project/psp modified/pixel2style2pixel-master')
DATA_ROOT = Path('/home/system3/yasi/dataset 2256 RGB')
BEFORE_DIR = DATA_ROOT / 'before_RGB_crops'
AFTER_DIR = DATA_ROOT / 'after_RGB_crops'
EXCEL_FILE = DATA_ROOT / 'face.xlsx'
CHECKPOINT = REPO / 'pretrained_models/psp_ffhq_encode.pt'
SPLIT_FILE = REPO / 'final_try/split_indices.pt'  # made by final_try/make_split_indices.py from split_manifest.csv
OUTPUT_DIR = REPO / 'training/training_mapper/12 different ops/fresh_paired_wplus_2256_v1'
BATCH_SIZE = 4
NUM_WORKERS = 0
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EXPECTED_N = 2256
EXPECTED_SHAPE = (18, 512)

OP_NAMES = [
    'rejuvenation', 'forehead botox', 'smile line botox', 'jaw reshaping',
    'cheek filler', 'blepharoplasty', 'rhinoplasty', 'face lift',
    'chin filler', 'face slimming', 'lip filler', 'under eye filler',
]
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_trusted_pt(path):
    # Only load checkpoint/split files created by you; torch pickle can execute code.
    return torch.load(path, map_location='cpu', weights_only=False)


def resolve_images(directory, names, column):
    if not directory.is_dir():
        raise FileNotFoundError(f'Missing {column} directory: {directory}')
    lookup = {}
    for p in directory.iterdir():
        if p.is_file() and p.suffix.lower() in EXTS:
            lookup.setdefault(p.stem.casefold(), []).append(p)
    paths = []
    for row, name in enumerate(names, start=2):
        if pd.isna(name) or not str(name).strip():
            raise ValueError(f'Excel row {row}: missing {column} image name')
        stem = Path(str(name).strip()).stem.casefold()
        matches = lookup.get(stem, [])
        if len(matches) != 1:
            raise ValueError(f'Excel row {row}: {column}={name!r} matches {len(matches)} files')
        paths.append(matches[0])
    if len(set(paths)) != len(paths):
        raise ValueError(f'Duplicate {column} image paths in Excel mapping')
    return paths


class PairedImages(Dataset):
    def __init__(self, before, after):
        self.before, self.after = before, after
        # pSp FFHQ encoder convention: RGB, 256x256, pixel values [-1, 1].
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def __len__(self):
        return len(self.before)

    def __getitem__(self, i):
        def read(p):
            with Image.open(p) as im:
                return self.transform(ImageOps.exif_transpose(im).convert('RGB'))
        return read(self.before[i]), read(self.after[i]), i


def read_splits(n):
    raw = load_trusted_pt(SPLIT_FILE)
    if not isinstance(raw, dict):
        raise TypeError('Split file must be a dict with train, val, test')
    splits = {}
    for name in ('train', 'val', 'test'):
        if name not in raw:
            raise KeyError(f'Missing split {name!r} in {SPLIT_FILE}')
        value = raw[name]
        value = value.cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
        if value.ndim != 1 or value.dtype.kind not in 'iu':
            raise ValueError(f'{name} indices must be a 1D integer array')
        idx = value.astype(np.int64)
        if len(np.unique(idx)) != len(idx) or (idx < 0).any() or (idx >= n).any():
            raise ValueError(f'{name} indices duplicate or out of range')
        splits[name] = idx
    all_idx = np.concatenate(list(splits.values()))
    if len(all_idx) != n or not np.array_equal(np.sort(all_idx), np.arange(n)):
        raise ValueError('The saved split does not partition the Excel dataset exactly')
    return splits


def load_psp():
    """Use exactly the encoder factory and weight loader from the pSp baseline."""
    sys.path.insert(0, str(REPO))
    from coach import set_encoder, load_psp_encoder_weights
    encoder = set_encoder().to(DEVICE)
    load_psp_encoder_weights(encoder, str(CHECKPOINT), device=DEVICE)
    encoder.eval()
    encoder.requires_grad_(False)
    print('Loaded frozen encoder using coach.set_encoder and coach.load_psp_encoder_weights')
    return encoder


@torch.inference_mode()
def encode(encoder, batch):
    z = encoder(batch.to(DEVICE, non_blocking=True))
    if isinstance(z, (tuple, list)):
        z = z[0]
    if z.ndim == 2 and z.shape[1] == 18 * 512:
        z = z.reshape(-1, 18, 512)
    if z.ndim != 3 or tuple(z.shape[1:]) != EXPECTED_SHAPE:
        raise RuntimeError(f'Expected [B,18,512], got {tuple(z.shape)}. '
                           'Check checkpoint encoder architecture/output_size.')
    if not torch.isfinite(z).all():
        raise RuntimeError('Non-finite W+ values from encoder')
    return z.detach().float().cpu()


def main():
    for p in (REPO, BEFORE_DIR, AFTER_DIR, EXCEL_FILE, CHECKPOINT, SPLIT_FILE):
        if not p.exists():
            raise FileNotFoundError(f'Required path not found: {p}')
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {OUTPUT_DIR}\n'
                              'Change OUTPUT_DIR to a NEW name; old caches will not be overwritten.')

    frame = pd.read_excel(EXCEL_FILE).reset_index(drop=True)
    required = ['before', 'after', *OP_NAMES]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f'Missing Excel columns: {missing}\nAvailable: {frame.columns.tolist()}')
    if len(frame) != EXPECTED_N:
        raise ValueError(f'Expected {EXPECTED_N} rows, found {len(frame)}. '
                         'Check that this is the same dataset used for triple fusion.')
    numeric = frame[OP_NAMES].apply(pd.to_numeric, errors='raise')
    labels_np = numeric.to_numpy()
    if not np.isfinite(labels_np).all() or not np.isin(labels_np, [0, 1]).all():
        raise ValueError('All operation labels must be 0/1 with no missing values')
    labels = torch.tensor(labels_np, dtype=torch.float32)
    before_paths = resolve_images(BEFORE_DIR, frame['before'], 'before')
    after_paths = resolve_images(AFTER_DIR, frame['after'], 'after')
    splits = read_splits(len(frame))
    print('Rows:', len(frame), '| split sizes:', {k: len(v) for k, v in splits.items()})

    # Optional baseline manifest consistency check; does not load old features.
    baseline_manifest = SPLIT_FILE.parent / 'split_manifest.csv'
    if baseline_manifest.exists():
        manifest = pd.read_csv(baseline_manifest)
        if len(manifest) != len(frame):
            raise ValueError('Baseline split manifest length mismatch')
        for name, idx in splits.items():
            if not (manifest.iloc[idx]['split'].astype(str) == name).all():
                raise ValueError(f'Split manifest mismatch for {name}')

    encoder = load_psp()
    loader = DataLoader(PairedImages(before_paths, after_paths),
                        batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=(DEVICE == 'cuda'))
    before_chunks, after_chunks, seen = [], [], []
    for before, after, indices in tqdm(loader, desc='Fresh pSp W+ extraction'):
        before_chunks.append(encode(encoder, before))
        after_chunks.append(encode(encoder, after))
        seen.extend(indices.tolist())
    if seen != list(range(len(frame))):
        raise RuntimeError('Image ordering changed during extraction')
    w_before = torch.cat(before_chunks, dim=0)
    w_after = torch.cat(after_chunks, dim=0)
    assert w_before.shape == w_after.shape == (len(frame), *EXPECTED_SHAPE)

    # Save raw encoder codes. Do not add latent_avg during extraction.
    # For decoder calls, add checkpoint latent_avg exactly once if required.
    metadata = {
        'format_version': 2,
        'sample_count': len(frame),
        'operation_order': OP_NAMES,
        'latent_shape': list(EXPECTED_SHAPE),
        'latent_convention': 'raw_pSp_encoder_output; latent_avg_NOT_added',
        'checkpoint_start_from_latent_avg': 'not determined; raw encoder output saved',
        'encoder_checkpoint': str(CHECKPOINT),
        'encoder_checkpoint_sha256': file_sha256(CHECKPOINT),
        'excel_file': str(EXCEL_FILE),
        'excel_sha256': file_sha256(EXCEL_FILE),
        'split_file': str(SPLIT_FILE),
        'split_sha256': file_sha256(SPLIT_FILE),
        'preprocessing': 'EXIF transpose, RGB, bilinear resize 256x256, normalize [-1,1]',
        'notes': 'Dataset indices are zero-based Excel row positions. Test latents are '
                 'extracted for final evaluation only; never use for mapper tuning.'
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    split_names = [''] * len(frame)
    for name, ids in splits.items():
        for i in ids:
            split_names[int(i)] = name
    rows = []
    for i in range(len(frame)):
        row = {'dataset_index': i, 'split': split_names[i],
               'before_filename': before_paths[i].name,
               'after_filename': after_paths[i].name,
               'before_path': str(before_paths[i]), 'after_path': str(after_paths[i])}
        row.update({name: int(labels[i, j].item()) for j, name in enumerate(OP_NAMES)})
        rows.append(row)
    with (OUTPUT_DIR / 'paired_manifest.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Save split-specific tensors. Do not create an all-in-one tensor file,
    # which makes accidental training on the test set easier.
    for name, ids in splits.items():
        t = torch.as_tensor(ids, dtype=torch.long)
        output = {'w_before': w_before[t], 'w_after': w_after[t],
                  'labels': labels[t], 'dataset_indices': t,
                  'before_filenames': [before_paths[i].name for i in ids],
                  'after_filenames': [after_paths[i].name for i in ids],
                  'metadata': metadata, 'split': name}
        path = OUTPUT_DIR / f'paired_wplus_{name}.pt'
        torch.save(output, path)
        print(f'SAVED {path} | W+ {tuple(output["w_before"].shape)} | labels {tuple(output["labels"].shape)}')

    print('\nCOMPLETE. Fresh latents saved to:', OUTPUT_DIR)
    print('Old latent caches were NOT read or modified.')
    print('WARNING: Before mapper training, verify StyleGAN2 reconstructions and '
          'whether latent_avg should be added during decoding.')


if __name__ == '__main__':
    main()
