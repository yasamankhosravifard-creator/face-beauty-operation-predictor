#!/usr/bin/env python3
"""Visually verify newly extracted paired pSp W+ latents against StyleGAN2.

Run directly in PyCharm. Uses TRAIN and VAL only; never opens the TEST cache.
Creates contact sheets comparing original images to two decoder conventions:
  A: decoder(raw W+)
  B: decoder(raw W+ + checkpoint latent_avg)
The checkpoint flag, when available, indicates the expected convention.
Do not select a convention by image-level metrics alone; visually inspect sheets.
"""
import csv
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

# ---------------- EDIT THESE SETTINGS IF NEEDED ----------------
REPO = Path('/home/system3/yasi/psp project/psp modified/pixel2style2pixel-master')
DATA_ROOT = Path('/home/system3/yasi/dataset 2256 RGB')
CACHE_DIR = REPO / 'training/training_mapper/12 different ops/fresh_paired_wplus_2256_v1'
CHECKPOINT = REPO / 'pretrained_models/psp_ffhq_encode.pt'
OUTPUT_DIR = CACHE_DIR / 'reconstruction_verification'
SAMPLES_PER_SPLIT = 6
RANDOM_SEED = 42
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
IMAGE_SIZE = 256  # contact sheet tile resolution, not generator resolution
DECODE_BATCH_SIZE = 2  # lower to 1 if CUDA out-of-memory
# --------------------------------------------------------------


def trusted_load(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return torch.load(path, map_location='cpu', weights_only=False)


def as_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB').resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)


def image_from_generator(tensor):
    if isinstance(tensor, (tuple, list)):
        tensor = tensor[0]
    if not torch.is_tensor(tensor) or tensor.ndim != 4 or tensor.shape[1] != 3:
        raise RuntimeError(f'Unexpected decoder output: {getattr(tensor, "shape", type(tensor))}')
    tensor = torch.nn.functional.interpolate(tensor, size=(IMAGE_SIZE, IMAGE_SIZE),
                                             mode='bilinear', align_corners=False)
    tensor = ((tensor.detach().float().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    return [Image.fromarray(t.permute(1, 2, 0).numpy(), 'RGB') for t in tensor]


def load_model():
    # Load the StyleGAN2 decoder directly. The modified pSp constructor also
    # initializes OperationPredictor, which is irrelevant and currently incompatible.
    sys.path.insert(0, str(REPO))
    from models.stylegan2.model import Generator

    checkpoint = trusted_load(CHECKPOINT)
    if not isinstance(checkpoint, dict):
        raise RuntimeError('Expected a dictionary checkpoint')
    state = checkpoint.get('state_dict', checkpoint)
    if not isinstance(state, dict):
        raise RuntimeError('Checkpoint state_dict is not a dictionary')

    decoder_state = {key[len('decoder.'):]: value for key, value in state.items()
                     if key.startswith('decoder.')}
    if not decoder_state:
        raise RuntimeError('No decoder.* weights in checkpoint; inspect checkpoint keys')

    # Matches models/psp.py: self.decoder = Generator(self.opts.output_size, 512, 8)
    # 1024 output corresponds to 18 style vectors.
    decoder = Generator(1024, 512, 8)
    incompatible = decoder.load_state_dict(decoder_state, strict=False)
    missing = [k for k in incompatible.missing_keys if not k.startswith('noises.noise_')]
    unexpected = list(incompatible.unexpected_keys)
    if missing or unexpected:
        raise RuntimeError('Decoder checkpoint mismatch.\n'
                           f'Missing keys (first 20): {missing[:20]}\n'
                           f'Unexpected keys (first 20): {unexpected[:20]}')
    decoder = decoder.to(DEVICE).eval()
    decoder.requires_grad_(False)

    avg = checkpoint.get('latent_avg')
    if avg is None:
        raise RuntimeError('Checkpoint has no latent_avg; cannot test both conventions')
    avg = torch.as_tensor(avg, dtype=torch.float32)
    if avg.numel() == 512:
        avg = avg.reshape(1, 1, 512)
    elif avg.ndim == 2 and avg.shape == (18, 512):
        avg = avg.unsqueeze(0)
    elif avg.ndim == 3 and avg.shape == (1, 18, 512):
        pass
    else:
        raise RuntimeError(f'Unexpected latent_avg shape: {tuple(avg.shape)}')

    saved_opts = checkpoint.get('opts', {})
    if isinstance(saved_opts, Namespace):
        saved_opts = vars(saved_opts)
    elif not isinstance(saved_opts, dict):
        saved_opts = vars(saved_opts)
    flag = bool(saved_opts.get('start_from_latent_avg', True))
    print('Loaded pretrained StyleGAN2 decoder directly (no pSp or OperationPredictor)')
    print('Decoder weights:', len(decoder_state), '| latent_avg:', tuple(avg.shape))
    print('Checkpoint start_from_latent_avg:', saved_opts.get('start_from_latent_avg', '<missing>'))
    print('Default when flag is missing:', flag)
    return decoder, avg, flag


@torch.inference_mode()
def decode(decoder, codes):
    if codes.ndim != 3 or codes.shape[1:] != (18, 512):
        raise RuntimeError(f'Expected W+ [B,18,512], got {tuple(codes.shape)}')
    results = []
    for batch in codes.split(DECODE_BATCH_SIZE):
        batch = batch.to(DEVICE)
        # Standard pSp StyleGAN2 decoder API; randomize_noise=False makes repeatable images.
        generated = decoder([batch], input_is_latent=True, randomize_noise=False,
                            return_latents=False)
        results.extend(image_from_generator(generated))
    return results


def tile_with_title(im, title):
    pad = 28
    out = Image.new('RGB', (IMAGE_SIZE, IMAGE_SIZE + pad), 'white')
    out.paste(im, (0, pad))
    ImageDraw.Draw(out).text((6, 7), title, fill='black')
    return out


def contact_sheet(rows, output):
    # Each sample uses two rows: before and after. Columns: original, raw, raw+avg.
    w, h = IMAGE_SIZE * 3, (IMAGE_SIZE + 28) * len(rows)
    canvas = Image.new('RGB', (w, h), 'white')
    for ri, (original, raw, with_avg, label) in enumerate(rows):
        for ci, (img, colname) in enumerate(zip((original, raw, with_avg),
                                                ('Original', 'Decode raw W+', 'Decode raw W+ + avg'))):
            canvas.paste(tile_with_title(img, f'{label} | {colname}'),
                         (ci * IMAGE_SIZE, ri * (IMAGE_SIZE + 28)))
    canvas.save(output)


def mse_rgb(a, b):
    x = np.asarray(a, dtype=np.float32) / 255.0
    y = np.asarray(b, dtype=np.float32) / 255.0
    return float(np.mean((x-y)**2))


def verify_split(name, decoder, avg, rng):
    cache = trusted_load(CACHE_DIR / f'paired_wplus_{name}.pt')
    if cache.get('split') != name:
        raise RuntimeError(f'Cache split mismatch: expected {name}, got {cache.get("split")}')
    n = len(cache['w_before'])
    if cache['w_before'].shape != (n, 18, 512) or cache['w_after'].shape != (n, 18, 512):
        raise RuntimeError(f'Invalid latent shapes in {name} cache')
    if cache['labels'].shape != (n, 12) or len(cache['dataset_indices']) != n:
        raise RuntimeError(f'Invalid labels/indices in {name} cache')
    positions = sorted(rng.choice(n, size=min(SAMPLES_PER_SPLIT, n), replace=False).tolist())
    manifest = {int(r['dataset_index']): r for r in csv.DictReader(
        (CACHE_DIR / 'paired_manifest.csv').open(newline='', encoding='utf-8'))}
    rows = []
    metrics = []
    for kind in ('before', 'after'):
        codes = cache[f'w_{kind}'][positions].float()
        if not torch.isfinite(codes).all():
            raise RuntimeError(f'Non-finite {kind} codes in {name}')
        raw_images = decode(decoder, codes)
        avg_images = decode(decoder, codes + avg.cpu())
        for j, pos in enumerate(positions):
            idx = int(cache['dataset_indices'][pos])
            record = manifest[idx]
            if record['split'] != name:
                raise RuntimeError(f'Manifest split mismatch at index {idx}')
            filename = cache[f'{kind}_filenames'][pos]
            if filename != record[f'{kind}_filename']:
                raise RuntimeError(f'Filename alignment mismatch at index {idx}: {filename}')
            expected_dir = DATA_ROOT / f'{kind}_RGB_crops'
            original = as_rgb(expected_dir / filename)
            label = f'{kind.upper()} idx={idx}'
            rows.append((original, raw_images[j], avg_images[j], label))
            metrics.append({'split': name, 'dataset_index': idx, 'kind': kind,
                            'filename': filename,
                            'mse_raw': mse_rgb(original, raw_images[j]),
                            'mse_raw_plus_avg': mse_rgb(original, avg_images[j])})
    # Arrange before/after adjacent per selected sample.
    rows = [item for pair in zip(rows[:len(positions)], rows[len(positions):]) for item in pair]
    path = OUTPUT_DIR / f'{name}_comparison.png'
    contact_sheet(rows, path)
    print(f'Created: {path}')
    return metrics


def main():
    if not REPO.is_dir():
        raise FileNotFoundError(REPO)
    if DECODE_BATCH_SIZE < 1 or SAMPLES_PER_SPLIT < 1:
        raise ValueError('Batch size and samples per split must be positive')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    decoder, avg, flag = load_model()
    rng = np.random.default_rng(RANDOM_SEED)
    metrics = []
    # Explicitly never load paired_wplus_test.pt.
    for split in ('train', 'val'):
        metrics.extend(verify_split(split, decoder, avg, rng))
    csv_path = OUTPUT_DIR / 'reconstruction_metrics.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    report = {
        'checkpoint': str(CHECKPOINT),
        'checkpoint_start_from_latent_avg': flag,
        'recommended_decoder_input_by_checkpoint': 'raw_plus_latent_avg' if flag else 'raw',
        'cache_convention': 'raw encoder W+; no latent_avg',
        'tested_splits': ['train', 'val'],
        'test_split_opened': False,
        'mean_rgb_mse_raw': float(np.mean([m['mse_raw'] for m in metrics])),
        'mean_rgb_mse_raw_plus_avg': float(np.mean([m['mse_raw_plus_avg'] for m in metrics])),
        'note': 'MSE is only a rough pixel comparison; inspect contact sheets for identity and quality. '
                'Do not choose decoder convention from MSE alone.'
    }
    (OUTPUT_DIR / 'verification_summary.json').write_text(json.dumps(report, indent=2))
    print('\nSummary:', json.dumps(report, indent=2))
    print('Inspect train_comparison.png and val_comparison.png before mapper training.')


if __name__ == '__main__':
    main()
