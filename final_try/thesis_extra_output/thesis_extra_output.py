"""Extra information and figures for the thesis (right-click -> Run). Reads only; trains nothing.

Prints / saves (into final_try/thesis_outputs/):
  A. Software versions and GPU                                  -> printed (section 9-4)
  B. Run times of the predictor cross-validation runs           -> printed (section 9-4)
  C. Stage 1 / Stage 2 mapper checkpoints: saved settings and layer shapes -> printed (section 2-7-4)
  D. Figure 4-2: one aligned face with the 7 classifier crop regions + the 7 crops
  E. Figure 4-5: the same face with each of the 11 landmark masks (3 x 4 grid)
  F. Layer reliability: 12 x 18 split-half cosine matrix (CSV) + heatmap
  G. Paths of the existing direction heatmaps (no masks) from mapper step 1
"""
import importlib.util
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

# ===================================== SETTINGS =====================================
FIGURE_ROW = None   # dataset row (0-based) of the face used in figures 4-2 and 4-5; None = first training face
# =====================================================================================

REPO = Path('/home/system3/yasi/psp project/psp modified/pixel2style2pixel-master')
FINAL = REPO / 'final_try'
OUT = FINAL / 'thesis_outputs'
V4 = FINAL / 'mapper_v4'
MAPPER_DIR = REPO / 'training/training_mapper'
DATA_DIR = Path('/home/system3/yasi/dataset 2256 RGB')
EXCEL_FILE = DATA_DIR / 'face.xlsx'
BEFORE_DIR = DATA_DIR / 'before_RGB_crops'

OP_NAMES = ['rejuvenation', 'forehead botox', 'smile line botox', 'jaw reshaping', 'cheek filler',
            'blepharoplasty', 'rhinoplasty', 'face lift', 'chin filler', 'face slimming',
            'lip filler', 'under eye filler']
# Classifier crop regions (same values as operation_predictor_v3.py)
REGION_BOXES = {'full_face': (0.13, 0.12, 0.87, 0.91), 'forehead': (0.16, 0.10, 0.84, 0.49),
                'eyes': (0.13, 0.27, 0.87, 0.61), 'nose': (0.25, 0.36, 0.75, 0.77),
                'midface': (0.13, 0.37, 0.87, 0.82), 'mouth': (0.18, 0.57, 0.82, 0.89),
                'lower_face': (0.10, 0.48, 0.90, 0.97)}
BOX_COLORS = ['white', 'red', 'lime', 'cyan', 'yellow', 'magenta', 'orange']
# Mapper masks: region -> operations that use it (same as mapper_v4_step2)
MASK_REGIONS = [('whole_face', 'rejuvenation'), ('forehead', 'forehead botox'),
                ('smile_lines', 'smile line botox'), ('jaw', 'jaw reshaping'), ('cheeks', 'cheek filler'),
                ('upper_eyes', 'blepharoplasty'), ('nose', 'rhinoplasty'),
                ('face_outline', 'face lift, face slimming'), ('chin', 'chin filler'),
                ('lips', 'lip filler'), ('under_eyes', 'under eye filler')]


def section(title):
    print('\n' + '=' * 90 + f'\n{title}\n' + '=' * 90)


def safe(fn, label):
    try:
        fn()
    except Exception as exc:
        print(f'[{label}] could not be completed: {type(exc).__name__}: {exc}')


# ----------------------------------------------------------------------------- A
def versions():
    section('A. Software and hardware (section 9-4)')
    print('Python      ', platform.python_version())
    print('OS          ', platform.platform())
    for name in ('torch', 'torchvision', 'sklearn', 'numpy', 'pandas', 'PIL', 'dlib', 'lpips'):
        try:
            mod = __import__(name)
            print(f'{name:12s}', getattr(mod, '__version__', getattr(mod, 'VERSION', '?')))
        except ImportError:
            print(f'{name:12s} not installed')
    print('CUDA available', torch.cuda.is_available(), '| CUDA', torch.version.cuda,
          '| cuDNN', torch.backends.cudnn.version())
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f'GPU {i}: {p.name}, {p.total_memory / 1024 ** 3:.1f} GB')


# ----------------------------------------------------------------------------- B
def run_times():
    section('B. Training time of the operation-predictor runs (from runs.csv)')
    for run in ('operation_predictor_v3', 'v3_legacy', 'v3_fixed_epochs'):
        f = FINAL / run / 'runs.csv'
        if not f.exists():
            f = FINAL / 'operation_predictor_v3' / run / 'runs.csv'
        if not f.exists():
            print(f'{run}: no runs.csv found')
            continue
        r = pd.read_csv(f)
        print(f'{run}: {len(r)} networks, total {r.seconds.sum() / 3600:.2f} h, '
              f'mean {r.seconds.mean():.0f} s per network, median best epoch {r.best_epoch.median():.0f}')
    print('Other run times seen in the logs: pSp W+ encoding ~1 min per 1,918 faces per view; DINOv2 '
          '7 regions ~2.5-4 min per view; mapper step 2 evaluation ~5 min per split (328 faces).')


# ----------------------------------------------------------------------------- C
def mapper_checkpoints():
    section('C. Mapper checkpoints (Stage 1 / Stage 2): saved settings and layer shapes (section 2-7-4)')
    files = sorted({p for pat in ('**/*mapper*.pt', '**/*mapper*.pth', '**/best*.pt')
                    for p in MAPPER_DIR.glob(pat) if 'paired_wplus' not in p.name})
    if not files:
        print('No mapper checkpoints found under', MAPPER_DIR)
    for f in files:
        print(f'\n--- {f.relative_to(REPO)}')
        try:
            ck = torch.load(f, map_location='cpu', weights_only=False)
        except Exception as exc:
            print('   cannot load:', exc)
            continue
        if not isinstance(ck, dict):
            print('   not a dict checkpoint:', type(ck))
            continue
        for k, v in ck.items():
            if isinstance(v, torch.Tensor):
                print(f'   {k}: tensor {tuple(v.shape)}')
            elif isinstance(v, dict) and all(isinstance(t, torch.Tensor) for t in v.values()) and v:
                n = sum(t.numel() for t in v.values())
                print(f'   {k}: state dict, {len(v)} tensors, {n:,} parameters. Layer shapes:')
                for name, t in v.items():
                    print(f'      {name:60s} {tuple(t.shape)}')
            else:
                text = repr(v)
                print(f'   {k}: {text[:300]}{"..." if len(text) > 300 else ""}')
    scripts = sorted(p for p in MAPPER_DIR.rglob('*.py') if 'stage' in p.name.lower() or 'mapper' in p.name.lower())
    print('\nMapper training scripts found (send the Stage 1 and Stage 2 ones if the settings above are incomplete):')
    for s in scripts:
        print('  ', s.relative_to(REPO))


# ----------------------------------------------------------------------------- D, E
def figure_face():
    frame = pd.read_excel(EXCEL_FILE).reset_index(drop=True)
    row = FIGURE_ROW
    if row is None:
        split = torch.load(FINAL / 'split_indices.pt', map_location='cpu', weights_only=False)
        row = int(sorted(int(i) for i in split['train'])[0])
    by_stem = {p.stem.casefold(): p for p in BEFORE_DIR.iterdir() if p.is_file()}
    path = by_stem[Path(str(frame.loc[row, 'before']).strip()).stem.casefold()]
    with Image.open(path) as im:
        return row, im.convert('RGB').resize((256, 256), Image.LANCZOS)


def figure_4_2():
    section('D. Figure 4-2: classifier crop regions')
    row, face = figure_face()
    big = face.resize((512, 512), Image.LANCZOS)
    draw = ImageDraw.Draw(big)
    for (name, (l, t, r, b)), color in zip(REGION_BOXES.items(), BOX_COLORS):
        draw.rectangle([l * 512, t * 512, r * 512, b * 512], outline=color, width=3)
        draw.text((l * 512 + 4, t * 512 + 2), name, fill=color)
    crops, h = [], 200
    for name, (l, t, r, b) in REGION_BOXES.items():
        c = face.crop((int(l * 256), int(t * 256), int(r * 256), int(b * 256)))
        crops.append((name, c.resize((max(1, round(c.width * h / c.height)), h), Image.LANCZOS)))
    strip_w = sum(c.width for _, c in crops) + 10 * (len(crops) + 1)
    canvas = Image.new('RGB', (max(512, strip_w), 512 + h + 40), 'white')
    canvas.paste(big, ((canvas.width - 512) // 2, 0))
    x = 10
    for name, c in crops:
        canvas.paste(c, (x, 522))
        ImageDraw.Draw(canvas).text((x, 522 + h + 4), name, fill='black')
        x += c.width + 10
    OUT.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT / 'fig_4_2_classifier_regions.png')
    print(f'Saved fig_4_2_classifier_regions.png (dataset row {row}). Crops are shown with their real aspect '
          'ratio; DINOv2 received them resized so the long side is 224 px.')


def load_step2_module():
    path = V4 / 'step2' / 'mapper_v4_step2_generate_evaluate.py'
    if not path.exists():
        found = sorted(V4.rglob('mapper_v4_step2*.py'))
        if not found:
            raise FileNotFoundError('mapper_v4_step2_generate_evaluate.py not found under ' + str(V4))
        path = found[0]
    spec = importlib.util.spec_from_file_location('mapper_step2', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def figure_4_5():
    section('E. Figure 4-5: landmark masks')
    m = load_step2_module()
    row, face = figure_face()
    img = np.asarray(face)
    lm, _ = m.landmarks(img)
    if lm is None:
        raise RuntimeError(f'dlib found no face in row {row}; set FIGURE_ROW to another face')
    polys = m.region_polygons(lm)
    tiles = [(face, 'aligned BEFORE photo')]
    for region, ops in MASK_REGIONS:
        mask = m.polygon_mask(polys[region])[..., None]
        tint = img * (1 - 0.55 * mask) + np.array([255, 40, 40]) * 0.55 * mask
        tiles.append((Image.fromarray(tint.clip(0, 255).astype(np.uint8)), f'{region}: {ops}'))
    size, label_h = 256, 22
    canvas = Image.new('RGB', (4 * size, 3 * (size + label_h)), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (tile, label) in enumerate(tiles):
        x, y = (i % 4) * size, (i // 4) * (size + label_h)
        canvas.paste(tile, (x, y + label_h))
        draw.text((x + 4, y + 5), label, fill='black')
    canvas.save(OUT / 'fig_4_5_landmark_masks.png')
    print(f'Saved fig_4_5_landmark_masks.png (dataset row {row}). Masks: dlib 68 landmarks, grown '
          f'{m.MASK_GROW} px and feathered {m.MASK_FEATHER} px at 256x256. In the evaluation the same '
          'masks were computed on the StyleGAN2 reconstruction instead of the photo.')


# ----------------------------------------------------------------------------- F, G
def layer_reliability():
    section('F. Layer reliability matrix (split-half cosine, 12 operations x 18 layers)')
    df = pd.read_csv(V4 / 'step1' / 'layer_reliability.csv')
    mat = df.pivot(index='operation', columns='layer', values='split_half_cosine').reindex(OP_NAMES)
    mat.to_csv(OUT / 'layer_reliability_matrix.csv', float_format='%.4f')
    print(mat.round(2).to_string())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5.5))
    im = ax.imshow(mat.values, cmap='viridis', vmin=min(0, np.nanmin(mat.values)), aspect='auto')
    ax.set_xticks(range(18), range(18))
    ax.set_yticks(range(12), OP_NAMES)
    for xline in (3.5, 7.5):
        ax.axvline(xline, color='white', lw=2)
    ax.set_xlabel('W+ layer   (0-3 coarse | 4-7 middle | 8-17 fine)')
    ax.set_title('Split-half reliability of each operation direction per W+ layer (training pairs)')
    fig.colorbar(im, ax=ax, label='cosine between directions from two halves')
    fig.tight_layout()
    fig.savefig(OUT / 'layer_reliability_heatmap.png', dpi=150)
    plt.close(fig)
    print('Saved layer_reliability_matrix.csv and layer_reliability_heatmap.png')


def direction_heatmaps():
    section('G. Existing direction heatmaps (edit directions WITHOUT masks, from mapper step 1)')
    files = sorted((V4 / 'step1' / 'previews').glob('*_WHERE_CHANGED.png'))
    for f in files:
        print('  ', f)
    print('Suggested for section 4-7-4: lip_filler, rhinoplasty, forehead_botox, face_slimming '
          '(and blepharoplasty, under_eye_filler). Column "change: middle 4-7" or "all 0-17" shows the effect.')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for fn, label in ((versions, 'A'), (run_times, 'B'), (mapper_checkpoints, 'C'), (figure_4_2, 'D'),
                      (figure_4_5, 'E'), (layer_reliability, 'F'), (direction_heatmaps, 'G')):
        safe(fn, label)
    print('\nOutputs in', OUT)


if __name__ == '__main__':
    main()