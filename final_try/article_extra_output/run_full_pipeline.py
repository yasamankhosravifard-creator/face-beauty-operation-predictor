"""Full pipeline on new photos: photo -> predicted operations -> simulated after-operation face.

Right-click -> Run. Before the first run, edit the SETTINGS block below (or just put your photos in
final_try/full_pipeline/input_photos/ and run).

What it does for every photo (only the final, already-trained models are used; nothing is trained
or tuned):
  1. Face alignment: the same FFHQ alignment that made the dataset crops (dlib 68 landmarks,
     256x256), saved as JPEG like the dataset crops. Skipped when ALREADY_ALIGNED = True.
  2. Features, with the exact code of operation_predictor_v3: frozen pSp encoder -> raw W+ (18x512)
     and frozen DINOv2 ViT-B/14 on the region crops, for the photo and its mirror image.
  3. Operations: the final operation predictor (operation_predictor_v3): per operation the 15
     networks (5 folds x 3 seeds), averaged over photo + mirror, blended 50/50 with the logistic
     regressions when that was the chosen final model, and compared with the saved thresholds.
  4. After face: the Stage 2 operation-gated mapper changes W+ for the predicted operations; StyleGAN2
     decodes it; the change is kept only inside the predicted operations' landmark regions
     ("Stage 2 + mask", the main method of the thesis). "v4 anatomy + mask" can be added in METHODS.

Outputs, one folder per photo (existing folders are never overwritten):
  final_try/full_pipeline/<photo name>/
    aligned_input.jpg            the aligned 256x256 face the models see
    aligned_input_clean.png      the same face with the mirrored copies at the borders removed (display only;
                                 saved when the face crop went past the photo's edge and CLEAN_BORDER is on)
    reconstruction.png           the face decoded from W+ with no operation (the "before" in GAN space)
    after_<method>_x<s>.png      the simulated after face at strength s (256x256; x1 = as evaluated in the thesis)
    after_<method>_x<s>_on_photo.png   the edit applied to the real aligned photo (for viewing; not the method
                                 evaluated in the thesis). Shape operations (WARP_SHAPES) move the photo's own
                                 contours with the GAN edit's optical flow; other operations add the colour change.
    after_<method>_x<s>_on_photo_gan_skin.png   when a wrinkle operation is simulated (GAN_SKIN): as above, but in
                                 its area the fine skin texture comes from the smooth GAN face (wrinkles smoothed);
                                 comparison.png then shows these. gan_skin_mask.png shows where.
    strengths_<method>.png       the same row for each method (only when METHODS has more than one)
    after_on_photo.png           only when no operation is predicted: the photo itself, unchanged
    after_<method>_1024.png      the same at 1024x1024 (mask resized up; for viewing only)
    mask.png                     where the change is allowed (white = predicted operation regions)
    comparison.png               photo | after face at each strength (on the real photo when ON_PHOTO),
                                 for the first method in METHODS; everything else is saved separately
    predictions.txt / .json      probability, threshold and decision for all 12 operations

Note: photos from the dataset's TRAINING or VALIDATION faces were seen by the models during
training, so their predictions look better than on truly new faces.
"""
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import scipy.ndimage
from PIL import Image, ImageDraw, ImageFilter, ImageOps

# ===================================== SETTINGS =====================================
INPUT = None              # a photo file or a folder of photos; None = final_try/full_pipeline/input_photos
ALREADY_ALIGNED = False   # True only for 256x256 crops that are already aligned (like before_RGB_crops)
OPERATIONS = None         # None = use the predicted operations.
                          # Or choose them yourself, e.g. ['lip filler', 'rhinoplasty']
METHODS = ['Stage 2 + mask']   # add 'v4 anatomy + mask' to also save the v4 result
SAVE_1024 = True          # also save 1024x1024 versions of the reconstruction and after faces
ON_PHOTO = True           # also save the edit applied to the real photo (keeps your real skin, hair and background)
CLEAN_BORDER = True       # in the saved pictures, replace the mirrored copies that alignment adds where the face
                          # crop goes past the photo's edge (the models still see the photo exactly as in training)
STRENGTHS = [1, 2, 3]     # edit strength(s) to save. 1 = the average change learned from the data (as in the thesis).
                          # 2 or 3 = the same change made 2 or 3 times stronger, more visible (for demos only).
STRENGTH_PER_OPERATION = {}   # optional extra factor for single operations, e.g. {'smile line botox': 2}
GAN_SKIN = True           # for wrinkle operations (below): inside their areas, the photo's fine skin texture
                          # (wrinkles, lines) is replaced by the GAN face's smooth skin. Display only: the smoothing
                          # comes from the GAN, not from the operation prediction, so label it when you show it.
WRINKLE_OPERATIONS = ['forehead botox', 'smile line botox', 'rejuvenation', 'blepharoplasty']
GAN_SKIN_AMOUNT = 1.0     # 0 = keep the photo's wrinkles, 1 = fully replace the fine texture with the GAN's
WARP_SHAPES = True        # for shape operations (below): move the real photo's contours the way the GAN edit moves
                          # them (optical flow), instead of adding pixel differences, which leaves double edges.
SHAPE_OPERATIONS = ['jaw reshaping', 'chin filler', 'face slimming', 'face lift', 'cheek filler', 'lip filler',
                    'rhinoplasty']
SHAPE_COLOUR_AMOUNT = 0.0 # for shape operations: 0 = shape change only; 1 = also add their colour/shading change
                          # (e.g. the blush the cheek-filler edit adds)
GAN_SKIN_DETAIL_SIZE = 5.0   # in pixels of the 256x256 face: detail finer than about this is replaced.
                             # Larger (e.g. 8) also smooths deeper folds; smaller (e.g. 3) keeps more of the skin texture
# =====================================================================================

REPO = Path('/home/system3/yasi/psp project/psp modified/pixel2style2pixel-master')
FINAL_TRY = REPO / 'final_try'
RUN_DIR = FINAL_TRY / 'operation_predictor_v3'          # final predictor: models, thresholds, summary
STAGE2_CKPT = REPO / 'training/training_mapper/12 different ops/mapper_stage2_operation_gated/best_mapper.pt'
DIRECTIONS = FINAL_TRY / 'mapper_v4/step1/directions.pt'
PSP_CKPT = REPO / 'pretrained_models/psp_ffhq_encode.pt'
OUT_ROOT = FINAL_TRY / 'full_pipeline'
DEFAULT_INPUT = OUT_ROOT / 'input_photos'
IMAGE_TYPES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}

OP_NAMES = ['rejuvenation', 'forehead botox', 'smile line botox', 'jaw reshaping',
            'cheek filler', 'blepharoplasty', 'rhinoplasty', 'face lift',
            'chin filler', 'face slimming', 'lip filler', 'under eye filler']
NUM_OPS, NUM_LAYERS = 12, 18
ALL_METHODS = ('Stage 2 + mask', 'v4 anatomy + mask')

# Same settings as the final evaluation (mapper_v4_step2_generate_evaluate.py)
MASK_GROW, MASK_FEATHER = 5, 5
V4_STRENGTH, COARSE_RELIABILITY = 1.0, 0.25
OP_REGIONS = {'rejuvenation': ['whole_face'], 'forehead botox': ['forehead'],
              'smile line botox': ['smile_lines'], 'jaw reshaping': ['jaw'], 'cheek filler': ['cheeks'],
              'blepharoplasty': ['upper_eyes'], 'rhinoplasty': ['nose'], 'face lift': ['face_outline'],
              'chin filler': ['chin'], 'face slimming': ['face_outline'], 'lip filler': ['lips'],
              'under eye filler': ['under_eyes']}


# ----------------------------------------------------------------------------- loading helpers
def trusted_load(path):
    import torch
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    return torch.load(path, map_location='cpu', weights_only=False)  # our own saved files only


def load_v3_code():
    """Import operation_predictor_v3 from final_try, so features and networks use its exact code."""
    candidates = [FINAL_TRY / 'operation_predictor_v3' / 'operation_predictor_v3.py',
                  FINAL_TRY / 'operation_predictor_v3.py', FINAL_TRY / 'train_operation_predictor_v3.py']
    candidates += sorted(FINAL_TRY.rglob('*operation_predictor_v3.py'))
    for path in candidates:
        if path.is_file():
            text = path.read_text(errors='ignore')
            if 'class TripleFusionPredictor' in text and 'def extract_dino' in text:
                spec = importlib.util.spec_from_file_location('operation_predictor_v3_code', path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)
                print('Using the predictor code from', path)
                return module
    raise FileNotFoundError('operation_predictor_v3.py was not found inside final_try/')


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


def landmarks(img):
    """68 landmarks of the largest face in a uint8 RGB array, or None."""
    detector, predictor = dlib_models()
    img = np.ascontiguousarray(img)
    dets = detector(img, 1)
    if len(dets) == 0:
        return None
    rect = max(dets, key=lambda r: r.width() * r.height())
    return np.array([[p.x, p.y] for p in predictor(img, rect).parts()], dtype=np.float64)


# ----------------------------------------------------------------------------- 1. alignment
def align_face(img, lm, output_size=256, transform_size=256, return_valid=False):
    """The dataset's FFHQ alignment (same arithmetic as the alignment script), on a PIL RGB image.

    With return_valid=True it also returns a 0..1 map of which output pixels come from the real photo
    (1) and which from the mirrored padding the alignment adds past the photo's edges (0). The image
    itself is computed exactly as before."""
    valid = Image.new('L', img.size, 255)
    lm_eye_left, lm_eye_right, lm_mouth_outer = lm[36:42], lm[42:48], lm[48:60]
    eye_left, eye_right = np.mean(lm_eye_left, axis=0), np.mean(lm_eye_right, axis=0)
    eye_avg = (eye_left + eye_right) * 0.5
    eye_to_eye = eye_right - eye_left
    mouth_avg = (lm_mouth_outer[0] + lm_mouth_outer[6]) * 0.5
    eye_to_mouth = mouth_avg - eye_avg

    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    qsize = np.hypot(*x) * 2

    shrink = int(np.floor(qsize / output_size * 0.5))
    if shrink > 1:
        rsize = (int(np.rint(float(img.size[0]) / shrink)), int(np.rint(float(img.size[1]) / shrink)))
        img = img.resize(rsize, Image.Resampling.LANCZOS)
        valid = valid.resize(rsize, Image.Resampling.BILINEAR)
        quad /= shrink
        qsize /= shrink

    border = max(int(np.rint(qsize * 0.3)), 1)
    crop = (int(np.floor(min(quad[:, 0]))), int(np.floor(min(quad[:, 1]))),
            int(np.ceil(max(quad[:, 0]))), int(np.ceil(max(quad[:, 1]))))
    crop = (max(crop[0] - border, 0), max(crop[1] - border, 0),
            min(crop[2] + border, img.size[0]), min(crop[3] + border, img.size[1]))
    if crop[2] - crop[0] < img.size[0] or crop[3] - crop[1] < img.size[1]:
        img = img.crop(crop)
        valid = valid.crop(crop)
        quad -= crop[0:2]

    pad = (int(np.floor(min(quad[:, 0]))), int(np.floor(min(quad[:, 1]))),
           int(np.ceil(max(quad[:, 0]))), int(np.ceil(max(quad[:, 1]))))
    pad = (max(-pad[0] + border, 0), max(-pad[1] + border, 0),
           max(pad[2] - img.size[0] + border, 0), max(pad[3] - img.size[1] + border, 0))
    if max(pad) > border - 4:
        pad = np.maximum(pad, int(np.rint(qsize * 0.3)))
        img = np.pad(np.float32(img), ((pad[1], pad[3]), (pad[0], pad[2]), (0, 0)), 'reflect')
        h, w, _ = img.shape
        yy, xx, _ = np.ogrid[:h, :w, :1]
        mask = np.maximum(1.0 - np.minimum(np.float32(xx) / pad[0], np.float32(w - 1 - xx) / pad[2]),
                          1.0 - np.minimum(np.float32(yy) / pad[1], np.float32(h - 1 - yy) / pad[3]))
        blur = qsize * 0.02
        img += (scipy.ndimage.gaussian_filter(img, [blur, blur, 0]) - img) * np.clip(mask * 3.0 + 1.0, 0.0, 1.0)
        img += (np.median(img, axis=(0, 1)) - img) * np.clip(mask, 0.0, 1.0)
        img = Image.fromarray(np.uint8(np.clip(np.rint(img), 0, 255)), 'RGB')
        valid = Image.fromarray(np.pad(np.asarray(valid), ((pad[1], pad[3]), (pad[0], pad[2])), 'constant'))
        quad += pad[:2]

    img = img.transform((transform_size, transform_size), Image.Transform.QUAD, (quad + 0.5).flatten(),
                        Image.Resampling.BILINEAR)
    valid = valid.transform((transform_size, transform_size), Image.Transform.QUAD, (quad + 0.5).flatten(),
                            Image.Resampling.BILINEAR)
    if output_size < transform_size:
        img = img.resize((output_size, output_size), Image.Resampling.LANCZOS)
        valid = valid.resize((output_size, output_size), Image.Resampling.BILINEAR)
    if return_valid:
        return img.convert('RGB'), np.asarray(valid, dtype=np.float32) / 255
    return img.convert('RGB')


def clean_border(img, valid):
    """Display only: replace the mirrored padding (valid = 0) with a smooth continuation of the nearby
    real background, so no mirrored copies of the face are visible. Real-photo pixels are unchanged."""
    if valid is None or valid.min() > 0.99:
        return img
    v = scipy.ndimage.grey_erosion(valid, size=(9, 9))                 # skip the blurred seam at the edge
    v = np.clip(scipy.ndimage.gaussian_filter(v, 4.0), 0, 1)            # soft transition, no visible line
    x = img.astype(np.float32)
    sigma = 0.1 * img.shape[0]
    weight = scipy.ndimage.gaussian_filter(v, sigma)[..., None]
    fill = scipy.ndimage.gaussian_filter(x * v[..., None], [sigma, sigma, 0]) / np.maximum(weight, 1e-3)
    fill = np.where(weight > 1e-3, fill, np.median(x[v > 0.5], axis=0) if (v > 0.5).any() else x.mean((0, 1)))
    out = v[..., None] * x + (1 - v[..., None]) * fill
    return np.clip(out, 0, 255).round().astype(np.uint8)


def prepare_face(photo, out_dir):
    """Returns (path of the 256x256 aligned face the models will read, validity map or None), or (None, None)."""
    with Image.open(photo) as raw:
        img = ImageOps.exif_transpose(raw).convert('RGB')   # phone photos: apply the rotation flag
    if ALREADY_ALIGNED:
        if img.size != (256, 256):
            print(f'  NOTE: ALREADY_ALIGNED is True but the photo is {img.size[0]}x{img.size[1]}, not 256x256.')
        img.save(out_dir / 'aligned_input.jpg', quality=95)
        return Path(photo), None    # use the original file itself, exactly like the dataset crops
    lm = landmarks(np.asarray(img))
    if lm is None:
        return None, None
    aligned, valid = align_face(img, lm, return_valid=True)
    path = out_dir / 'aligned_input.jpg'
    aligned.save(path)              # PIL's default JPEG quality, as when the dataset crops were saved
    return path, valid


# ----------------------------------------------------------------------------- 2-3. operation prediction
def predict_operations(v3, face_path, cfg, thresholds, final_name):
    import torch
    device = v3.DEVICE
    paths, idx = [face_path], np.array([0])
    views = [False, True] if cfg['flip'] else [False]
    psp, dino = [], []
    for flip in views:
        psp.append(v3.encode_psp(paths, idx, flip).to(device))                       # (1, 18, 512) raw W+
        feats = v3.extract_dino(paths, idx, flip, cfg['dino_tokens'], cfg.get('stretch', False))
        dino.append({r: f.to(device) for r, f in feats.items()})                     # (1, 1536) per region
    dim = dino[0]['full_face'].shape[1]
    probs = {}
    with torch.no_grad():
        for op in OP_NAMES:
            region, folder = v3.OP_REGION[op], op.replace(' ', '_')
            files = sorted((RUN_DIR / 'models' / folder).glob('*.pth'))
            if not files:
                raise FileNotFoundError(f'No trained networks for {op} in {RUN_DIR / "models" / folder}')
            p = 0.0
            for f in files:
                model = v3.TripleFusionPredictor(dino_dim=dim).to(device)
                model.load_state_dict(torch.load(f, map_location=device, weights_only=True))
                model.eval()
                p += np.mean([torch.sigmoid(model(psp[v], dino[v]['full_face'], dino[v][region])).item()
                              for v in range(len(views))]) / len(files)
            if final_name == 'blend':
                X = torch.cat([psp[0].mean(dim=1), dino[0]['full_face'], dino[0][region]], dim=1).cpu().numpy()
                lr_files = sorted((RUN_DIR / 'logreg_models' / folder).glob('*.pkl'))
                if not lr_files:
                    raise FileNotFoundError(f'No logistic regressions for {op} in {RUN_DIR / "logreg_models"}')
                p_lr = 0.0
                for f in lr_files:
                    with open(f, 'rb') as fh:
                        scaler, clf = pickle.load(fh)
                    p_lr += clf.predict_proba(scaler.transform(X))[0, 1] / len(lr_files)
                p = (p + p_lr) / 2
            probs[op] = float(p)
    predicted = [op for op in OP_NAMES if probs[op] >= thresholds[op]]
    return probs, predicted, psp[0].detach().float().cpu()


# ----------------------------------------------------------------------------- 4. generation
def build_stage2():
    import torch
    from torch import nn

    class OperationGatedMapper(nn.Module):
        """Exact Stage 2 architecture (training script of best_mapper.pt)."""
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

    saved = trusted_load(STAGE2_CKPT)
    if list(saved.get('operation_names', OP_NAMES)) != OP_NAMES:
        raise ValueError('Operation order in the Stage 2 checkpoint differs')
    device = 'cuda'
    model = OperationGatedMapper(**saved['model_config']).to(device)
    model.load_state_dict(saved['model'], strict=True)
    model.eval().requires_grad_(False)
    mean, scale = saved['mean'].float().to(device), saved['scale'].float().to(device)

    def apply(w, y):
        with torch.no_grad():
            w, y = w.to(device), y.to(device)
            return (w + model((w - mean) / scale, y) * scale).cpu()
    return apply


def build_v4():
    import torch
    dirs = trusted_load(DIRECTIONS)
    if list(dirs['operation_names']) != OP_NAMES:
        raise ValueError('Operation order in directions.pt differs')
    coarse = dirs['split_half_cosine'].numpy()[:, 0:4].mean(1)
    layers = torch.zeros(NUM_OPS, NUM_LAYERS, dtype=torch.bool)
    for k in range(NUM_OPS):
        layers[k, list(range(0, 8)) if coarse[k] >= COARSE_RELIABILITY else list(range(4, 8))] = True
    d = dirs['d'].float() * layers[..., None]

    def apply(w, y):
        return w + V4_STRENGTH * torch.einsum('bk,kld->bld', y, d)
    return apply


def load_decoder():
    import torch
    sys.path.insert(0, str(REPO))
    from models.stylegan2.model import Generator
    ckpt = trusted_load(PSP_CKPT)
    decoder = Generator(1024, 512, 8).to('cuda')
    source = ckpt.get('state_dict', ckpt)
    decoder.load_state_dict({k[len('decoder.'):]: v for k, v in source.items() if k.startswith('decoder.')},
                            strict=True)
    decoder.eval().requires_grad_(False)
    avg = ckpt['latent_avg'].detach().float()
    avg = avg.reshape(1, 1, 512) if avg.ndim == 1 else avg.reshape(1, -1, 512)
    return decoder, avg.expand(1, NUM_LAYERS, 512).contiguous().to('cuda')


def decode(decoder, avg, w_raw):
    """Raw W+ (1, 18, 512) -> (uint8 256x256 image as evaluated in the thesis, uint8 1024x1024 image)."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        img, _ = decoder([w_raw.float().to('cuda') + avg], input_is_latent=True, randomize_noise=False)
        img = img.clamp(-1, 1)
        small = F.interpolate(img, size=(256, 256), mode='area')
        to_uint8 = lambda t: ((t + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()[0]
        return to_uint8(small), to_uint8(img)


# ----------------------------------------------------------------------------- masks (same as the evaluation)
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
    img = img.filter(ImageFilter.MaxFilter(2 * MASK_GROW + 1)).filter(ImageFilter.GaussianBlur(MASK_FEATHER))
    return np.asarray(img, dtype=np.float32) / 255


def operations_mask(lm, ops):
    """Soft 256x256 mask: maximum of the masks of the given operations (central face box without landmarks)."""
    if lm is None:
        box = np.zeros((256, 256), np.float32)
        box[int(.12 * 256):int(.91 * 256), int(.13 * 256):int(.87 * 256)] = 1
        return box
    polys = region_polygons(lm)
    return np.max([polygon_mask([p for r in OP_REGIONS[op] for p in polys[r]]) for op in ops], axis=0)


def feature_protect_mask(lm):
    """Eyes, eyebrows, lips and nostrils: kept sharp from the photo so the person still looks like themselves."""
    img = Image.new('L', (256, 256), 0)
    draw = ImageDraw.Draw(img)
    for pts in (lm[36:42], lm[42:48], lm[17:22], lm[22:27], lm[48:60], np.vstack([lm[31:36], lm[33] + [0, 3]])):
        hull = convex_hull(pts)
        if len(hull) >= 3:
            draw.polygon(hull, fill=255)
    img = img.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(3))
    return np.asarray(img, dtype=np.float32) / 255


def skin_mask(lm, ops):
    """Where GAN skin is used: the areas of the given operations, minus eyes, eyebrows, lips and nostrils."""
    m = operations_mask(lm, ops)
    return m if lm is None else m * (1 - feature_protect_mask(lm))


def gan_skin(photo_result, gan_face, smask, amount=1.0, size=3.0):
    """Keep the colours and lighting of photo_result, but inside smask take the fine texture (wrinkles,
    lines, pores) from gan_face instead of from the photo."""
    x, g = photo_result.astype(np.float32), gan_face.astype(np.float32)
    fine = lambda a: a - scipy.ndimage.gaussian_filter(a, [size, size, 0])
    out = x + amount * smask[..., None] * (fine(g) - fine(x))
    return np.clip(out, 0, 255).round().astype(np.uint8)


# ----------------------------------------------------------------------------- shape transfer (display only)
def _gray(x):
    x = x.astype(np.float32)
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]

def remap(img, flow):
    """out(y) = img(y + flow(y)), bilinear, per channel."""
    h, w = flow.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    coords = [yy + flow[..., 1], xx + flow[..., 0]]
    x = img.astype(np.float32)
    if x.ndim == 2:
        return scipy.ndimage.map_coordinates(x, coords, order=1, mode='nearest')
    return np.stack([scipy.ndimage.map_coordinates(x[..., c], coords, order=1, mode='nearest') for c in range(x.shape[2])], -1)

def _horn_schunck(a, b, alpha=12.0, iters=120, levels=3):
    """Coarse-to-fine Horn-Schunck: flow with a(y) ~ b(y + flow(y))."""
    pyr = [(a, b)]
    for _ in range(levels - 1):
        a, b = scipy.ndimage.zoom(scipy.ndimage.gaussian_filter(a, 1), 0.5, order=1), scipy.ndimage.zoom(scipy.ndimage.gaussian_filter(b, 1), 0.5, order=1)
        pyr.append((a, b))
    flow = np.zeros(pyr[-1][0].shape + (2,), np.float32)
    kernel = np.array([[1, 2, 1], [2, 0, 2], [1, 2, 1]], np.float32) / 12
    for a, b in reversed(pyr):
        if flow.shape[:2] != a.shape:
            fy, fx = a.shape[0] / flow.shape[0], a.shape[1] / flow.shape[1]
            flow = np.stack([scipy.ndimage.zoom(flow[..., 0], (fy, fx), order=1) * fx, scipy.ndimage.zoom(flow[..., 1], (fy, fx), order=1) * fy], -1)
        bw = remap(b, flow)
        Iy, Ix = np.gradient((a + bw) / 2)
        It = bw - a
        du = np.zeros(a.shape, np.float32); dv = np.zeros(a.shape, np.float32)
        den = alpha ** 2 + Ix ** 2 + Iy ** 2
        for _ in range(iters):
            ub, vb = scipy.ndimage.convolve(du, kernel), scipy.ndimage.convolve(dv, kernel)
            t = (Ix * ub + Iy * vb + It) / den
            du, dv = ub - Ix * t, vb - Iy * t
        flow = flow + np.stack([du, dv], -1)
    return flow

def optical_flow(src, dst):
    """Dense flow F (h, w, 2) in pixels (x, y) such that src(y) ~ dst(y + F(y))."""
    a, b = _gray(src), _gray(dst)
    try:
        import cv2
        up = lambda g: cv2.resize(g, (g.shape[1] * 2, g.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        f = dis.calc(np.clip(up(a), 0, 255).astype(np.uint8), np.clip(up(b), 0, 255).astype(np.uint8), None)
        return cv2.resize(f, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA) * 0.5
    except ImportError:
        return _horn_schunck(scipy.ndimage.gaussian_filter(a, 1), scipy.ndimage.gaussian_filter(b, 1))


def blend(edit, recon, mask):
    m = mask[..., None]
    return np.clip(m * edit.astype(np.float32) + (1 - m) * recon.astype(np.float32), 0, 255).round().astype(np.uint8)


def resize_mask(mask, size):
    m = Image.fromarray(mask.astype(np.float32)).resize((size, size), Image.Resampling.BILINEAR)
    return np.clip(np.asarray(m, dtype=np.float32), 0, 1)


# ----------------------------------------------------------------------------- main
def unique_dir(base):
    path, i = base, 2
    while path.exists():
        path = base.parent / f'{base.name}_{i}'
        i += 1
    path.mkdir(parents=True)
    return path


def method_file_name(method):
    return method.replace(' + ', '_').replace(' ', '_').lower()      # 'Stage 2 + mask' -> 'stage_2_mask'


def main():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is needed (StyleGAN2 decoding). Check that the GPU driver is working.')
    for m in METHODS:
        if m not in ALL_METHODS:
            raise ValueError(f'METHODS may contain only {ALL_METHODS}; got {m!r}')
    if not STRENGTHS or any(st <= 0 for st in STRENGTHS):
        raise ValueError('STRENGTHS must be a list of positive numbers, e.g. [1, 2, 3]')
    unknown = [op for op in list(STRENGTH_PER_OPERATION) + list(WRINKLE_OPERATIONS) + list(SHAPE_OPERATIONS)
               if op not in OP_NAMES]
    if unknown:
        raise ValueError(f'Unknown operation names in STRENGTH_PER_OPERATION / WRINKLE_OPERATIONS / SHAPE_OPERATIONS: {unknown}. Valid names: {OP_NAMES}')
    if OPERATIONS is not None:
        unknown = [op for op in OPERATIONS if op not in OP_NAMES]
        if unknown:
            raise ValueError(f'Unknown operation names {unknown}. Valid names: {OP_NAMES}')

    source = Path(INPUT) if INPUT else DEFAULT_INPUT
    if not source.exists():
        if source == DEFAULT_INPUT:
            DEFAULT_INPUT.mkdir(parents=True)
            print(f'Created {DEFAULT_INPUT}\nPut your photos in that folder and run this script again.')
            return
        raise FileNotFoundError(source)
    photos = [source] if source.is_file() else sorted(p for p in source.iterdir()
                                                       if p.is_file() and p.suffix.lower() in IMAGE_TYPES)
    if not photos:
        print('No photos found in', source)
        return
    print(f'{len(photos)} photo(s) to process from {source}\n')

    v3 = load_v3_code()
    cfg = json.loads((RUN_DIR / 'config.json').read_text())
    thresholds = json.loads((RUN_DIR / 'thresholds.json').read_text())
    final_name = json.loads((RUN_DIR / 'summary.json').read_text())['final_model']
    print(f'Operation predictor: {RUN_DIR.name} | final model = {final_name} | '
          f'mirror averaging = {cfg["flip"]} | DINOv2 tokens = {cfg["dino_tokens"]}')
    editors = {}
    if 'Stage 2 + mask' in METHODS:
        editors['Stage 2 + mask'] = build_stage2()
    if 'v4 anatomy + mask' in METHODS:
        editors['v4 anatomy + mask'] = build_v4()
    decoder, avg = load_decoder()

    for photo in photos:
        t0 = time.time()
        print('=' * 78 + f'\n{photo.name}')
        out_dir = unique_dir(OUT_ROOT / photo.stem)
        face_path, valid = prepare_face(photo, out_dir)
        if face_path is None:
            print('  No face found in this photo; skipped.')
            (out_dir / 'predictions.txt').write_text('No face was found in this photo.\n')
            continue
        aligned = np.asarray(Image.open(out_dir / 'aligned_input.jpg').convert('RGB').resize((256, 256)))
        shown_photo = clean_border(aligned, valid) if CLEAN_BORDER else aligned     # for the saved pictures only
        if shown_photo is not aligned:
            Image.fromarray(shown_photo).save(out_dir / 'aligned_input_clean.png')

        probs, predicted, w = predict_operations(v3, face_path, cfg, thresholds, final_name)
        used = list(OPERATIONS) if OPERATIONS is not None else predicted

        lines = [f'Photo: {photo}', f'Predictor: {RUN_DIR.name} (final model: {final_name})', '',
                 f'{"operation":18s} {"probability":>11s} {"threshold":>9s}  decision']
        for op in sorted(OP_NAMES, key=lambda o: -probs[o]):
            lines.append(f'{op:18s} {probs[op]:11.3f} {thresholds[op]:9.2f}  '
                         f'{"PREDICTED" if op in predicted else "-"}')
        lines += ['', 'Predicted operations: ' + (', '.join(predicted) or '(none)')]
        if OPERATIONS is not None:
            lines.append('Operations simulated (chosen in SETTINGS, not predicted): ' + (', '.join(used) or '(none)'))
        print('\n'.join('  ' + s for s in lines[2:]))

        # The edits are linear in the label values (Stage 2: label x head output; v4: label x direction),
        # so a label value of s gives exactly s times the learned change of that operation.
        def labels(strength):
            y = torch.zeros(1, NUM_OPS)
            for op in used:
                y[0, OP_NAMES.index(op)] = strength * STRENGTH_PER_OPERATION.get(op, 1.0)
            return y
        recon, recon_big = decode(decoder, avg, w)
        Image.fromarray(recon).save(out_dir / 'reconstruction.png')
        if SAVE_1024:
            Image.fromarray(recon_big).save(out_dir / 'reconstruction_1024.png')
        panel = [shown_photo]  # comparison.png: photo | after face at each strength (first method only)
        if used:
            lm = landmarks(recon)
            if lm is None:
                print('  NOTE: no landmarks on the reconstruction; a central face box is used as the mask.')
            mask = operations_mask(lm, used)
            Image.fromarray((mask * 255).round().astype(np.uint8)).save(out_dir / 'mask.png')
            wrinkle_ops = [op for op in used if op in WRINKLE_OPERATIONS] if (GAN_SKIN and ON_PHOTO) else []
            if wrinkle_ops:
                lm_photo = landmarks(shown_photo)           # features are protected where they are in the photo
                smask = skin_mask(lm_photo if lm_photo is not None else lm, wrinkle_ops)
                Image.fromarray((smask * 255).round().astype(np.uint8)).save(out_dir / 'gan_skin_mask.png')
                lines.append('GAN skin (display only): in the areas of ' + ', '.join(wrinkle_ops) + ', the fine skin '
                             'texture comes from the GAN face, so wrinkles are smoothed. This smoothing comes from the '
                             'GAN, not from the operation prediction.')
            shape_ops = [op for op in used if op in SHAPE_OPERATIONS] if (WARP_SHAPES and ON_PHOTO) else []
            other_ops = [op for op in used if op not in shape_ops]
            if shape_ops:
                mask_shape = operations_mask(lm, shape_ops)
                mask_other = operations_mask(lm, other_ops) if other_ops else np.zeros_like(mask_shape)
                lines.append('Shape transfer (display only): for ' + ', '.join(shape_ops) + ', the real photo is '
                             'warped the way the GAN edit moves the face (optical flow), inside their areas.')
            for m_index, (method, edit) in enumerate(editors.items()):
                name = method_file_name(method)
                strength_panel = [shown_photo]
                for st in STRENGTHS:
                    tag = f'x{st:g}'
                    small, big = decode(decoder, avg, edit(w, labels(st)))
                    after = blend(small, recon, mask)
                    Image.fromarray(after).save(out_dir / f'after_{name}_{tag}.png')
                    if SAVE_1024:
                        Image.fromarray(blend(big, recon_big, resize_mask(mask, big.shape[0]))).save(
                            out_dir / f'after_{name}_{tag}_1024.png')
                    shown = after
                    if ON_PHOTO:
                        if shape_ops:
                            # how the GAN edit moved each pixel, kept only inside the shape operations' areas
                            flow = optical_flow(small, recon)
                            flow = scipy.ndimage.gaussian_filter(flow, [1, 1, 0]) * mask_shape[..., None]
                            base = remap(shown_photo, flow)                       # the real photo, reshaped
                            recon_moved = remap(recon, flow)                      # what pure motion explains
                            weight = np.maximum(mask_other, SHAPE_COLOUR_AMOUNT * mask_shape)[..., None]
                            on_photo = base + weight * (small.astype(np.float32) - recon_moved)
                        else:
                            on_photo = shown_photo.astype(np.float32) + mask[..., None] * (
                                small.astype(np.float32) - recon.astype(np.float32))
                        on_photo = np.clip(on_photo, 0, 255).round().astype(np.uint8)
                        Image.fromarray(on_photo).save(out_dir / f'after_{name}_{tag}_on_photo.png')
                        shown = on_photo
                        if wrinkle_ops:
                            skin = gan_skin(on_photo, small, smask, GAN_SKIN_AMOUNT, GAN_SKIN_DETAIL_SIZE)
                            Image.fromarray(skin).save(out_dir / f'after_{name}_{tag}_on_photo_gan_skin.png')
                            shown = skin
                    strength_panel.append(shown)
                    if m_index == 0:
                        panel.append(shown)
                if len(editors) > 1:       # with one method this would be the same as comparison.png
                    Image.fromarray(np.concatenate(strength_panel, axis=1)).save(out_dir / f'strengths_{name}.png')
            lines.append('Strengths: ' + ', '.join(f'x{st:g}' for st in STRENGTHS)
                         + (f' (extra per-operation factors: {STRENGTH_PER_OPERATION})' if STRENGTH_PER_OPERATION else ''))
            lines.append('Methods: ' + ', '.join(editors))
        elif ON_PHOTO:
            # No operation: the face does not change, so the after face is the real photo itself
            # (not the GAN reconstruction). comparison.png = photo | after (unchanged).
            Image.fromarray(shown_photo).save(out_dir / 'after_on_photo.png')
            panel = [shown_photo, shown_photo]
            print('  No operation predicted: the after face is your photo, unchanged.')
            lines.append('No operation to simulate: after_on_photo.png is the photo itself, unchanged.')
        else:
            print('  No operation predicted: the after face would be the same as the reconstruction, '
                  'so no after image is made.')
            lines.append('No operation to simulate, so no after image was made.')
        Image.fromarray(np.concatenate(panel, axis=1)).save(out_dir / 'comparison.png')
        (out_dir / 'predictions.txt').write_text('\n'.join(lines) + '\n')
        (out_dir / 'predictions.json').write_text(json.dumps({
            'photo': str(photo), 'predictor_run': RUN_DIR.name, 'final_model': final_name,
            'probabilities': probs, 'thresholds': thresholds, 'predicted_operations': predicted,
            'simulated_operations': used, 'methods': list(editors) if used else [],
            'strengths': STRENGTHS, 'strength_per_operation': STRENGTH_PER_OPERATION,
            'already_aligned': ALREADY_ALIGNED}, indent=2))
        print(f'  Saved in {out_dir}  ({time.time() - t0:.0f}s)')
    print('\nDone. comparison.png in each folder shows: your photo | the after face at strength '
          + ', '.join(f'x{st:g}' for st in STRENGTHS) + (' (applied to the real photo)' if ON_PHOTO else '')
          + f' for {METHODS[0]}.\nFor faces with no predicted operation it shows photo | photo, since nothing changes. '
          'All other images (reconstruction, GAN after faces, mask, 1024 versions) are saved separately.')


if __name__ == '__main__':
    main()