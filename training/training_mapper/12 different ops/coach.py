import math
import torch
from torch.utils.data import DataLoader
from models.encoders import psp_encoders
from options.train_options import TrainOptions
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from sklearn.metrics import hamming_loss
import numpy as np
from models.operation_prediction import OperationPredictor


def visualize_sample_predictions(test_dataset, num_samples=5):
    print("\n=== Sample Predictions ===")
    sample_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ---- 1. Initialize models ----
    psp_encoder = set_encoder().to(DEVICE)
    operation_predictor = OperationPredictor(latent_dim=9216, num_ops=12).to(DEVICE)

    # ---- 2. Load pretrained weights ----
    CKPT_PATH = "/home/system3/yasi/psp project/psp modified/pixel2style2pixel-master/pretrained_models/psp_ffhq_encode.pt"
    load_psp_encoder_weights(psp_encoder, CKPT_PATH, device=DEVICE)

    operation_predictor.load_state_dict(
        torch.load("operation_predictor.pth", map_location=DEVICE)
    )

    # ---- 3. Set models to eval mode ----
    operation_predictor.eval()
    psp_encoder.eval()

    shown = 0
    for batch in sample_loader:
        image = batch['image_before'].to(DEVICE)
        true_labels = batch['op_labels'].to(DEVICE).float()

        with torch.no_grad():
            latent = psp_encoder(image)  # [1, n_styles, 512]
            latent = latent.view(latent.shape[0], -1)  # Flatten to [1, latent_dim]
            logits = operation_predictor(latent)

            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
            true_labels = true_labels.squeeze(0).cpu().numpy()

        print(f"\nSample {shown+1}:")
        print("Operation Probabilities:", np.round(probs, 3))
        print("True Labels            :", true_labels.astype(int))
        print("Predicted Labels (thr=0.1):", (probs > 0.1).astype(int))

        shown += 1
        if shown >= num_samples:
            break



def visualize_sample_predictions1(test_dataset, num_samples=5):
    print("\n=== Sample Predictions ===")
    sample_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    psp_encoder = set_encoder().to(DEVICE)
    operation_predictor = OperationPredictor(latent_dim=7168, num_ops=12).to(DEVICE)

    operation_predictor.eval()
    psp_encoder.eval()

    shown = 0
    for batch in sample_loader:
        image = batch['image'].to(DEVICE)
        true_labels = batch['op_labels'].to(DEVICE).float()

        with torch.no_grad():
            latent = psp_encoder(image)               # [1, 14, 512]
            latent = latent.view(latent.shape[0], -1).to(DEVICE)  # [B, N_styles * 512]

            # latent = latent.mean(dim=1)               # [1, 512]
            logits = operation_predictor(latent)      # [1, num_ops]
            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()   # [num_ops]
            true_labels = true_labels.squeeze(0).cpu().numpy()       # [num_ops]

        print(f"\nSample {shown+1}:")
        print("Operation Probabilities:", np.round(probs, 3))
        print("True Labels            :", true_labels.astype(int))
        print("Predicted Labels (thr=0.1):", (probs > 0.1).astype(int))

        shown += 1
        if shown >= num_samples:
            break


def plot_accuracy_trend(train_accs, val_accs ,title,x_label, y_label):
    plt.figure()
    plt.plot(train_accs, label="Training", color='green')
    plt.plot(val_accs, label="Validation", color='red')
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title("Training vs Validation "+title)
    plt.grid(True)
    plt.legend()
    plt.savefig(title)
    plt.close()


def compute_hamming_accuracy(labels, preds, threshold=0.5):
    preds = [1 if x >= threshold else 0 for x in preds]
    labels_np = np.array(labels)
    preds = np.array(preds)
    return 1 - hamming_loss(labels_np, preds)  # Hamming Accuracy


def load_psp_encoder_weights(encoder: torch.nn.Module, ckpt_path: str, device: str = 'cpu'):
    """
    Load ONLY the encoder weights from a pSp/e4e checkpoint into `encoder`.
    Handles checkpoints with:
      - {'state_dict': {... 'encoder.xxx': ...}}
      - {'encoder': {...}}
      - raw state_dict
      - optional 'module.' prefix from DataParallel
    """
    ckpt = torch.load(ckpt_path, map_location=device)

    # 1) pick payload
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        sd = ckpt['state_dict']
    elif isinstance(ckpt, dict) and 'encoder' in ckpt:
        sd = ckpt['encoder']
    else:
        sd = ckpt  # assume it's already a state_dict

    # 2) keep only encoder.* keys (if present) and strip prefixes
    def strip_prefix(k: str, prefix: str) -> str:
        return k[len(prefix):] if k.startswith(prefix) else k

    if any(k.startswith('encoder.') for k in sd.keys()):
        sd = {strip_prefix(k, 'encoder.'): v for k, v in sd.items() if k.startswith('encoder.')}

    # Strip possible "module." (from DataParallel)
    sd = {strip_prefix(k, 'module.'): v for k, v in sd.items()}

    # 3) load into the encoder (strict=False to avoid style layer mismatches)
    missing, unexpected = encoder.load_state_dict(sd, strict=False)

    print(f"[load_psp_encoder_weights] Loaded encoder from {ckpt_path}")
    if missing:
        print(f"  Missing keys ({len(missing)}): {missing}")
    if unexpected:
        print(f"  Unexpected keys ({len(unexpected)}): {unexpected}")

    # 4) Sanity check parameter counts
    model_params = sum(p.numel() for p in encoder.parameters())
    ckpt_params = sum(v.numel() for k, v in sd.items() if k in encoder.state_dict())
    diff = abs(model_params - ckpt_params)
    if diff == 0:
        print("  [OK] All parameters loaded correctly.")
    elif diff < 100_000:
        print(f"  [OK] Minor mismatch ({diff} params) — likely style layers, safe to ignore.")
    else:
        print(f"  [WARNING] Large parameter count mismatch ({diff} params) — check encoder type.")


def print_accuracy(labels, pred):
    results = []
    #print(f"pred  =     === {pred}")
    #preds = torch.sigmoid(pred).int().numpy()
    preds = [1 if x >= 0.5 else 0 for x in pred]
    # print(f"preds after numpy = {preds}")
    labels_np = np.array(labels)
    preds = np.array(preds)

    hamming_accuracy = 1 - hamming_loss(labels_np, preds)
    # print(f"Hamming Accuracy: {hamming_accuracy:.3f}")
    acc = accuracy_score(labels_np, preds)
    prec = precision_score(labels_np, preds, average='macro', zero_division=0)
    rec = recall_score(labels_np, preds, average='macro', zero_division=0)
    f1 = f1_score(labels_np, preds, average='macro', zero_division=0)

    print(f"Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, F1: {f1:.4f}, hamming acc: {hamming_accuracy:.4f}")


def set_encoder():
    opts = TrainOptions().parse()
    opts.n_styles = int(math.log(opts.output_size, 2)) * 2 - 2

    if opts.encoder_type == 'GradualStyleEncoder':
        print(f"----in set_encoder ----------- GradualStyleEncoder")
        encoder = psp_encoders.GradualStyleEncoder(50, 'ir_se', opts)
    elif opts.encoder_type == 'BackboneEncoderUsingLastLayerIntoW':
        encoder = psp_encoders.BackboneEncoderUsingLastLayerIntoW(50, 'ir_se', opts)
    elif opts.encoder_type == 'BackboneEncoderUsingLastLayerIntoWPlus':
        encoder = psp_encoders.BackboneEncoderUsingLastLayerIntoWPlus(50, 'ir_se', opts)
    else:
        raise Exception('{} is not a valid encoder type'.format(opts.encoder_type))
    return encoder
