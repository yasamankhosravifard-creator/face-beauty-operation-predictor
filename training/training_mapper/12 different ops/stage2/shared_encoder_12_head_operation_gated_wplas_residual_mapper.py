#!/usr/bin/env python3
"""Stage 2: shared-encoder, 12-head operation-gated W+ residual mapper.

Run directly in PyCharm. Uses only fresh TRAIN/VAL raw W+ caches.
Does NOT load test, StyleGAN2, images, or old mapper checkpoints.
No-operation labels give exactly zero residual by construction.
"""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO = Path('/home/system3/yasi/psp project/psp modified/pixel2style2pixel-master')
CACHE_DIR = REPO / 'training/training_mapper/12 different ops/fresh_paired_wplus_2256_v1'
OUTPUT_DIR = REPO / 'training/training_mapper/12 different ops/mapper_stage2_operation_gated'

OP_NAMES = [
    'rejuvenation', 'forehead botox', 'smile line botox', 'jaw reshaping',
    'cheek filler', 'blepharoplasty', 'rhinoplasty', 'face lift',
    'chin filler', 'face slimming', 'lip filler', 'under eye filler',
]
SEED = 42
BATCH_SIZE = 32
EPOCHS = 200
PATIENCE = 25
LR = 1e-4
WEIGHT_DECAY = 1e-4
LAMBDA_DELTA = 0.001
HIDDEN = 256
STYLE_EMBED = 32
CONTEXT_DIM = 128
HEAD_HIDDEN = 128
NUM_OPS = 12
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_cache(split):
    path = CACHE_DIR / f'paired_wplus_{split}.pt'
    if not path.is_file():
        raise FileNotFoundError(path)
    data = torch.load(path, map_location='cpu', weights_only=False)  # trusted local file
    wb, wa, y = (data[k].detach().float().cpu() for k in ('w_before', 'w_after', 'labels'))
    if wb.ndim != 3 or wb.shape[1:] != (18, 512) or wa.shape != wb.shape or y.shape != (len(wb), NUM_OPS):
        raise ValueError(f'{split}: unexpected shapes {wb.shape}, {wa.shape}, {y.shape}')
    if not all(torch.isfinite(t).all().item() for t in (wb, wa, y)):
        raise ValueError(f'{split}: nonfinite cache values')
    if not torch.all((y == 0) | (y == 1)).item():
        raise ValueError(f'{split}: operation labels must be binary')
    ids = np.asarray(data['dataset_indices'], dtype=np.int64)
    if len(ids) != len(wb) or len(np.unique(ids)) != len(ids):
        raise ValueError(f'{split}: invalid dataset_indices')
    return wb, wa, y, ids


class OperationGatedMapper(nn.Module):
    """Shared per-style face encoder + 12 operation-specific residual heads.

    Input normalized raw W+: [B,18,512], labels: [B,12].
    Output normalized delta: [B,18,512].
    Each head predicts its own delta for each style position; only heads with
    label=1 contribute. Zero labels -> mathematically exact zero delta.
    """
    def __init__(self, hidden=HIDDEN, style_embed=STYLE_EMBED,
                 context_dim=CONTEXT_DIM, head_hidden=HEAD_HIDDEN):
        super().__init__()
        self.style_positions = nn.Embedding(18, style_embed)
        self.context_net = nn.Sequential(nn.Linear(512, context_dim), nn.GELU())
        self.shared = nn.Sequential(
            nn.Linear(512 + style_embed + context_dim, hidden),
            nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, head_hidden), nn.GELU(),
                          nn.Linear(head_hidden, 512))
            for _ in range(NUM_OPS)
        ])
        for head in self.heads:
            nn.init.normal_(head[-1].weight, std=1e-4)
            nn.init.zeros_(head[-1].bias)

    def forward(self, w_norm, operations):
        if w_norm.ndim != 3 or w_norm.shape[1:] != (18, 512):
            raise ValueError('Expected normalized W+ [batch,18,512]')
        if operations.shape != (w_norm.shape[0], NUM_OPS):
            raise ValueError('Expected operation labels [batch,12]')
        b = w_norm.shape[0]
        pos = self.style_positions(torch.arange(18, device=w_norm.device))
        pos = pos.unsqueeze(0).expand(b, -1, -1)
        context = self.context_net(w_norm.mean(dim=1)).unsqueeze(1).expand(-1, 18, -1)
        features = self.shared(torch.cat([w_norm, pos, context], dim=-1))
        delta = torch.zeros_like(w_norm)
        for k, head in enumerate(self.heads):
            # Multiplication outside head guarantees zero output for absent ops.
            delta = delta + operations[:, k, None, None] * head(features)
        return delta


def mse(a, b):
    return float((a - b).square().mean().item())


@torch.no_grad()
def predict(model, wb, labels, mean, scale, batch_size=BATCH_SIZE):
    model.eval()
    result = []
    for start in range(0, len(wb), batch_size):
        xb = wb[start:start + batch_size].to(DEVICE)
        y = labels[start:start + batch_size].to(DEVICE)
        delta = model((xb - mean) / scale, y) * scale
        result.append((xb + delta).cpu())
    return torch.cat(result)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_b, train_a, train_y, train_ids = load_cache('train')
    val_b, val_a, val_y, val_ids = load_cache('val')
    if set(train_ids.tolist()) & set(val_ids.tolist()):
        raise ValueError('Train and validation dataset indices overlap')
    print(f'Device: {DEVICE} | Train: {len(train_b)} | Val: {len(val_b)}')
    print('Test cache is NEVER opened.')
    print('Training operation counts:', dict(zip(OP_NAMES, train_y.sum(dim=0).int().tolist())))
    print('Training zero-operation examples:', int((train_y.sum(dim=1) == 0).sum().item()))

    # Train-only normalization. Both train and val use same statistics.
    mean = train_b.mean(dim=(0, 1), keepdim=True).to(DEVICE)
    scale = train_b.std(dim=(0, 1), keepdim=True).clamp_min(0.05).to(DEVICE)
    loader = DataLoader(TensorDataset(train_b, train_a, train_y),
                        batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    model = OperationGatedMapper().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=8)
    best, bad_epochs, history = float('inf'), 0, []
    best_path = OUTPUT_DIR / 'best_mapper.pt'

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_sum, count = 0.0, 0
        for xb, xa, y in loader:
            xb, xa, y = xb.to(DEVICE), xa.to(DEVICE), y.to(DEVICE)
            delta_norm = model((xb - mean) / scale, y)
            predicted = xb + delta_norm * scale
            loss = (predicted - xa).square().mean() + LAMBDA_DELTA * delta_norm.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_sum += float(loss.item()) * len(xb)
            count += len(xb)
        val_pred = predict(model, val_b, val_y, mean, scale)
        val_mse = mse(val_pred, val_a)
        scheduler.step(val_mse)
        history.append({'epoch': epoch, 'train_objective': train_sum / count,
                        'val_latent_mse': val_mse, 'lr': optimizer.param_groups[0]['lr']})
        print(f'Epoch {epoch:03d} | train {train_sum/count:.6f} | val MSE {val_mse:.6f} '
              f'| LR {optimizer.param_groups[0]["lr"]:.2e}', flush=True)
        if val_mse < best - 1e-7:
            best, bad_epochs = val_mse, 0
            torch.save({
                'model': model.state_dict(), 'mean': mean.cpu(), 'scale': scale.cpu(),
                'epoch': epoch, 'val_mse': val_mse, 'seed': SEED,
                'model_type': 'operation_gated_shared_encoder_12_heads',
                'model_config': {'hidden': HIDDEN, 'style_embed': STYLE_EMBED,
                                 'context_dim': CONTEXT_DIM, 'head_hidden': HEAD_HIDDEN},
                'operation_names': OP_NAMES, 'latent_convention': 'raw_encoder_wplus',
                'decoder_rule': 'decoder_input = predicted_raw_wplus + checkpoint_latent_avg',
            }, best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print('Early stopping at epoch', epoch)
                break

    with (OUTPUT_DIR / 'training_history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    checkpoint = torch.load(best_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'])
    correct = predict(model, val_b, val_y, mean, scale)
    zero_y = torch.zeros_like(val_y)
    zero_pred = predict(model, val_b, zero_y, mean, scale)
    zero_max_abs = float((zero_pred - val_b).abs().max().item())
    if zero_max_abs != 0.0:
        raise AssertionError('Zero-operation identity guarantee failed')

    # Multiple label shuffles to reduce dependence on one permutation.
    shuffled_mses = []
    for i in range(5):
        perm = torch.randperm(len(val_y), generator=torch.Generator().manual_seed(SEED + i))
        shuffled_mses.append(mse(predict(model, val_b, val_y[perm], mean, scale), val_a))

    # Single-op counterfactual RMS vs zero-label identity in raw W+ units.
    sample_b = val_b[:min(64, len(val_b))]
    per_op_rms = {}
    for k, name in enumerate(OP_NAMES):
        one = torch.zeros(len(sample_b), NUM_OPS)
        one[:, k] = 1
        changed = predict(model, sample_b, one, mean, scale)
        per_op_rms[name] = float((changed - sample_b).square().mean().sqrt().item())

    # Check whether selected operation heads actually receive gradients.
    model.train()
    xb, xa, y = next(iter(loader))
    xb, xa, y = xb.to(DEVICE), xa.to(DEVICE), y.to(DEVICE)
    optimizer.zero_grad(set_to_none=True)
    delta_norm = model((xb - mean) / scale, y)
    ((xb + delta_norm * scale - xa).square().mean()).backward()
    head_grad_norms = {}
    for k, name in enumerate(OP_NAMES):
        head_grad_norms[name] = float(sum(
            p.grad.detach().square().sum().item() for p in model.heads[k].parameters()
            if p.grad is not None
        ) ** 0.5)
    optimizer.zero_grad(set_to_none=True)

    summary = {
        'model_type': 'operation_gated_shared_encoder_12_heads',
        'best_epoch': int(checkpoint['epoch']), 'train_size': len(train_b),
        'val_size': len(val_b), 'test_cache_opened': False,
        'best_validation_latent_mse': mse(correct, val_a),
        'identity_baseline_mse': mse(val_b, val_a),
        'previous_stage1_mapper_val_mse_reference': 0.5036446921218781,
        'zero_operation_max_abs_change': zero_max_abs,
        'shuffled_label_mse_five_trials': shuffled_mses,
        'shuffled_label_mse_mean': float(np.mean(shuffled_mses)),
        'per_operation_single_label_rms_raw_wplus': per_op_rms,
        'last_diagnostic_batch_head_gradient_norms': head_grad_norms,
        'notes': [
            'Zero-operation identity is structural; this does not establish semantic accuracy.',
            'Single-operation outputs are not guaranteed to affect only the intended anatomy.',
            'The additive architecture may not capture interactions between simultaneous operations.',
            'Visual inspection and image-based losses are needed before claiming realistic edits.',
        ],
    }
    (OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\nSaved:', best_path)
    print('Saved:', OUTPUT_DIR / 'training_history.csv')
    print('Saved:', OUTPUT_DIR / 'summary.json')
    print(json.dumps({k: summary[k] for k in (
        'best_epoch', 'best_validation_latent_mse', 'identity_baseline_mse',
        'zero_operation_max_abs_change', 'shuffled_label_mse_mean')}, indent=2))


if __name__ == '__main__':
    main()
